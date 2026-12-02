"""The trainer's simulation call: a training's rows simulated on the card by the fused simulator, each on the record
clock of its own time scale, and each recording reduced on the card at once to what the trainer reads.

WHAT IS PREPARED. A ``RowSimulator`` is prepared once a training, for a model of one's own and an experiment of exactly
one spontaneous recording of one channel. What the model, the box or the units cannot take is refused as
``recordings.simulate_recordings`` refuses it, by that call's own helpers and in its order, before the card is touched;
the recording's count of frames, its fine step and its settling are that call's (the frame interval in the cell's time
unit over the box's longest time scale, and the configuration's settling at that step). Then the card's kernel is built
(``fused.build``, on the step today's simulator takes for the model) and test-launched on two rows
(``recordings._test_launch``), with no fallback to the processor's copy: a card that cannot run its kernel (no CUDA
device, a free memory that cannot be read, NVRTC refusing the source, the driver refusing to load or launch it) refuses
the training under the model before it starts; but an out-of-memory error at any of these, the reading of the free
memory included, says that the card is short of memory and is raised as it is. Last, the reduction's working memory is
measured on the card (THE MEMORY).

A PASS. ``RowSimulator.simulate`` simulates one recording for each row of the parameters, from starts drawn from the
numpy generator given (``user_prior.drawn_inits``, in the caller's order), its dynamics under the pass's key and its
measurement noise under the pass's noise key, and returns a ``Reduced``, in the caller's row order. A training draws
each pass's two keys from a generator of its own, seeded by its seed (``pass_keys``), so that its passes differ and the
training repeats itself; a fixed set takes its keys from its own seed (``set_keys``): the first keys a training seeded
alike draws, so that a fixed set and a training must not share a seed.

EACH ROW RUNS ITS OWN CLOCK. A row's stride is the whole number of fine steps a frame that its own time scale needs
(``clock.stride_for`` of the frame interval over the time scale, over the fine step). The pass's rows are ordered
stably by stride, and a row's global index, at which its normals are drawn (core/Solvers/fused.py), is its place in that
order. The rows of one stride share a launch's clock (``clock.rows_clock``: that stride, and a step a row), so that
every row runs the clock it would run alone (``clock.frame_clock`` at its own time scale), its settling and frames
exactly, with no step it does not need; rows of a longer stride come after a stride's rows, which they leave as they
were. A row's stride and step come from the frame interval over a tensor of time scales, which torch takes as the
tensor's reciprocal times the interval, two roundings where ``frame_clock`` divides once: a row's step in double
precision is ``frame_clock``'s exactly only when the frame interval is a power of two (the tests' is 1); its step in
single precision, which the kernel reads, and its stride are ``frame_clock``'s but at rare rounding ties (none in a
million time scales from 1 to 40 at frame intervals of 0.001, 0.37 and 1/3, where a quarter of the steps' doubles
differed in their last bit). ``step_divisor`` multiplies
every stride and the settling's steps and divides their steps (the step check's halving at 2). A recording whose fine
steps reach ``fused.MAX_FINE_STEPS`` on either side of its first frame is refused under the experiment before anything
is drawn or launched.

THE MEMORY. A stride's rows are simulated in parts, each launched at its rows' global place, so that no cut changes a
recording. A part's whole peak is counted against the budget the kernel's own check reads
(``pipeline.sim_memory_budget_elements``: the free memory reported, less its headroom, within the learned cap and the
memory limit): for each row its kernel's outputs, start and final state (``fused.peak_elements``) and its recording
copied out of the frame-major output; and the reduction's working memory, one sub-batch's at most, a fixed part and a
share for each recording, measured at preparation from torch's own peak count of what one recording and one sub-batch
of synthetic recordings of the experiment's length allocate while the code a pass runs reduces them, times ``_MARGIN``.
A part is as many whole sub-batches, counted from its stride's first row, as the budget holds; when it holds less than
one, as many rows as it holds. An allocation that fails in a part (an out-of-memory error anywhere in it: the
kernel's outputs, the copy, the reduction) is noted in the learned cap and halves the part, in whole sub-batches down to
one and only then in rows, with a warning record, and the halves run again. A pass that completes is one unit of work
for the cap, however many its parts, as a training batch is in today's training (``pipeline._budget_note_ok``), so that
after an out-of-memory error the cap climbs back a step only after so many passes: counted a part at a time, the dozens
of parts of each pass would let it up within a few passes, and on a card whose free memory reads high a part would fail,
and be run again, every few passes for the whole training. One row that does not fit, by the count or by an allocation
that fails, raises ``torch.OutOfMemoryError``; an out-of-memory error at any point, the reading of the card's free
memory and the test launch included, reaches the caller as an out-of-memory error, never as a failure of the card.

THE REDUCTION. Each part is reduced on the card at once, a sub-batch of ``SUB_BATCH`` recordings at a time from its
first row, and copied to the processor at its rows' places in the caller's order; its kernel output is let go once each
recording is copied out of it. A recording gives its trace, the recording less its mean over its population standard
deviation, both in double precision, rounded once to single precision (0 throughout for a deviation that is not above
0: a constant recording, or one with a frame that is not finite); its offset, the mean; its log scale, the log of the
deviation; the chosen sets' numbers (``statistic_sets.compute``, at the frame interval in the cell's time unit); and
whether all of these are finite. Every sum over frames is taken in an order fixed by the recording's length alone
(``statistic_sets._total``), so that a recording's trace, offset and log scale are its own whatever batch it is in.
Since parts are cut in whole sub-batches aligned to their stride's first row, a recording's batch-mates in the statistic
sets never depend on how memory cut the pass: a pass is the same, bit for bit, however it is cut, for any set. Below one
sub-batch (a budget that holds less than one, or a halving past one), the traces, offsets, log scales and marks and the
numbers of a batch-invariant set (the generic set) stay the same, bit for bit; a set that is not batch-invariant
(today's features) may move in its last bits there. ``reduce_recordings`` reduces recordings a caller already holds by
the same code, in sub-batches from its first row. A pass's traces are pinned processor memory allocated on each call
(torch keeps freed pinned blocks and hands them back), so that a ``Reduced`` a caller holds is never overwritten by a
later call.

Nothing here writes a file, and no front end reaches this module.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace

import torch

from core import config, drives
from core.Helpers import units
from core.Models import user_model
from core.refusals import Refusal
from core.SBI import clock, pipeline, recordings, statistic_sets
from core.SBI.Priors.user_prior import drawn_inits
from core.Solvers import fused

log = logging.getLogger(__name__)

#: The recordings whose statistics are computed together, in turn from the first row of each stride (and from the first
#: of the recordings ``reduce_recordings`` is handed): today's features' own sub-batch. A part is cut in whole ones.
SUB_BATCH = 256
# What the reduction's measured working memory is multiplied by before it is counted: a part's sub-batch may be of
# another size than the two measured, and the recordings of a training may take a little more than synthetic ones.
_MARGIN = 1.25


@dataclass(frozen=True, eq=False)
class Reduced:
    """What the trainer reads of each recording, on the processor, in the caller's row order: ``traces`` (rows, frames)
    float32 in pinned memory, each recording less its mean over its population standard deviation (0 throughout where
    that deviation is not above 0); ``offset`` (rows,), its mean, in the channel's units; ``log_scale`` (rows,), the log
    of its standard deviation (minus infinity for a constant recording); ``statistics`` (rows, width), the chosen sets'
    numbers, in the order chosen; ``finite`` (rows,) bool, whether every frame of the recording, its offset, its log
    scale and every number are finite; and ``final`` (rows, variables), the state at its last frame, empty, (rows, 0),
    for recordings reduced by ``reduce_recordings``. The offset, the log scale, the numbers and the final states are
    float32."""
    traces: torch.Tensor
    offset: torch.Tensor
    log_scale: torch.Tensor
    statistics: torch.Tensor
    finite: torch.Tensor
    final: torch.Tensor


def pass_keys(generator: torch.Generator) -> tuple[fused.Key, fused.Key]:
    """A pass's dynamics key and measurement-noise key: four 32-bit words drawn from ``generator``, the training's own,
    seeded by its seed, so that its passes differ and the training repeats itself; torch's own generators are left as
    they were. The first keys of a generator seeded at ``s`` are ``set_keys(s)``, a fixed set's: a fixed set and a
    training must not share a seed."""
    words = torch.randint(0, 2 ** 32, (4,), generator=generator, dtype=torch.int64, device=generator.device).tolist()
    return (words[0], words[1]), (words[2], words[3])


def set_keys(seed: int) -> tuple[fused.Key, fused.Key]:
    """A fixed set's dynamics key and measurement-noise key: the two a pass draws from a generator of the set's own,
    seeded at ``seed`` (``pass_keys``). They equal the first ``pass_keys`` of a training's generator seeded at
    ``seed``, so that a fixed set and a training must not share a seed: the set would be the training's first pass."""
    return pass_keys(torch.Generator().manual_seed(int(seed)))


def reduce_recordings(recorded: torch.Tensor, frame_interval: float, chosen, *, device="cuda") -> Reduced:
    """Recordings a caller already holds, ``recorded`` (rows, frames) in the channel's units, reduced on ``device`` as a
    pass reduces its own (the module's account): rounded to single precision as a pass's are, in sub-batches of
    ``SUB_BATCH`` from the first row, the numbers of ``chosen`` (a ``statistic_sets.Chosen``, or several, or none) at
    ``frame_interval``, in the cell's time unit. A ``Reduced`` in the rows' order, its ``final`` empty, (rows, 0). A
    pass's own recordings, in the caller's order, give that pass bit for bit wherever these sub-batches are the pass's
    (rows of one stride), and for a batch-invariant set wherever they are not. A ValueError for what is not a batch of
    recordings."""
    if not isinstance(recorded, torch.Tensor) or recorded.dim() != 2 or not recorded.is_floating_point():
        given = (f"{tuple(recorded.shape)} {recorded.dtype}" if isinstance(recorded, torch.Tensor)
                 else type(recorded).__name__)
        raise ValueError(f"The recordings are one tensor of (rows, frames) floating-point numbers; got {given}.")
    chosen = _chosen(chosen)
    rows, frames = recorded.shape
    out = _empty(rows, frames, _width(chosen), 0, pinned=torch.cuda.is_available())
    _reduce_into(out, recorded.detach(), torch.arange(rows), float(frame_interval), chosen, torch.device(device))
    return out


class RowSimulator:
    """A training's rows simulated on the card and reduced to what the trainer reads (the module's account), for the
    model of one's own ``spec`` (its registry entry) and ``experiment``, an experiment of exactly one spontaneous
    recording of one channel. ``nd_idx`` and ``rescale_idx`` name the box's non-dimensional and dimensional parameters
    as the recordings call takes them: the dimensional ones give each row's time scale and its channel's scale and
    offset; the non-dimensional ones are bound to the model by position, and the recordings call reads them by name only
    for a drive's scale, which a spontaneous recording has none of, so ``nd_idx`` is not read here. ``tokens`` are the
    units file's, and ``t_scale_hi`` is the box's longest time scale, in the cell's time unit; ``chosen`` is the
    statistic sets read, a ``statistic_sets.Chosen``, or several, or none; ``device`` is the card.

    Prepared once, as the module says: a ValueError for a ``spec`` that is not a model of one's own, an experiment of
    anything but one spontaneous recording of one channel, or a device that is not a card; what the model, the box or
    the units cannot take refused as the recordings call refuses it, before the card is touched; a card that cannot run
    the kernel refused under the model; and an out-of-memory error raised as it is. ``frames`` is the recording's count
    of frames and ``chosen`` the sets read, as a tuple."""

    def __init__(self, spec, experiment, *, nd_idx: dict, rescale_idx: dict, tokens, t_scale_hi: float, chosen,
                 device="cuda"):
        compiled = getattr(spec, "compiled", None)
        if not getattr(spec, "is_user_model", False) or compiled is None:
            raise ValueError(f"The trainer's rows are simulated for a model of one's own, compiled from its model "
                             f"file; {getattr(spec, 'name', spec)!r} is not one.")
        driven = sum(recording.condition is not None for recording in experiment.recordings)
        if len(experiment.channels) != 1 or len(experiment.recordings) != 1 or driven:
            channels, recorded = len(experiment.channels), len(experiment.recordings)
            raise ValueError(f"The trainer's simulation call takes an experiment of exactly one spontaneous recording "
                             f"of one channel; '{experiment.name}' records {_number_of(channels, 'channel')} in "
                             f"{_number_of(recorded, 'recording')}, {driven} of them driven.")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError(f"The trainer's simulation call runs on the card alone, with no processor's copy to fall "
                             f"back to; got the device {device}.")
        model = spec.name
        # What the model, the box and the units cannot take, refused as the recordings call refuses it, in its order.
        recordings._refuse_conditions(compiled, model, experiment.conditions)
        (channel,) = experiment.channels
        user_model.compile_channel(compiled, channel.name, channel.expr)
        recordings._refuse_channel_parameters(experiment.channels, rescale_idx)
        s_to_cell = units.to_cell(1.0, "s", tokens)
        entries = {entry.name: entry for entry in compiled.entry_points}
        physical = {condition.name: drives.condition_components(condition) for condition in experiment.conditions}
        for components in physical.values():
            for component in components:
                drives.component_in_cell_units(component, entries[component.entry], tokens)
        if physical:
            drives.constants_in_cell_units(compiled, tokens)
        # The frame interval in the cell's time unit, as the recordings call and the configuration convert it.
        dt_exp = experiment.frame_interval * s_to_cell
        dt_nd_min, steady_idx = recordings._settling(dt_exp, t_scale_hi, experiment.frame_interval,
                                                     units.cell_unit("s", tokens))
        self.frames = recordings._frame_count(experiment.recordings[0], experiment.frame_interval, physical)
        self.chosen = _chosen(chosen)
        self._spec, self._compiled, self._experiment, self._rescale_idx = spec, compiled, experiment, dict(rescale_idx)
        self._dt_exp, self._dt_nd_min, self._steady_idx = dt_exp, dt_nd_min, steady_idx
        self._noise = torch.tensor([float(channel.noise)], dtype=torch.float32)
        self._kernel = _card_kernel(compiled, model, [(channel.name, channel.expr)], self._noise, device)
        self._card = self._kernel.device
        # A part's count a row: its kernel's outputs, start and final state, and its recording copied out of them; and
        # the reduction's working memory, a fixed part and a share a recording.
        self._per_row = (fused.peak_elements(1, 1, 1, self._kernel.n_entries, self.frames, self._kernel.n_vars)
                         + self.frames)
        self._fixed, self._share = self._measured_working_memory()

    def simulate(self, nd: torch.Tensor, rescale: torch.Tensor, *, key: fused.Key, noise_key: fused.Key, rng,
                 step_divisor: int = 1) -> Reduced:
        """One pass: a recording for each row of ``nd`` (rows, the model's non-dimensional parameters, in its order)
        and ``rescale`` (rows, the box's dimensional parameters, in the cell's units), from starts drawn from ``rng``
        (a ``numpy.random.RandomState``, by ``user_prior.drawn_inits``, in the caller's order), its dynamics under
        ``key`` and its measurement noise under ``noise_key`` (``pass_keys``, ``set_keys``), each row on the clock of
        its own time scale, every stride and the settling's steps multiplied by ``step_divisor`` and their steps
        divided by it. A ``Reduced``, in the caller's row order, as the module says.

        A ValueError, a caller's mistake, for parameters of the wrong shape, a time scale that is not a finite number
        above 0, or a step divisor that is not a whole number from 1. Refused under the experiment, before anything is
        drawn or launched, for a recording past the fine-step guard. ``torch.OutOfMemoryError`` for one row that does
        not fit."""
        rows = recordings._rows(nd, rescale, None, self._compiled)
        if isinstance(step_divisor, bool) or not isinstance(step_divisor, int) or step_divisor < 1:
            raise ValueError(f"The step divisor is a whole number, 1 or more; got {step_divisor!r}.")
        nd = nd.detach().to(device="cpu", dtype=torch.float32)
        rescale = rescale.detach().to(device="cpu", dtype=torch.float32)
        t_scales = rescale[:, self._rescale_idx["t_scale"]].double()
        if not bool((torch.isfinite(t_scales) & (t_scales > 0)).all()):
            raise ValueError(f"Each row's time scale is a finite number above 0; got {t_scales.tolist()}.")
        # Each row's stride, from its own time scale; the rows in a stable order of stride, a row's place its global
        # index; and each stride's clock, every row on its own step.
        ratios = (self._dt_exp / t_scales) / self._dt_nd_min
        strides = torch.tensor([clock.stride_for(ratio) for ratio in ratios.tolist()], dtype=torch.int64)
        order = torch.argsort(strides, stable=True)
        each, counts = torch.unique_consecutive(strides[order], return_counts=True)
        runs, first = [], 0
        for stride, count in zip(each.tolist(), counts.tolist()):
            stop = first + count
            clk = clock.rows_clock(self._dt_exp, t_scales[order[first:stop]], self.frames, self._dt_nd_min,
                                   self._steady_idx, config.CHUNK_LEN)
            assert clk.stride == stride, (clk.stride, stride)
            if step_divisor > 1:
                clk = replace(clk, stride=clk.stride * step_divisor, step=clk.step / step_divisor,
                              n_transient=clk.n_transient * step_divisor,
                              transient_step=clk.transient_step / step_divisor)
            fused._refuse_past_the_guard(clk)
            runs.append((first, stop, clk))
            first = stop
        starts = drawn_inits(self._spec, rows, rng)
        scale, offset = recordings._channel_columns(self._experiment.channels, rescale, self._rescale_idx)
        in_order = (nd[order], starts[order], scale[order], offset[order])
        out = _empty(rows, self.frames, _width(self.chosen), self._kernel.n_vars, pinned=True)
        for first, stop, clk in runs:
            start = first
            while start < stop:
                end = start + self._part_rows(first, start, stop)
                self._part(out, order, in_order, first, start, end, clk, key, noise_key)
                start = end
        # The pass is one unit of work for the learned cap, as a training batch is today's, however many its parts.
        pipeline._budget_note_ok()
        return out

    # ── the memory ────────────────────────────────────────────────────────────────────────────────────────────────────
    def _measured_working_memory(self) -> tuple[int, int]:
        """The reduction's working memory, in elements, times ``_MARGIN``: a fixed part, and a share for each recording
        of a sub-batch. One recording and then one sub-batch of synthetic recordings of the experiment's length (each a
        tone of its own frequency in white noise, from a generator of this measurement's own) are reduced on the card
        by the code a pass runs, and torch's own peak count of what each allocated above what was held before it is
        read: the share is the sub-batch's peak less the recording's, over the sub-batch's other recordings, and the
        fixed part what the one recording took beyond its share."""
        alone, whole = (self._reduction_peak(rows) for rows in (1, SUB_BATCH))
        share = max(0, whole - alone) / max(1, SUB_BATCH - 1)
        fixed = max(0.0, alone - share)
        return math.ceil(_MARGIN * fixed / 4), math.ceil(_MARGIN * share / 4)

    def _reduction_peak(self, rows: int) -> int:
        """The bytes the reduction of ``rows`` synthetic recordings allocates on the card at its peak, by torch's own
        count."""
        card = self._card
        cycles = torch.linspace(0.002, 0.2, rows, device=card)[:, None]
        x = torch.sin((2 * math.pi) * cycles * torch.arange(self.frames, dtype=torch.float32, device=card))
        x += 0.5 * torch.randn(x.shape, generator=torch.Generator(device=card).manual_seed(0), device=card)
        torch.cuda.synchronize(card)
        torch.cuda.reset_peak_memory_stats(card)
        before = torch.cuda.memory_allocated(card)
        reduced = _reduced_rows(x, self._dt_exp, self.chosen)
        torch.cuda.synchronize(card)
        peak = torch.cuda.max_memory_allocated(card) - before
        del reduced, x
        return peak

    def _counted(self, rows: int) -> int:
        """The elements a part of ``rows`` rows is counted at: each row's kernel outputs, start and final state and its
        recording copied out of them; and the reduction's working memory, its fixed part and the share of each of its
        sub-batch's recordings, a sub-batch's at most."""
        return rows * self._per_row + self._fixed + min(rows, SUB_BATCH) * self._share

    def _room(self, budget: int) -> int:
        """The most rows whose count ``budget`` holds."""
        if budget >= self._counted(SUB_BATCH):
            return (budget - self._fixed - SUB_BATCH * self._share) // self._per_row
        return max(0, (budget - self._fixed) // (self._per_row + self._share))

    def _part_rows(self, first: int, start: int, stop: int) -> int:
        """The rows of the part from ``start``, of a stride's rows ``first`` to ``stop``: as many whole sub-batches,
        counted from ``first``, as the budget holds (the stride's last, shorter one among them); as many rows as it
        holds when it holds less than the sub-batch at ``start``, and only to that sub-batch's end. One row the budget
        does not hold raises an out-of-memory error, before anything of the part is spent."""
        budget = pipeline.sim_memory_budget_elements(self._card, torch.float32)
        room = self._room(budget)
        within = (start - first) % SUB_BATCH
        if within:
            rows = min(room, SUB_BATCH - within, stop - start)
        elif room >= SUB_BATCH:
            rows = min(stop - start, room // SUB_BATCH * SUB_BATCH)
        else:
            rows = min(stop - start, room)
        if rows < 1:
            one = self._counted(1)
            raise torch.OutOfMemoryError(
                f"Out of memory: one row of {self.frames:,} frames would hold {one:,} elements on the card while it is "
                f"simulated and reduced ({one * 4 / 2 ** 30:.2f} GiB: the kernel's outputs, the recording copied out "
                f"of them and the reduction's working memory), past the memory budget of {budget:,} elements (the free "
                f"memory reported, less its headroom, within the learned cap and the memory limit).")
        return rows

    def _part(self, out: Reduced, order: torch.Tensor, in_order: tuple, first: int, start: int, stop: int,
              clk: clock.FrameClock, key: fused.Key, noise_key: fused.Key) -> None:
        """A stride's rows ``start`` to ``stop`` (of those from ``first``), simulated and reduced into ``out``. An
        out-of-memory error in it is noted in the learned cap and halves it (``_halves``), with a warning record, and
        the halves run again; at one row it is raised, as ``torch.OutOfMemoryError``."""
        try:
            self._simulated(out, order, in_order, first, start, stop, clk, key, noise_key)
            return
        except RuntimeError as err:              # every form of an out-of-memory error derives from it
            if not pipeline._is_oom(err):
                raise
            note = pipeline._short_err(err)
            if stop - start == 1:
                raise torch.OutOfMemoryError(
                    f"Out of memory: one row of {self.frames:,} frames could not be simulated and reduced on the card, "
                    f"though its count, {self._counted(1):,} elements, was within the memory budget. {note}") from err
            pipeline._budget_note_oom(self._counted(stop - start))
        # Outside the except: while the error is held, its traceback holds the failed part's tensors.
        (low, middle), (_middle, high) = _halves(first, start, stop)
        log.warning(f"Out of memory simulating and reducing {stop - start:,} rows of {self.frames:,} frames on the "
                    f"card; simulating them again in two parts, of {middle - low:,} and {high - middle:,} rows. {note}")
        pipeline._release_device_memory(self._card)
        for part_start, part_stop in ((low, middle), (middle, high)):
            self._part(out, order, in_order, first, part_start, part_stop, clk, key, noise_key)

    def _simulated(self, out: Reduced, order: torch.Tensor, in_order: tuple, first: int, start: int, stop: int,
                   clk: clock.FrameClock, key: fused.Key, noise_key: fused.Key) -> None:
        """One part: the card's kernel launched at the rows' global places, on their stride's clock with their own
        steps; each recording copied out of the frame-major output and its final state taken, the output let go; then
        the part reduced a sub-batch at a time into ``out``, at the caller's places of its rows."""
        nd, starts, scale, offset = (rows[start:stop] for rows in in_order)
        within = slice(start - first, stop - first)
        places = order[start:stop]
        result = fused.simulate(self._kernel, params=nd, inits=starts,
                                clk=replace(clk, step=clk.step[within], t_scale=clk.t_scale[within]),
                                recordings_per_row=1, drive=None, channel_scale=scale, channel_offset=offset,
                                measurement_noise=self._noise, key=key, noise_key=noise_key, row0=start)
        recorded = result.channels[:, 0, :].contiguous()
        out.final.index_copy_(0, places, result.final.cpu())
        del result
        _reduce_into(out, recorded, places, self._dt_exp, self.chosen, self._card)


# ── the reduction ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _chosen(chosen) -> tuple:
    """The statistic sets read, as a tuple: one ``statistic_sets.Chosen``, or several, or none."""
    return (chosen,) if isinstance(chosen, statistic_sets.Chosen) else tuple(chosen)


def _width(chosen: tuple) -> int:
    """The numbers the chosen sets give a recording."""
    return sum(len(one.columns) for one in chosen)


def _empty(rows: int, frames: int, width: int, n_vars: int, *, pinned: bool) -> Reduced:
    """A ``Reduced`` of ``rows`` rows to be filled, on the processor, its traces in pinned memory when ``pinned``."""
    return Reduced(traces=torch.empty((rows, frames), dtype=torch.float32, pin_memory=pinned),
                   offset=torch.empty(rows, dtype=torch.float32), log_scale=torch.empty(rows, dtype=torch.float32),
                   statistics=torch.empty((rows, width), dtype=torch.float32),
                   finite=torch.empty(rows, dtype=torch.bool), final=torch.empty((rows, n_vars), dtype=torch.float32))


def _reduce_into(out: Reduced, recorded: torch.Tensor, places: torch.Tensor, frame_interval: float, chosen: tuple,
                 device: torch.device) -> None:
    """``recorded`` (rows, frames) reduced on ``device`` a sub-batch of ``SUB_BATCH`` recordings at a time, from its
    first row, in single precision, and each sub-batch copied into ``out`` at its rows' ``places``, its results let go
    before the next is reduced: the part's count holds one sub-batch's working memory, not that and the last one's
    results beside it."""
    rows = recorded.shape[0]
    for first in range(0, rows, SUB_BATCH):
        last = min(first + SUB_BATCH, rows)
        reduced = _reduced_rows(recorded[first:last].to(device=device, dtype=torch.float32), frame_interval, chosen)
        at = places[first:last]
        for into, part in zip((out.traces, out.offset, out.log_scale, out.statistics, out.finite), reduced):
            into.index_copy_(0, at, part.cpu())
        del reduced, part


@torch.no_grad()
def _reduced_rows(x: torch.Tensor, frame_interval: float, chosen: tuple) -> tuple[torch.Tensor, ...]:
    """One sub-batch's reduction on x's device, x (rows, frames) float32: its traces, offsets, log scales, numbers and
    marks, as ``Reduced`` holds them. The chosen sets' numbers first, while nothing else is held; then each recording's
    mean and population standard deviation in double precision, its deviations from the mean summed after the mean is
    taken off, each sum in an order fixed by the length alone (``statistic_sets._total``), so that a row's values are
    its own; and its trace, the deviations over the standard deviation, rounded once to single precision, 0 where that
    is not above 0. A recording's mean is finite exactly when every frame is."""
    numbers = statistic_sets.compute(chosen, x, frame_interval)
    frames = x.shape[1]
    z = x.double()
    mean = statistic_sets._total(z) / frames
    z.sub_(mean[:, None])
    deviation = torch.sqrt(statistic_sets._total(z * z) / frames)
    spread = deviation > 0
    z.div_(torch.where(spread, deviation, torch.ones_like(deviation))[:, None])
    traces = z.to(torch.float32)
    del z
    traces.masked_fill_(~spread[:, None], 0.0)
    offset, log_scale = mean.to(torch.float32), torch.log(deviation).to(torch.float32)
    finite = torch.isfinite(offset) & torch.isfinite(log_scale) & torch.isfinite(numbers).all(dim=1)
    return traces, offset, log_scale, numbers, finite


# ── the card ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def _card_kernel(compiled, model: str, channels: list[tuple[str, str]], noise: torch.Tensor,
                 device: torch.device) -> fused.Kernel:
    """The card's kernel of ``compiled`` recording ``channels``, on the step today's simulator takes for the model,
    built on ``device`` and test-launched (``recordings._test_launch``: one spontaneous launch of two rows), with no
    fallback. A card that cannot run it is refused under the model, saying why, as the recordings call refuses it
    without its fallback: no CUDA device; a free memory that cannot be read, which the planner would read as a small
    budget; NVRTC refusing the source; the driver refusing to load or launch it. An out-of-memory error in reading the
    card's free memory, in building the kernel or in test-launching it, which says that the card is short of memory and
    not that it cannot run the kernel, is raised as it is: such a reading fails just so on a card refusing service."""
    failed, card = None, None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device is available here")
        with torch.cuda.device(device):
            found = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.mem_get_info(found)
        card = found
    except recordings._FAILURES as err:
        if pipeline._is_oom(err):
            raise
        failed = err
    if card is not None:
        try:
            with torch.cuda.device(card):
                kernel = fused.build(compiled, channels, corrected=not compiled.self_dependent_noise)
            recordings._test_launch(fused.simulate, kernel, compiled, [[None]],
                                    torch.ones((1, len(compiled.param_names))), noise)
            return kernel
        except recordings._FAILURES as err:
            if pipeline._is_oom(err):
                raise
            failed = err
    raise Refusal(f"The card's simulation kernel for the model '{model}' could not be built and test-launched, so the "
                  f"training cannot start: {recordings._why(failed)}", field="model") from failed


def _halves(first: int, start: int, stop: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """A stride's rows ``start`` to ``stop`` (of those from ``first``) cut in two: in whole sub-batches, counted from
    ``first``, while they hold more than one, and only then in rows."""
    if (start - first) % SUB_BATCH == 0 and stop - start > SUB_BATCH:
        count = -(-(stop - start) // SUB_BATCH)          # its sub-batches, the stride's last perhaps shorter
        middle = start + (count // 2) * SUB_BATCH
    else:
        middle = start + (stop - start) // 2
    return (start, middle), (middle, stop)


def _number_of(count: int, noun: str) -> str:
    """``count`` ``noun``s, in words that fit the count: "1 channel", "2 channels"."""
    return f"{count} {noun}{'' if count == 1 else 's'}"
