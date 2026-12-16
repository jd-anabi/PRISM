"""The set simulation call: a batch of designs (core/SBI/design_draws.py), each row's recordings at their own lengths
and under their own drives, simulated on the card by the fused simulator's mixed-clock entry, each recording on the
record clock of its row's time scale, and each recording reduced on the card, a length at a time, to what a set's
trainer reads.

WHAT IS PREPARED. A ``SetSimulator`` is prepared once, for a model of one's own and an experiment, whose family the
batches' designs are drawn from and each of whose channels is a variable every recording records. What the model, the
box or the units cannot take is refused by the recordings path's helpers (core/SBI/recordings.py), before the card is
touched: the experiment's own conditions on the model's entry points, each channel's expression and its scale and
offset, the units of every setting of the
experiment's conditions, the scale of each entry point the family draws on, and the units of every kind the family
draws there, the model's constants, and the settling. An entry point the family names that the model does not declare
is refused under the experiment, as a condition on one is, whether or not the family draws a condition: each of the
family's entry points is a track of every recording's drive returned. The recording's fine step and settling are
``recordings.settling``'s (the frame interval in the cell's time unit over the box's longest time scale, and the
configuration's settling at that step). Then the card's kernel of the mixed-clock entry is built and test-launched for
every drive layout a batch may launch (none, and up to the most components at one entry point that a condition the
family draws may hold or one of the experiment's own conditions holds), by the card's one preparation
(``recordings.card_kernel``), with no fallback to the processor's copy: a card that cannot run its kernel refuses the
call under the model; an out-of-memory error is raised as it is. The source of each layout
built is read back by ``SetSimulator.kernel_sources``, which a kept set training records. Last the statistics are made
(``GraphedStatistics``), their graphs captured as lengths are met and held until ``statistics.drop``.

A BATCH. ``SetSimulator.simulate`` takes a row of the box's parameters for each design of a batch (``Designs``, as
``design_draws.draw_designs`` draws them or ``design_draws.designs_of`` gives an experiment's own), and returns a
``SetBatch``: a ``SetGroup`` for each count of frames the designs hold, the longest first, each holding every recording
of that length in the batch's order, all on the card. A recording's trace, offset and log scale lie on a variables axis,
one place for each of the experiment's channels in their order, beside which variables its design keeps
(``Designs.kept``); its numbers are laid out in the columns of those variables (``statistic_sets.columns_of``: each
variable's chosen numbers, then, for several, each pair's chosen numbers of pairs and one presence flag a variable). For
one channel the variables axis is one place long: it adds no byte to a tensor and moves none. A recording's dynamics
draw under the batch's key and its measurement noise under its noise key (core/Solvers/fused.py), and its start is drawn
from the numpy generator given. Each channel is recorded at its row's own scale and offset for it, with its own
measurement noise: the kernel draws a recording's dynamics from normals counted by its fine step, a block of four within
the step, its global index and the dynamics' stream, no channel among them, and the measurement noise at a frame from
blocks of four counted by the frame, the block, its global index and the noise's stream, the c-th channel reading the
c-th normal; so the first channel reads beside others the very normals, its dynamics' and its noise's, it reads in a
call of it alone, and each other channel noise of its own. A variable a design hides is simulated as a kept one is, then
put to 0 when it is reduced: its trace, offset, log scale and numbers, its presence flag among them, so that the
recording reads as one of which that variable was never measured; the recording is otherwise as it is with the variable
kept, bit for bit. At a step divisor (``simulate``'s ``step_divisor``, 1 by default) every fine step is divided by it,
the settling's too: a recording's stride is its row's times the divisor and its step its frame's model time over that
stride, in one division, half as long at 2; the settling takes the divisor times its steps, each the certified step over
the divisor. The kernel is the same at every divisor, the step and the stride reaching it as numbers.

THE ORDER. Every recording of a batch is put in one order: by its count of frames, the longest first; then by its row's
stride, the most fine steps a frame first; then by row; then by slot. A recording's place in that order is its global
index, at which its normals are drawn, so that the recordings of a batch never draw the same normals and a batch is the
same however memory cuts it. Each recording carries its row's parameters, its row's channel scale and offset, and its
row's stride and step: the stride ``clock.strides_for`` gives the frame interval over the row's time scale, over the
fine step, and the step that interval over the stride. A row whose time scale is so short that a frame holds 2^63
certified steps or more, a stride no 64-bit whole number holds, is refused first, under the experiment, as the fine-step
guard refuses its first recording in that order, on that recording's own clock. The starts are drawn once a batch, one a
recording, in the order of their places (``user_prior.drawn_inits``).

THE DRIVE. A recording's components are its design's, in its condition's order, converted into the cell's units by the
factors ``drives.component_in_cell_units`` multiplies their settings by, found once for each kind on each entry point
and kept, each entry point's sum divided by its row's scale there (``recordings.entry_scales``). They are packed by
``fused.pack_drive`` once for each run of places that share a stride and a count of frames and, within it, for the
recordings of each structure of components (their kinds, entry points and an exponential's sign, read by its value, in
their order), on that run's clock (``MixedClock.run``), each pack padded with empty places to the batch's widest and
set at its recordings' places; a spontaneous recording packs none, and empty places change no recording, bit for bit.
What a drive is refused for on the box is refused by a drive at a single time on each entry point the batch drives
(``drives.entry_drive``), before anything is drawn or launched. The drive returned for each recording is, for each of
the family's entry points in its order, the drive the kernel read at each frame put back into the entry point's own
unit (``recordings.into_entry_units``) and over that entry point's reference amplitude (``reference_amplitudes``), so
that its numbers are of order one; and its tones (``Designs.tones``) are read in cycles per unit of the cell's time,
the frame interval's unit, from the hertz a design gives them in.

THE MEMORY. A batch is one ``fused.simulate_mixed`` call, cut only by memory into parts of consecutive places, each at
its first place (``row0``), so that no cut changes a recording. A part is as long as its first recording, the longest of
it, allows: the kernel's outputs run over a part's longest frames for every recording of it, so a part of ``n`` is
counted at ``fused.peak_elements(n, 1, channels, entry points, its first recording's frames, the model's variables,
components=K)``, K the batch's widest drive; beside it, what the statistics' graphs hold of the card (their pool's free
blocks, which the memory budget counts as free though nothing but the graphs can use them, and what the first run of a
length leaves cached on the graphs' own stream), counted as ``STATISTICS_BYTES``, and what one sub-batch of the
statistics holds while it is copied out of a part's outputs or reduced (``_REDUCTION_BYTES_A_FRAME`` a frame of it for
each channel and ``_DRIVE_BYTES_A_FRAME`` for each entry point, a margin on them; ``beside_bytes``). For one channel
these are the counts the call made before it recorded several. That is checked against the budget the kernel's own check reads
(``memory.sim_memory_budget_elements``), read again for each part; ``part_rows``, when given, makes no part longer.
The batch's results are allocated before anything is drawn, so that a batch whose results the card cannot hold raises
its out-of-memory error with nothing drawn from the generator, and the budget each part reads has them taken off: the
free memory the card reports leaves them out by itself, and the memory limit (``memory.vram_ceiling_gib``), which
reads nothing of the card, has their count taken off it. An
out-of-memory error in a part is noted in the learned cap and halves it, with a warning record, and the halves run
again; one recording that does not fit raises ``torch.OutOfMemoryError``. A batch that completes is one unit of work for
the cap, however many its parts.

THE REDUCTION. A part copies each recording's frames and drive out of its outputs into the batch's results, at its
place, and lets its outputs go. Each length's recordings are reduced a sub-batch of the statistics' at a time
(``statistics_graphs.sub_batch_rows``), counted from the length's first place, each sub-batch as soon as the part that
holds its last recording is simulated, from what the parts copied, by ``reduce_group``, which inference reduces an
observation's recordings by: each variable's trace, its frames less their mean over their population standard
deviation (``normalised``, the trainer's own reduction's); each variable's offset and log scale; the chosen sets'
numbers, read off each variable's own frames, its drive and its tones, and the chosen sets of pairs' off each pair's two
variables' frames, laid out in the columns (``statistic_sets.compute_columns``), the generic set's graphs called once a
variable; a hidden variable put to 0, and every pair it is in; and
whether all of these are finite for every variable it keeps. A sub-batch holds the same recordings however
memory cuts the batch into parts, so a batch is the same, bit for bit, however it is cut, for any set: the hand-made
features too, whose numbers depend on the recordings computed beside them. An out-of-memory error in a reduction halves
its sub-batch, with a warning record, and the halves are reduced again, down to one recording, whose error is raised as
``torch.OutOfMemoryError``; the learned cap, which sizes the parts, is left as it is, since a part's size changes no
sub-batch. There the generic set's numbers stay the same, bit for bit, and a set whose numbers depend on the recordings
beside them may differ. The generic set's numbers of a recording are its own whatever the recordings beside it, so a
recording reduced among others, as the inference from sets of recordings reduces an observation's together
(core/SBI/set_inference.py), has the generic set's numbers it has in its batch, bit for bit.

A BATCH WIDENED. ``widened`` lays a batch of some variables out in the columns of more: each variable it holds at its
place, and each pair of them it holds, when the columns read pairs; each variable it lacks hidden in every recording,
and every pair it is in 0, as a design that hides it would leave them.

Nothing here writes a file. Both front ends reach this module: the command line's ``sets`` family (core/tool/sets.py),
``sets train`` to simulate its rows and ``sets infer`` to reduce bench recordings, and the window's Training, Checks,
Inference and Narrowing round steps, which train, check, infer and narrow through the set modules.
"""
from __future__ import annotations

import logging
import math
import numbers
from collections import Counter
from dataclasses import dataclass, replace

import torch

from core import drives, experiments
from core.Helpers import units
from core.Models import user_model
from core.refusals import Refusal
from core.SBI import clock, design_draws, generic_set, memory, recordings, statistic_sets, statistics_graphs
from core.SBI.design_draws import Designs
from core.SBI.Priors.user_prior import drawn_inits
from core.Solvers import fused

log = logging.getLogger(__name__)

#: What the statistics' graphs hold of the card beside a part, in bytes, all of it counted free by the memory budget:
#: their private pool's blocks, reserved and free between replays, and what the first run of each length leaves cached
#: on the graphs' own stream. Torch's peak of reserved memory while the graphs of the 16 lengths of a grid from 1,000 to
#: 10,000 frames were captured and replayed, driven and spontaneous, was 2.11 to 2.19 GiB; rounded up.
STATISTICS_BYTES = int(2.25 * 2 ** 30)
#: What reducing one sub-batch of the statistics holds, in bytes a frame of it and a variable: its recordings normalised
#: in double precision (8, and 8 for the squares summed) to traces in single precision (4), and 4 to spare, which a
#: variable's own copy of its recordings, read by the sets, takes. Counted beside a part's outputs, though a sub-batch
#: is reduced once they are let go. It must cover the between set too, which nothing else counts: read on a sub-batch's
#: pairs one after another, it holds at most two variables' count a frame, both of the pair's recordings among it.
_REDUCTION_BYTES_A_FRAME = 24
#: And for each of the family's entry points, while a part's outputs are copied into the batch's results: the drive
#: gathered out of the outputs (4), put in double precision (8), multiplied by its factor into the entry point's unit
#: over its reference (8), and rounded to single (4, the first freed by then).
_DRIVE_BYTES_A_FRAME = 16
#: What the reduction's count is multiplied by: the order in which torch lets temporaries go is not counted exactly.
_MARGIN = 1.25
#: A group's tensors (``SetGroup``), in its order, every one of them a batch's results on the card: what a caller that
#: copies, cuts, joins or moves a group copies, cuts, joins or moves.
GROUP_FIELDS: tuple[str, ...] = ("row", "slot", "traces", "drive", "statistics", "offset", "log_scale", "kept",
                                 "finite")


def beside_bytes(entry_points: int, variables: int = 1) -> int:
    """What a part of a batch is counted at beside its kernel's outputs, in bytes, for a family of ``entry_points``
    entry points and recordings of ``variables`` variables: what the statistics' graphs hold (``STATISTICS_BYTES``),
    and what one sub-batch of the statistics holds while it is copied out of a part's outputs and reduced, a margin on
    it, every variable's frames normalised at once (``_REDUCTION_BYTES_A_FRAME`` a frame of each variable). A caller
    that holds a batch's results and works beside them leaves the call this much beside its parts."""
    reduction = (_REDUCTION_BYTES_A_FRAME * int(variables) + _DRIVE_BYTES_A_FRAME * int(entry_points)) * _MARGIN
    return math.ceil(STATISTICS_BYTES + reduction * statistics_graphs.FRAMES_PER_SUB_BATCH)


@dataclass(frozen=True, eq=False)
class SetGroup:
    """The recordings of a batch, or of an observation, of one length, ``frames``, reduced, every field on the card, a
    recording a row, in the batch's order: ``row`` and ``slot`` (n,) int64, its place in the designs; ``traces`` (n,
    variables, frames) float32, each variable's frames less their mean over their population standard deviation
    (``normalised``); ``drive`` (n, entry points, frames) float32, its drive at each of the family's entry points over
    that entry point's reference amplitude (``reference_amplitudes``); ``statistics`` (n, the columns' width) float32,
    its numbers laid out in the columns of its variables (``statistic_sets.columns_of``: for one variable the chosen
    sets' own); ``offset`` and ``log_scale`` (n, variables) float32, each variable's mean and the log of its deviation;
    ``kept`` (n, variables) bool, the variables its observation records (its design's, ``Designs.kept``); and
    ``finite`` (n,) bool, whether these are all finite numbers for every variable it keeps. The variables are the
    experiment's channels, in their order. A variable a recording hides holds a trace, an offset, a log scale and
    numbers of 0, its presence flag among them, and every pair it is in numbers of 0, the pair's flag among them."""
    frames: int
    row: torch.Tensor
    slot: torch.Tensor
    traces: torch.Tensor
    drive: torch.Tensor
    statistics: torch.Tensor
    offset: torch.Tensor
    log_scale: torch.Tensor
    kept: torch.Tensor
    finite: torch.Tensor


@dataclass(frozen=True, eq=False)
class SetBatch:
    """A batch's recordings, reduced: ``groups``, a ``SetGroup`` for each length, the longest first; the ``designs``
    they were simulated for; and ``rows``, the batch's rows, one a design."""
    groups: tuple[SetGroup, ...]
    designs: Designs
    rows: int


def reference_amplitudes(family: experiments.Family) -> torch.Tensor:
    """The amplitude a drive at each of ``family``'s entry points is read over, (entry points,) float64, in its order:
    the largest limit, in size, of the amplitude of any kind the family draws (a box's two ends, or a fixed value), each
    entry point taking any kind the family draws; 1 for a family that draws no condition, or whose amplitudes are all 0.
    In the entry points' own units, as an experiment gives an amplitude."""
    largest = 0.0
    if family.conditions[1] > 0:
        for kind in family.kinds:
            box = family.boxes[kind]["amp"]
            limits = (box.lo, box.hi) if isinstance(box, experiments.Box) else (box.value,)
            largest = max([largest] + [abs(float(limit)) for limit in limits])
    value = largest if largest > 0 and math.isfinite(largest) else 1.0
    return torch.full((len(family.entry_points),), value, dtype=torch.float64)


@torch.no_grad()
def normalised(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each recording of ``x`` (rows, frames), float32 or float64, its frames less their mean over their population
    standard deviation, both in double precision, rounded once to single precision (0 throughout for a deviation that is
    not above 0: a constant recording, or one with a frame that is not finite); its offset, the mean; and its log scale,
    the log of the deviation, each float32. ``x`` is read and never written: it is copied into double precision first,
    whatever its own. Every sum over frames is taken in an order fixed by the length alone (``generic_set.row_sums``),
    so that a recording's three are its own whatever the recordings beside it."""
    frames = x.shape[1]
    z = x.to(torch.float64, copy=True)
    mean = generic_set.row_sums(z) / frames
    z.sub_(mean[:, None])
    deviation = torch.sqrt(generic_set.row_sums(z * z) / frames)
    spread = deviation > 0
    z.div_(torch.where(spread, deviation, torch.ones_like(deviation))[:, None])
    traces = z.to(torch.float32)
    del z
    traces.masked_fill_(~spread[:, None], 0.0)
    return traces, mean.to(torch.float32), torch.log(deviation).to(torch.float32)


@torch.no_grad()
def reduce_group(traces: torch.Tensor, drive: torch.Tensor, tones: torch.Tensor, *, kept: torch.Tensor,
                 rows: torch.Tensor, slots: torch.Tensor, frame_interval: float, statistics,
                 columns: statistic_sets.Columns | None = None) -> SetGroup:
    """Recordings of one length reduced at once, as a batch reduces its own, a ``SetGroup`` on the recordings' device:
    ``traces`` (n, variables, frames) float32, the raw recordings, each variable in its channel's units; ``drive`` (n,
    entry points, frames), each recording's drive at each of the family's entry points over its reference amplitude
    (``reference_amplitudes``); ``tones`` (n, 2, 2) float64, its tones in cycles per unit of the frame interval's time
    and the entry point each drives, NaN where there is none (``Designs.tones``, the frequencies converted from hertz);
    ``kept`` (n, variables) bool, the variables each recording's observation records; ``rows`` and ``slots``, (n,)
    whole numbers, each recording's place in its designs; ``frame_interval``, in the cell's time unit; ``statistics``,
    what computes the chosen sets' numbers of a ``statistic_sets.SetInput`` (a ``GraphedStatistics``); and
    ``columns``, the columns of the recordings' variables (``statistic_sets.columns_of``), which recordings of one
    variable may go without. The numbers first, each variable's read off its own frames, the drive and the tones (none,
    for a drive of no entry point), laid out in the columns (``statistic_sets.compute_columns``), without columns the
    one variable's numbers as ``statistics`` gives them; then each variable of each recording normalised
    (``normalised``); a variable a recording hides is then put to 0, its trace, offset and log scale as its numbers; a
    recording is finite when every number is, and the offset and the log scale of every variable it keeps. Its inputs
    are read and never written. Everything the call holds beside its inputs and its result is of the size of what it is
    handed: a caller hands it a sub-batch of the statistics' at a time to hold no more than that. A ValueError, before
    any number is computed, for inputs that are not these: recordings that are not (n, variables, frames) float32, of
    the columns' variables when given and else of one variable; a drive that is not (n, entry points, frames) float32
    on their device; tones that are not (n, 2, 2) float64 on it; kept variables that are not (n, variables) bool on it;
    or rows and slots that are not one each a recording."""
    if not isinstance(traces, torch.Tensor) or traces.dim() != 3 or traces.dtype != torch.float32:
        given = f"{tuple(traces.shape)} {traces.dtype}" if isinstance(traces, torch.Tensor) else type(traces).__name__
        raise ValueError(f"The recordings are one tensor of (n, variables, frames) float32; got {given}.")
    n, variables, frames = traces.shape
    if columns is None and variables != 1:
        raise ValueError(f"Without the columns of their variables the chosen sets' numbers are read off a recording's "
                         f"one variable; the recordings hold {variables} variables.")
    if columns is not None and len(columns.variables) != variables:
        raise ValueError(f"The columns lay out the variables {list(columns.variables)}; the recordings hold "
                         f"{variables} variables.")
    device = traces.device
    if (not isinstance(drive, torch.Tensor) or drive.dim() != 3 or drive.shape[0] != n or drive.shape[2] != frames
            or drive.dtype != torch.float32 or drive.device != device):
        given = (f"{tuple(drive.shape)} {drive.dtype} on {drive.device}" if isinstance(drive, torch.Tensor)
                 else type(drive).__name__)
        raise ValueError(f"The drive is one tensor of (n, entry points, frames) float32 on the recordings' device, for "
                         f"recordings of {(n, frames)} on {device}; got {given}.")
    if (not isinstance(tones, torch.Tensor) or tuple(tones.shape) != (n, 2, 2) or tones.dtype != torch.float64
            or tones.device != device):
        given = (f"{tuple(tones.shape)} {tones.dtype} on {tones.device}" if isinstance(tones, torch.Tensor)
                 else type(tones).__name__)
        raise ValueError(f"The tones are one tensor of (n, 2, 2) float64 on the recordings' device, for {n} "
                         f"recordings on {device}; got {given}.")
    if (not isinstance(kept, torch.Tensor) or tuple(kept.shape) != (n, variables) or kept.dtype != torch.bool
            or kept.device != device):
        given = (f"{tuple(kept.shape)} {kept.dtype} on {kept.device}" if isinstance(kept, torch.Tensor)
                 else type(kept).__name__)
        raise ValueError(f"The kept variables are one tensor of (n, variables) bool on the recordings' device, for "
                         f"recordings of {(n, variables)} on {device}; got {given}.")
    row, slot = torch.as_tensor(rows, device=device), torch.as_tensor(slots, device=device)
    if tuple(row.shape) != (n,) or tuple(slot.shape) != (n,):
        raise ValueError(f"The rows and the slots are one each a recording, ({n},); got {tuple(row.shape)} and "
                         f"{tuple(slot.shape)}.")
    driven = drive.shape[1] > 0
    inputs = [statistic_sets.SetInput(traces[:, v], frame_interval, drive=drive if driven else None,
                                      tones=tones if driven else None) for v in range(variables)]
    if columns is None:
        numbers_ = statistics(inputs[0])
    else:
        numbers_ = statistic_sets.compute_columns(columns, inputs, kept, statistics=statistics)
    del inputs
    # Each variable of each recording normalised as a recording of its own: a recording's variables a row each. A
    # hidden variable, simulated as a kept one is, is then put to 0: a select, so that a kept one keeps its own bits.
    normal, offset, log_scale = normalised(traces.reshape(n * variables, frames))
    hidden = ~kept.reshape(n * variables)
    normal.masked_fill_(hidden[:, None], 0.0)
    offset.masked_fill_(hidden, 0.0)
    log_scale.masked_fill_(hidden, 0.0)
    measured = ((torch.isfinite(offset) & torch.isfinite(log_scale)).reshape(n, variables) | ~kept).all(dim=1)
    finite = measured & torch.isfinite(numbers_).all(dim=1)
    return SetGroup(frames=int(frames), row=row.to(torch.int64), slot=slot.to(torch.int64),
                    traces=normal.reshape(n, variables, frames), drive=drive, statistics=numbers_,
                    offset=offset.reshape(n, variables), log_scale=log_scale.reshape(n, variables), kept=kept,
                    finite=finite)


@torch.no_grad()
def widened(batch: SetBatch, columns: statistic_sets.Columns) -> SetBatch:
    """``batch``, whose designs' variables are some of ``columns.variables``, laid out in ``columns``
    (``statistic_sets.columns_of``), every tensor on its own device: each variable it holds keeps its trace, offset, log
    scale and kept mark at the variable's place among the columns' variables, and its numbers, bit for bit, at its own
    columns, its presence flag its kept mark; each pair of the variables it holds keeps its numbers, bit for bit, the
    pair's flag among them, at its pair's columns, when the columns read pairs; a variable it lacks is hidden in every
    recording, its trace, offset, log scale, numbers and presence flag 0, the numbers of every pair it is in 0, their
    flags among them, and its designs keep it nowhere. The drive, the places, the finite marks and the designs'
    recordings are as they were; a batch of the columns' own variables is returned as it is. A ValueError for a batch of
    a variable the columns do not hold, for one whose numbers are not laid out in the columns of its own variables read
    with the columns' sets (and its pairs read with the columns' sets of pairs, when it holds several variables), and,
    for columns that read pairs, for one of several variables in another order than the columns': a pair reads its two
    in the order of its columns, a pair's numbers read the other way about being other numbers."""
    if not isinstance(columns, statistic_sets.Columns):
        raise TypeError(f"the columns are a statistic_sets.Columns (columns_of); got {type(columns).__name__}")
    own, wide = tuple(batch.designs.variables), tuple(columns.variables)
    foreign = [name for name in own if name not in wide]
    if foreign:
        raise ValueError(f"The batch records the variables {list(own)}; the columns lay out {list(wide)}, without "
                         f"{', '.join(repr(name) for name in foreign)}.")
    # A batch of one variable read no pair; one of several read each of its pairs with the columns' sets of pairs.
    paired = columns.pairs if len(own) > 1 else ()
    source = statistic_sets.columns_of(columns.chosen + paired, own)
    for group in batch.groups:
        if int(group.statistics.shape[1]) != source.width or int(group.traces.shape[1]) != len(own):
            raise ValueError(f"A group of the batch holds {int(group.traces.shape[1])} variables and "
                             f"{int(group.statistics.shape[1])} numbers a recording, not laid out in the columns of "
                             f"its variables {list(own)}, {source.width} numbers, read with the columns' sets.")
    if own == wide:
        return batch
    at = [wide.index(name) for name in own]
    if paired and at != sorted(at):
        raise ValueError(f"The batch records the variables {list(own)} in another order than the columns lay them out, "
                         f"{list(wide)}: a pair's numbers read its two variables in the columns' order.")
    # Each variable's block of numbers, a variable's chosen sets' width, at its place in the batch and in the columns;
    # then each pair's block, its sets of pairs' width, at its pair's place in the batch and among the columns' pairs.
    block = sum(len(part.columns) for part in columns.chosen)
    pair_block = sum(len(part.columns) for part in columns.pairs)
    taken = list(range(len(own) * block))
    into = [column for t in at for column in range(t * block, (t + 1) * block)]
    wide_pairs = statistic_sets.pairs_of(wide)
    for j, (first, second) in enumerate(statistic_sets.pairs_of(own) if paired else ()):
        k = wide_pairs.index((at[first], at[second]))
        taken += range(len(own) * block + j * pair_block, len(own) * block + (j + 1) * pair_block)
        into += range(len(wide) * block + k * pair_block, len(wide) * block + (k + 1) * pair_block)
    presence = len(wide) * block + len(wide_pairs) * pair_block
    groups = []
    for group in batch.groups:
        n, device = int(group.row.shape[0]), group.traces.device
        places = torch.tensor(at, dtype=torch.int64, device=device)
        statistics = group.statistics.new_zeros((n, columns.width))
        statistics.index_copy_(1, torch.tensor(into, dtype=torch.int64, device=device),
                               group.statistics.index_select(1, torch.tensor(taken, dtype=torch.int64, device=device)))
        kept = _laid(group.kept, places, len(wide))
        if len(wide) > 1:
            statistics[:, presence:] = kept.to(statistics.dtype)
        groups.append(replace(group, traces=_laid(group.traces, places, len(wide)), statistics=statistics,
                              offset=_laid(group.offset, places, len(wide)),
                              log_scale=_laid(group.log_scale, places, len(wide)), kept=kept))
    designs = batch.designs
    kept = designs.kept.new_zeros((int(designs.kept.shape[0]), len(wide)))
    kept[:, at] = designs.kept
    return replace(batch, groups=tuple(groups), designs=replace(designs, variables=wide, kept=kept))


def _laid(held: torch.Tensor, places: torch.Tensor, variables: int) -> torch.Tensor:
    """``held`` (n, its variables, ...) laid on ``variables`` variables, each of its own at its place in ``places``,
    every other 0 (False for a mark)."""
    out = held.new_zeros((int(held.shape[0]), variables, *held.shape[2:]))
    return out.index_copy_(1, places, held)


class SetSimulator:
    """A batch of designs simulated on the card and reduced, a length at a time (the module's account), for the model
    of one's own ``spec`` (its registry entry) and ``experiment``, whose family the designs are drawn from and whose
    channels, each a variable, every recording records, each at its own scale and offset with its own measurement
    noise. ``rescale_idx`` names the box's dimensional parameters by their places in a row:
    they give each row's time scale and its channels' scales and offsets, and an entry point's scale; the non-dimensional
    parameters are the model's own, in its order, and are read by name only for a derived scale. ``tokens`` are the
    units file's, and ``t_scale_hi`` is the box's longest time scale, in the cell's time unit; ``chosen`` is the
    statistic sets read, a ``statistic_sets.Chosen``, or several, or none; ``device`` is the card; ``part_rows``, when
    given, a whole number from 1, makes no part of a batch longer than that many recordings.

    Prepared once, as the module says: a ValueError for a ``spec`` that is not a model of one's own, a device that is
    not a card, or a ``part_rows`` that is not a whole number from 1; what the model, the box or the units cannot take
    refused by the recordings path's helpers, before the card is touched; a card that cannot run the kernel refused
    under the model; and an out-of-memory error raised as it is. ``chosen`` is the sets read, as a tuple;
    ``variables`` the experiment's channels' names, in their order; ``columns`` how a recording's numbers are laid out
    (``statistic_sets.columns_of`` of the sets read on those variables); ``reference`` the family's reference
    amplitudes; ``statistics`` the statistics' graphs of the sets read on each variable (``columns.chosen``; a set of
    pairs is computed beside them, ``statistic_sets.compute_columns``), which ``statistics.drop`` lets go."""

    def __init__(self, spec, experiment, *, rescale_idx: dict, tokens, t_scale_hi: float, chosen, device="cuda",
                 part_rows: int | None = None):
        compiled = getattr(spec, "compiled", None)
        if not getattr(spec, "is_user_model", False) or compiled is None:
            raise ValueError(f"The set simulation call simulates a model of one's own, compiled from its model file; "
                             f"{getattr(spec, 'name', spec)!r} is not one.")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError(f"The set simulation call runs on the card alone, with no processor's copy to fall back "
                             f"to; got the device {device}.")
        if part_rows is not None and (isinstance(part_rows, bool) or not isinstance(part_rows, numbers.Integral)
                                      or part_rows < 1):
            raise ValueError(f"A part is a whole number of recordings, 1 or more; got {part_rows!r}.")
        model, family = spec.name, experiment.family
        draws = family.conditions[1] > 0 and bool(family.kinds)
        # What the model, the box and the units cannot take, refused by the recordings path's helpers.
        recordings.refuse_conditions(compiled, model, experiment.conditions)
        _refuse_family_entry_points(compiled, model, family)
        channels = tuple(experiment.channels)
        for channel in channels:
            user_model.compile_channel(compiled, channel.name, channel.expr)
        recordings.refuse_channel_parameters(channels, rescale_idx)
        s_to_cell = units.to_cell(1.0, "s", tokens)
        entries = {entry.name: entry for entry in compiled.entry_points}
        each_own = [drives.condition_components(condition) for condition in experiment.conditions]
        own = [component for components in each_own for component in components]
        for component in own:
            drives.component_in_cell_units(component, entries[component.entry], tokens)
        # Each kind the family draws on each of its entry points: the factors its settings are put into the cell's
        # units by, found here, so that units that cannot express one are refused before the card is touched, and
        # kept, so that a batch converts its settings without reading a unit again.
        self._tokens, self._entries, self._factors = tokens, entries, {}
        drawn = [(name, kind) for name in (family.entry_points if draws else ()) for kind in family.kinds]
        for name, kind in drawn:
            self._factors_of(name, kind)
        for name in dict.fromkeys(name for name, _kind in drawn):
            drives.scale_source(entries[name], rescale_idx)
        self._constants = drives.constants_in_cell_units(compiled, tokens) if own or drawn else {}
        # The frame interval in the cell's time unit, as the configuration converts it.
        dt_exp = experiment.frame_interval * s_to_cell
        dt_nd_min, steady_idx = recordings.settling(dt_exp, t_scale_hi, experiment.frame_interval,
                                                    units.cell_unit("s", tokens))
        self.chosen = (chosen,) if isinstance(chosen, statistic_sets.Chosen) else tuple(chosen)
        self.reference = reference_amplitudes(family)
        self._spec, self._compiled, self._experiment, self._family = spec, compiled, experiment, family
        self._rescale_idx = dict(rescale_idx)
        self._nd_idx = {name: k for k, name in enumerate(compiled.param_names)}
        self._s_to_cell, self._dt_exp, self._dt_nd_min, self._steady_idx = s_to_cell, dt_exp, dt_nd_min, steady_idx
        self._part_rows = None if part_rows is None else int(part_rows)
        self._entry_points = tuple(family.entry_points)
        # The variables a recording's trace lies on, the experiment's channels in their order, and how a recording's
        # numbers are laid out on them.
        self.variables = tuple(one.name for one in channels)
        self.columns = statistic_sets.columns_of(self.chosen, self.variables)
        # Each of the family's entry points' place among the model's, which the kernel's drive is read at: a track of
        # every recording's drive returned, 0 throughout for a spontaneous one.
        self._at = torch.tensor([compiled.entry_names.index(name) for name in self._entry_points], dtype=torch.int64)
        # Each channel's measurement noise, its own: the kernel draws the c-th channel's from the c-th normal of a
        # frame's blocks of four, so that a channel reads the very normals it reads beside others.
        self._noise = torch.tensor([float(channel.noise) for channel in channels], dtype=torch.float32)
        # Every layout a batch may launch: none, and up to the most components at one entry point that a condition the
        # family draws may hold (all of them may lie on one) or one of the experiment's own conditions holds, which
        # its own designs (``design_draws.designs_of``) take; each test-launched on a step of each count on the model's
        # first entry point.
        most = max([family.components[1] if draws else 0]
                   + [max(Counter(component.entry for component in components).values())
                      for components in each_own if components])
        layouts = [(None,)] + [([drives.Component(compiled.entry_names[0], "step", {"amp": 1.0, "onset": 0.0})] * k,)
                               for k in range(1, most + 1)]
        self._kernel = recordings.card_kernel(compiled, model, [(channel.name, channel.expr) for channel in channels],
                                              self._noise, device, conditions=layouts, mixed=True)
        self._most = most
        self._card = self._kernel.device
        self.statistics = statistics_graphs.GraphedStatistics(self.columns.chosen, device=self._card)
        self._width = self.columns.width
        # What a part is counted at beside its kernel's outputs: the statistics' graphs, and one sub-batch's copy into
        # the batch's results and its reduction.
        self._beside = math.ceil(beside_bytes(len(self._at), len(self.variables)) / 4)

    def kernel_sources(self) -> tuple[str, ...]:
        """The source of every kernel this call built: the mixed-clock kernel's spontaneous layout, then its layout of
        each count of components at an entry point, 1 up to the most a batch may launch, in that order; each built
        and test-launched when the call was prepared, so read here without building anything."""
        return tuple(fused.with_components(self._kernel, k).source for k in range(self._most + 1))

    # ── a batch ───────────────────────────────────────────────────────────────────────────────────────────────────────
    def simulate(self, nd: torch.Tensor, rescale: torch.Tensor, designs: Designs, *, key: fused.Key,
                 noise_key: fused.Key, rng, step_divisor: int = 1) -> SetBatch:
        """A batch: the recordings of ``designs`` (a ``Designs`` of the family's, a row a design) for the rows of ``nd``
        (rows, the model's non-dimensional parameters, in its order) and ``rescale`` (rows, the box's dimensional
        parameters, in the cell's units), a row a design, each recording on the clock of its row's time scale and under
        its own drive, its dynamics under ``key`` and its measurement noise under ``noise_key``, from starts drawn from
        ``rng`` (a ``numpy.random.RandomState``, by ``user_prior.drawn_inits``, one a recording in the batch's order). A
        ``SetBatch``, as the module says.

        ``step_divisor``, a whole number from 1, divides every fine step, the settling's too: each recording's stride is
        its row's stride times the divisor and its step its frame's model time over that stride, in one division; the
        settling's steps are multiplied by it and its step divided. At 1 the batch is the undivided one, bit for bit.
        The step and the stride reach the kernel as numbers, so its source is the same at every divisor. The guard reads
        each recording's own clock at the divisor.

        A ValueError, a caller's mistake, for a divisor that is not a whole number from 1, before anything else is
        read; for parameters of the wrong shape, designs that are not one a row, not of the family's entry points or
        not of the experiment's variables, or hold no recording, and a time scale that is not a finite number above 0.
        Refused under the experiment,
        before anything is drawn or launched, for a recording past the fine-step guard, and first for a time scale so
        short that a frame holds 2^63 fine steps or more at the divisor, whose stride no 64-bit whole number holds: the
        guard refuses its row's first recording in the batch's order on that recording's own clock, its stride taken
        exactly. What a drive is refused for on the box is refused by a drive at a single time, before anything
        is drawn or launched. ``torch.OutOfMemoryError`` for a batch whose results the card cannot hold, before
        anything is drawn or launched, and for one recording that does not fit, in its part or in its reduction."""
        if isinstance(step_divisor, bool) or not isinstance(step_divisor, int) or step_divisor < 1:
            raise ValueError(f"The step divisor is a whole number, 1 or more; got {step_divisor!r}.")
        rows = recordings.row_count(nd, rescale, None, self._compiled)
        if not isinstance(designs, Designs) or designs.present.dim() != 2 or designs.present.shape[0] != rows:
            given = tuple(designs.present.shape) if isinstance(designs, Designs) else type(designs).__name__
            raise ValueError(f"The designs are a Designs of one design for each of the {rows} rows; got {given}.")
        if tuple(designs.entry_points) != self._entry_points:
            raise ValueError(f"The designs drive the entry points {list(designs.entry_points)}, and the family's are "
                             f"{list(self._entry_points)}, in that order.")
        if tuple(designs.variables) != self.variables or tuple(designs.kept.shape) != (rows, len(self.variables)):
            raise ValueError(f"The designs keep the variables {list(designs.variables)}, {tuple(designs.kept.shape)}, "
                             f"and the experiment's are {list(self.variables)}, in that order, one row a design.")
        nd = nd.detach().to(device="cpu", dtype=torch.float32)
        rescale = rescale.detach().to(device="cpu", dtype=torch.float32)
        t_scales = rescale[:, self._rescale_idx["t_scale"]].double()
        if not bool((torch.isfinite(t_scales) & (t_scales > 0)).all()):
            raise ValueError(f"Each row's time scale is a finite number above 0; got {t_scales.tolist()}.")
        pairs = designs.present.nonzero()
        if pairs.shape[0] == 0:
            raise ValueError("The designs hold no recording: a batch simulates one at least.")
        # Each row's certified steps a frame, from its own time scale: a row whose stride no 64-bit whole number holds
        # is past the fine-step guard too, refused first (``_refuse_past_the_strides``). Then each row's stride, and
        # every recording in the batch's order, its place its global index.
        delta = self._dt_exp / t_scales
        ratios = delta / self._dt_nd_min
        self._refuse_past_the_strides(designs, pairs, ratios, t_scales, step_divisor)
        strides = clock.strides_for(ratios)
        row, slot = pairs[:, 0], pairs[:, 1]
        order = torch.argsort(-strides[row], stable=True)
        order = order[torch.argsort(-designs.frames[row[order], slot[order]], stable=True)]
        row, slot = row[order], slot[order]
        # Each recording's stride at the divisor, and its step that stride's: at 1 the same numbers, bit for bit.
        stride, frames = strides[row] * step_divisor, designs.frames[row, slot]
        clk = fused.MixedClock(strides=stride, frames=frames, step=delta[row] / stride.double(), t_scale=t_scales[row],
                               n_transient=self._steady_idx * step_divisor,
                               transient_step=self._dt_nd_min / step_divisor, dt_exp=self._dt_exp)
        fused.refuse_mixed_past_the_guard(clk)
        packed, factor = self._drive(designs, row, slot, clk, nd, rescale)
        count = int(row.shape[0])
        # The batch's results, on the card, before anything is drawn: a batch whose results the card cannot hold raises
        # its out-of-memory error with nothing drawn from the generator.
        groups = self._empty(row, slot, frames, designs.kept[row])
        held = math.ceil(sum(getattr(group, name).numel() * getattr(group, name).element_size()
                             for _first, group in groups for name in GROUP_FIELDS) / 4)
        starts = drawn_inits(self._spec, count, rng)
        scale, offset = recordings.channel_columns(self._experiment.channels, rescale, self._rescale_idx)
        tones = designs.tones()[row, slot]
        tones[:, :, 0] = tones[:, :, 0] / self._s_to_cell
        batch = _Batch(row=row, slot=slot, clk=clk, params=nd[row], starts=starts, scale=scale[row],
                       offset=offset[row], packed=packed, factor=factor.to(self._card),
                       tones=tones.to(self._card), key=key, noise_key=noise_key, groups=groups, held=held)
        start = 0
        while start < count:
            stop = start + self._part_length(batch, start, count)
            self._part(batch, start, stop)
            self._reduce_through(batch, start, stop)
            start = stop
        # The batch is one unit of work for the learned cap, however many its parts.
        memory.budget_note_ok()
        return SetBatch(groups=tuple(group for _first, group in batch.groups), designs=designs, rows=rows)

    def _refuse_past_the_strides(self, designs: Designs, pairs: torch.Tensor, ratios: torch.Tensor,
                                 t_scales: torch.Tensor, step_divisor: int) -> None:
        """Refuse under the experiment, as the fine-step guard refuses it, a recording of a row whose frame holds 2^63
        fine steps or more at the step divisor (``ratios``, a row each, its certified steps a frame, times
        ``step_divisor``), a stride no 64-bit whole number holds and so a recording past the guard too: the first such
        recording of ``pairs`` (its row and slot, each) in the batch's order, the longest first, then the most
        certified steps a frame, then by row and slot, on its own clock at the divisor, its stride taken exactly
        (``clock.stride_for``, times the divisor)."""
        row, slot = pairs[:, 0], pairs[:, 1]
        divided = ratios[row] * step_divisor
        past = (divided >= clock.STRIDES_BELOW) & torch.isfinite(divided)
        if not bool(past.any()):
            return
        row, slot = row[past], slot[past]
        frames = designs.frames[row, slot]
        order = torch.argsort(-ratios[row], stable=True)
        first = int(order[torch.argsort(-frames[order], stable=True)][0])
        k, n = int(row[first]), int(frames[first])
        stride = clock.stride_for(float(ratios[k])) * step_divisor
        fused.refuse_past_the_guard(clock.frame_clock(self._dt_exp, float(t_scales[k]), n,
                                                      self._dt_nd_min / step_divisor, self._steady_idx * step_divisor,
                                                      stride=stride))

    # ── the drive ─────────────────────────────────────────────────────────────────────────────────────────────────────
    def _drive(self, designs: Designs, row: torch.Tensor, slot: torch.Tensor, clk: fused.MixedClock, nd: torch.Tensor,
               rescale: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
        """The batch's packed drive, (recordings, the model's entry points, 1 + K * 9) float32 on the processor in the
        batch's order, K the most components a recording has at one entry point (None when no recording is driven);
        and each recording's factor, (recordings, the family's entry points) float64, that the kernel's drive at the
        frames is multiplied by to be in each entry point's unit over its reference amplitude. What a drive is refused
        for on the box is refused first, by a drive at a single time on each entry point the batch drives."""
        compiled = self._compiled
        kind, entry = designs.kind[row, slot], designs.entry[row, slot]
        there = kind >= 0
        count, places = int(row.shape[0]), there.shape[1]
        factor = torch.ones((count, len(self._at)), dtype=torch.float64)
        if not bool(there.any()):
            return None, factor / self.reference
        names = [self._entry_points[k] for k in torch.unique(entry[there]).tolist()]
        driven = sorted(compiled.entry_names.index(name) for name in names)
        drives.entry_drive(compiled, [drives.Component(name, "step", {"amp": 1.0, "onset": 0.0}) for name in names],
                           nd, self._nd_idx, rescale, self._rescale_idx, self._constants,
                           torch.zeros(1, dtype=torch.float64), tokens=self._tokens)
        scales = recordings.entry_scales(compiled, driven, nd, self._nd_idx, rescale, self._rescale_idx,
                                         self._constants)
        into = recordings.into_entry_units(compiled, driven, scales, self._tokens)
        factor = (into[:, self._at] / self.reference)[row]
        # Each recording's structure: its components' kinds, entry points and an exponential's sign, read by its value
        # (a pack takes a structure's sign from its first recording, and multiplies the carrier by it), in order.
        signs = torch.where(kind == design_draws.KINDS.index("exponential"), designs.sign[row, slot], 0.0)
        codes = torch.stack([kind.double(), entry.double(), signs], dim=2).reshape(count, 3 * places)
        structures, structure = torch.unique(codes, dim=0, return_inverse=True)
        on_one = (structures[:, 0::3, None] >= 0) & (structures[:, 1::3, None] == torch.arange(len(self._at)))
        widest = int(on_one.sum(dim=1).max())
        packed = torch.zeros((count, len(compiled.entry_points), 1 + widest * 9), dtype=torch.float32)
        packed[:, :, 0] = 1.0
        # The runs of places that share a stride and a count of frames, and within each the recordings of a structure.
        _keys, run_of, run_counts = torch.unique_consecutive(torch.stack([clk.strides, clk.frames], dim=1), dim=0,
                                                             return_inverse=True, return_counts=True)
        run_starts = torch.cumsum(run_counts, 0) - run_counts
        driven_places = there.any(dim=1).nonzero()[:, 0]
        key = (run_of * structures.shape[0] + structure)[driven_places]
        by_key = torch.argsort(key, stable=True)
        _each, sizes = torch.unique_consecutive(key[by_key], return_counts=True)
        for members in torch.split(driven_places[by_key], sizes.tolist()):
            first = int(members[0])
            begin = int(run_starts[run_of[first]])
            run = clk.run(begin, begin + int(run_counts[run_of[first]]))
            local = members - begin
            components = self._components(designs, row[members], slot[members], kind[first], entry[first],
                                          designs.sign[row[first], slot[first]])
            pack = fused.pack_drive(compiled, [components], scales[row[members]],
                                    replace(run, step=run.step[local], t_scale=run.t_scale[local]),
                                    int(members.shape[0]), 1)
            packed[members, :, :pack.shape[2]] = pack
        return packed, factor

    def _components(self, designs: Designs, rows: torch.Tensor, slots: torch.Tensor, kind: torch.Tensor,
                    entry: torch.Tensor, sign: torch.Tensor) -> list[drives.Component]:
        """The components of the recordings at ``rows`` and ``slots``, which share a structure: ``kind``, ``entry`` and
        ``sign`` are the first's, a place each, its sign an exponential's, which a structure holds. In their condition's
        order, each setting a tensor of one value a recording, in the cell's units."""
        made = []
        for place, (one_kind, one_entry, one_sign) in enumerate(zip(kind.tolist(), entry.tolist(), sign.tolist())):
            if one_kind < 0:
                continue
            name, on = design_draws.KINDS[one_kind], self._entry_points[one_entry]
            factors = self._factors_of(on, name)
            settings = {setting: designs.settings[rows, slots, place, i] * factors[setting]
                        for i, setting in enumerate(experiments.SETTINGS[name])}
            made.append(drives.Component(on, name, settings, float(one_sign) if name == "exponential" else 1.0))
        return made

    def _factors_of(self, entry: str, kind: str) -> dict:
        """What each setting of a component of ``kind`` on ``entry`` is multiplied by to be in the cell's units: the
        factors ``drives.component_in_cell_units`` multiplies a setting by, read off a component whose settings are all
        1, found once and kept: a setting so multiplied is, bit for bit, the one that function gives."""
        if (entry, kind) not in self._factors:
            probe = drives.Component(entry, kind, dict.fromkeys(experiments.SETTINGS[kind], 1.0))
            self._factors[entry, kind] = drives.component_in_cell_units(probe, self._entries[entry],
                                                                        self._tokens).settings
        return self._factors[entry, kind]

    # ── the memory ────────────────────────────────────────────────────────────────────────────────────────────────────
    def _counted(self, count: int, frames: int, components: int) -> int:
        """The elements a part of ``count`` recordings is counted at, its first of ``frames`` frames and its drive
        packed in ``components`` places at an entry point: its kernel's outputs, every variable's frames among them,
        starts, final states and packed drive, and what is held beside them."""
        return fused.peak_elements(count, 1, len(self.variables), self._kernel.n_entries, frames, self._kernel.n_vars,
                                   components=components) + self._beside

    def _part_length(self, batch: _Batch, start: int, count: int) -> int:
        """The recordings of the part from place ``start``: as many as the budget holds counted at its first, longest,
        recording's frames, at most ``part_rows`` and the batch's rest; under the memory limit, the limit with the
        batch's results taken off. One recording the budget does not hold raises an out-of-memory error, before anything
        of the part is spent."""
        frames, components = int(batch.clk.frames[start]), batch.components
        budget = memory.sim_memory_budget_elements(self._card, torch.float32)
        limit = memory.vram_ceiling_gib()
        if limit > 0:
            budget = min(budget, int(limit * 2 ** 30) // 4 - batch.held)
        one = self._counted(1, frames, components)
        room = max(0, (budget - self._beside) // (one - self._beside))
        length = min(count - start, room, self._part_rows or count)
        if length < 1:
            raise torch.OutOfMemoryError(
                f"Out of memory: one recording of {frames:,} frames would hold {one:,} elements on the card while it "
                f"is simulated and reduced ({one * 4 / 2 ** 30:.2f} GiB: the kernel's outputs, the statistics' graphs "
                f"and a sub-batch's reduction), past the memory budget of {budget:,} elements (the free memory "
                f"reported, less its headroom, within the learned cap and the memory limit less the batch's "
                f"results).")
        return length

    def _part(self, batch: _Batch, start: int, stop: int) -> None:
        """The batch's places ``start`` to ``stop`` simulated and copied into the batch's groups. An out-of-memory error
        in it is noted in the learned cap and halves it, with a warning record, and the halves run again; at one
        recording it is raised, as ``torch.OutOfMemoryError``."""
        frames = int(batch.clk.frames[start])
        try:
            self._simulated(batch, start, stop)
            return
        except RuntimeError as err:              # every form of an out-of-memory error derives from it
            if not memory.is_oom(err):
                raise
            note = memory.short_err(err)
            if stop - start == 1:
                raise torch.OutOfMemoryError(
                    f"Out of memory: one recording of {frames:,} frames could not be simulated on the card, though its "
                    f"count, {self._counted(1, frames, batch.components):,} elements, was within the memory budget. "
                    f"{note}") from err
            memory.budget_note_oom(self._counted(stop - start, frames, batch.components))
        # Outside the except: while the error is held, its traceback holds the failed part's tensors.
        middle = start + (stop - start) // 2
        log.warning(f"Out of memory simulating {stop - start:,} recordings of up to {frames:,} frames on the card; "
                    f"simulating them again in two parts, of {middle - start:,} and {stop - middle:,} recordings. "
                    f"{note}")
        memory.release_device_memory(self._card)
        self._part(batch, start, middle)
        self._part(batch, middle, stop)

    # ── a part ────────────────────────────────────────────────────────────────────────────────────────────────────────
    def _simulated(self, batch: _Batch, start: int, stop: int) -> None:
        """One part: the mixed-clock entry launched at its first place, each recording on its own clock; then each
        recording's frames, and its drive at each of the family's entry points over its reference amplitude, copied
        into the batch's groups at its place, a sub-batch of the statistics' at a time, and the outputs let go."""
        clk = batch.clk
        part = replace(clk, strides=clk.strides[start:stop], frames=clk.frames[start:stop],
                       step=clk.step[start:stop], t_scale=clk.t_scale[start:stop])
        result = fused.simulate_mixed(self._kernel, params=batch.params[start:stop], inits=batch.starts[start:stop],
                                      clk=part, drive=None if batch.packed is None else batch.packed[start:stop],
                                      channel_scale=batch.scale[start:stop], channel_offset=batch.offset[start:stop],
                                      measurement_noise=self._noise, key=batch.key, noise_key=batch.noise_key,
                                      row0=start)
        at = self._at.to(self._card)
        for first, group in batch.groups:
            low, high = max(first, start), min(first + group.row.shape[0], stop)
            frames = group.frames
            size = statistics_graphs.sub_batch_rows(frames)
            for begin in range(low, high, size):
                end = min(begin + size, high)
                mine, into = slice(begin - start, end - start), slice(begin - first, end - first)
                group.traces[into].copy_(result.channels[mine, :, :frames])
                group.drive[into].copy_((result.drive[mine, :, :frames].index_select(1, at).double()
                                         * batch.factor[begin:end, :, None]).to(torch.float32))
        del result

    # ── the reduction ─────────────────────────────────────────────────────────────────────────────────────────────────
    def _reduce_through(self, batch: _Batch, start: int, stop: int) -> None:
        """Every sub-batch of the statistics' whose last recording lies in the part from place ``start`` to ``stop``,
        just simulated, reduced (``_reduce``): each length's sub-batches are counted from its first place, so that none
        depends on how memory cut the batch into parts."""
        for first, group in batch.groups:
            last = first + int(group.row.shape[0])
            size = statistics_graphs.sub_batch_rows(group.frames)
            for begin in range(first, last, size):
                end = min(begin + size, last)
                if start < end <= stop:
                    self._reduce(batch, first, group, begin, end)

    def _reduce(self, batch: _Batch, first: int, group: SetGroup, begin: int, end: int) -> None:
        """The recordings of ``group``, whose first is at the batch's place ``first``, at the places ``begin`` to
        ``end`` reduced (``reduce_group``) from the frames and the drive their parts copied into the group, into it. An
        out-of-memory error in it halves it, with a warning record, and the halves are reduced again; at one recording
        it is raised, as ``torch.OutOfMemoryError``. The learned cap is left as it is: it sizes the parts, and a part's
        size changes no sub-batch."""
        into = slice(begin - first, end - first)
        try:
            reduced = reduce_group(group.traces[into], group.drive[into], batch.tones[begin:end], kept=group.kept[into],
                                   rows=group.row[into], slots=group.slot[into], frame_interval=self._dt_exp,
                                   statistics=self.statistics, columns=self.columns)
        except RuntimeError as err:              # every form of an out-of-memory error derives from it
            if not memory.is_oom(err):
                raise
            note = memory.short_err(err)
            if end - begin == 1:
                raise torch.OutOfMemoryError(f"Out of memory: one recording of {group.frames:,} frames could not be "
                                             f"reduced on the card. {note}") from err
        else:
            # Nothing is written before the whole sub-batch is reduced: its frames are read again if it is halved.
            for name in ("traces", "statistics", "offset", "log_scale", "finite"):
                getattr(group, name)[into].copy_(getattr(reduced, name))
            return
        # Outside the except: while the error is held, its traceback holds the failed sub-batch's tensors.
        middle = begin + (end - begin) // 2
        log.warning(f"Out of memory reducing {end - begin:,} recordings of {group.frames:,} frames on the card; "
                    f"reducing them again in two parts, of {middle - begin:,} and {end - middle:,} recordings, where a "
                    f"set whose numbers depend on the recordings beside them may differ from the batch reduced whole. "
                    f"{note}")
        memory.release_device_memory(self._card)
        self._reduce(batch, first, group, begin, middle)
        self._reduce(batch, first, group, middle, end)

    def _empty(self, row: torch.Tensor, slot: torch.Tensor, frames: torch.Tensor,
               kept: torch.Tensor) -> list[tuple[int, SetGroup]]:
        """The batch's groups to be filled, on the card, each with the place of its first recording: a group a length,
        the longest first, each recording's row and slot in the batch's order, and the variables its design keeps
        (``kept``, (recordings, variables), in that order)."""
        lengths, sizes = torch.unique_consecutive(frames, return_counts=True)
        made, first = [], 0
        card, entries, variables = self._card, len(self._at), len(self.variables)
        for length, size in zip(lengths.tolist(), sizes.tolist()):
            made.append((first, SetGroup(
                frames=int(length), row=row[first:first + size].to(card), slot=slot[first:first + size].to(card),
                traces=torch.empty((size, variables, length), dtype=torch.float32, device=card),
                drive=torch.empty((size, entries, length), dtype=torch.float32, device=card),
                statistics=torch.empty((size, self._width), dtype=torch.float32, device=card),
                offset=torch.empty((size, variables), dtype=torch.float32, device=card),
                log_scale=torch.empty((size, variables), dtype=torch.float32, device=card),
                kept=kept[first:first + size].to(card),
                finite=torch.empty(size, dtype=torch.bool, device=card))))
            first += size
        return made


@dataclass(frozen=True, eq=False)
class _Batch:
    """What a batch's parts read: each recording's row and slot, its clock, its parameters, start, channel scale and
    offset (on the processor), its packed drive (None for a batch of spontaneous recordings), its drive's factor and its
    tones (on the card), the batch's keys, the groups its parts are copied into and its sub-batches reduced into, each
    with its first place, and the elements those groups hold on the card, the batch's results."""
    row: torch.Tensor
    slot: torch.Tensor
    clk: fused.MixedClock
    params: torch.Tensor
    starts: torch.Tensor
    scale: torch.Tensor
    offset: torch.Tensor
    packed: torch.Tensor | None
    factor: torch.Tensor
    tones: torch.Tensor
    key: fused.Key
    noise_key: fused.Key
    groups: list
    held: int

    @property
    def components(self) -> int:
        """The places at an entry point the batch's drive is packed in, 0 for none."""
        return 0 if self.packed is None else (int(self.packed.shape[2]) - 1) // 9


def _refuse_family_entry_points(compiled, model: str, family) -> None:
    """Refuse under the experiment an entry point ``family`` names that the model does not declare, and any for a model
    that declares none, as ``recordings.refuse_conditions`` refuses a condition on one, whether or not the family draws
    a condition: each is a track of every recording's drive returned. The sentence names the entry point and the
    model."""
    names = compiled.entry_names
    for name in family.entry_points:
        if not names:
            raise Refusal(f"The experiment's family names the entry point '{name}', but the model '{model}' declares "
                          f"no entry point, so it takes no condition: its drive is one channel per variable "
                          f"({', '.join(compiled.var_names)}), added after that variable's drift and held at "
                          f"zero.", field="experiment")
        if name not in names:
            declared = ", ".join(f"'{one}'" for one in names)
            raise Refusal(f"The experiment's family names the entry point '{name}', which the model '{model}' does "
                          f"not declare: its entry points are {declared}.", field="experiment")
