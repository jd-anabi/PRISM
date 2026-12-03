"""The set encoder: the network that reads a row of recordings of different lengths, each under its own drive, as one
set, and maps it to the representation a posterior's flow is conditioned on; the scaling it holds; and each chosen
number's flag.

WHAT IT READS. A batch as the set simulation call returns it (``SetBatch``, core/SBI/set_simulation.py), its recordings
in groups of one length: each recording's row and slot; its trace, its frames less their mean over their standard
deviation; its drive at each of the family's entry points, over that entry point's reference amplitude, 0 throughout
for a spontaneous recording; the chosen sets' numbers; its offset and its log scale, the mean and the log of that
deviation; and whether these are finite. A group's traces and drive are as long as the group, and no two recordings
share a row and a slot. Beside it, the tags of the batch's designs (``design_draws.tag_features``), (rows, slots,
components, n_tag): each component's kind, entry point, settings placed in their boxes and sign, all 0 for a component
that is absent. Tags of another shape than the designs and the encoder give, and a group whose traces or drive are not
as long as the group, are refused.

THE ELEMENT. Each recording becomes one vector, its element, from five parts joined:
    * the learned part's two branches, the hybrid representation's (core/SBI/hybrid.py), each pooled by its mean and
      its maximum over time: one-dimensional convolutions over the trace and the drive's tracks, a channel each, of
      widths 16, 32, 64, 64, 64 and 64, each of kernel 9, stride 4 and padding 4 and followed by a GELU; and
      convolutions over the trace's log-magnitude spectrogram (a short-time Fourier transform of windows of 1,024
      frames, 256 apart, under a Hann window, the log of one plus each magnitude; the 513 frequency bins are the
      channels of convolutions over time of widths 128, 64 and 64, kernel 3, each followed by a GELU);
    * the numbers, the offset and the log scale, scaled (THE SCALING, below);
    * the condition's tag: a small network, Linear(n_tag, 32), GELU, Linear(32, 32), of each present component's tag,
      summed over the components, so that their order does not matter, and 0 for a spontaneous recording;
    * the log of its length placed in the box of lengths, (log(frames times the frame interval) - log(lo)) / (log(hi) -
      log(lo)) - 0.5, from -0.5 at the box's shortest to 0.5 at its longest (0 for a box of one length).
The element network, Linear(-, 128), GELU, Linear(128, the element's width), maps the join to the element. Without its
learned part the encoder reads the numbers, the offset, the log scale, the tag and the length alone; a choice holds the
learned part or a set's numbers, and one that holds neither is refused.

THE POOL. A row's elements are pooled over its recordings that are present and finite: their mean and their maximum
(each 0 for a row with none), and the log of their count (0 for none, as for one). The final network, Linear(twice the
element's width plus one, 128), GELU, Linear(128, width), maps the pool to the row's representation, by default 8
times ceil(2 times the inferred parameters / 8) wide, and never narrower than twice the inferred parameters. A
recording that is not finite is out of the pool and out of its count, its row read while one finite recording remains;
a row with none is unreadable, and its representation, the final network's reading of a pool of zeros, finite. Each
element is placed at its row and slot, which no other recording of the batch shares (the set simulation call places a
recording at each present slot of its designs; nothing here checks it), never added into another, and the elements are
summed over the slots one slot at a time, in order: the sum is taken in one order on the processor and on the card, so
that the same batch gives the same bits, and an empty slot, which adds nothing, changes nothing, bit for bit. The order
of a row's recordings changes the sum by its rounding alone.

THE SCALING (``fit_set_scaling``). Each number, the offset and the log scale is clipped at its 0.1 and 99.9 percentiles
over a batch's finite recordings, as numpy's linear percentile computes them in double precision, and standardised by
the clipped values' mean and population standard deviation, a deviation of 0 read as 1: the hybrid representation's
scaling, one for every slot. A number a flag marks is fitted over the recordings where its flag is 1 alone, and enters
the element as exactly 0 where its flag is 0: what its set holds there (0 in the generic set, a sentinel in today's
features) is no measurement, and standardised it would read as one; one whose flag is 1 for no recording is held at 0
(clipped at 0 and 0). A flag passes as it is, 0 or 1:
its scaling clips it at 0 and 1, less 0, over 1, and the element takes it unscaled whatever scaling is loaded. The
encoder holds the scaling as buffers alone, never trained, and reports the one it holds (``SetEncoder.scaling``), so
that a state loaded into it brings its own.

THE FLAGS (``flags_of``): each chosen number's flag, by its place among the chosen numbers: the place of the flag that
marks it, from its set's account (core/SBI/statistic_sets.py); a flag's own place for a flag; and -1 for a number no
flag marks. A number reads one flag: a number two flags mark is refused.

THE SHORTEST RECORDING. torch's short-time Fourier transform pads a recording at each end by half a window, reflected
from the recording itself, which a recording of 512 frames or fewer cannot give: the learned part reads recordings of
``FEWEST_LEARNED_FRAMES``, 513, or more. An encoder with the learned part refuses a box of lengths whose shortest
recording is shorter (the fewest whole frames the box holds, an end within ``experiments.FRAME_TOLERANCE`` of a whole
number of frames counted as that number, as the grid of lengths counts it), and refuses a group of recordings that is.

A batch runs through the encoder at once, in float32 on its device; its tags are copied there. Nothing here writes a
file; of the front ends, only the command line's ``sets`` family (core/tool/sets.py) reaches this module, and the window
does not yet.
"""
from __future__ import annotations

import math
import numbers

import numpy as np
import torch
from torch import nn

from core.experiments import FRAME_TOLERANCE
from core.SBI import statistic_sets
from core.SBI.hybrid import Scaling, convolutions

# The learned part's shape, the hybrid representation's.
_TRACE_WIDTHS = (16, 32, 64, 64, 64, 64)
_TRACE_KERNEL, _TRACE_STRIDE = 9, 4
_N_FFT, _HOP = 1024, 256
_SPECTROGRAM_WIDTHS = (128, 64, 64)
_SPECTROGRAM_KERNEL = 3
# The tag's width, and the hidden width of the element's and the final network.
_TAG_WIDTH = 32
_HIDDEN = 128
# The percentiles each input is clipped at, the hybrid representation's.
_CLIPPED_AT = (0.1, 99.9)
#: The fewest frames a recording the learned part reads may hold: the spectrogram's padding, half a window reflected
#: from the recording at each end, needs one frame more than it pads.
FEWEST_LEARNED_FRAMES = _N_FFT // 2 + 1


# ── the flags ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def flags_of(chosen) -> tuple[int, ...]:
    """Each chosen number's flag, as ``SetEncoder`` and ``fit_set_scaling`` take them, for ``chosen``, a
    ``statistic_sets.Chosen`` or several, their numbers joined in the order chosen (``statistic_sets.compute``): the
    place among them of the flag that marks the number, from its set's account; a flag's own place for a flag; and -1
    for a number that no flag chosen beside it marks. A ValueError for a chosen number two of its set's flags mark: the
    encoder reads one flag a number."""
    parts = (chosen,) if isinstance(chosen, statistic_sets.Chosen) else tuple(chosen)
    flags, first = [], 0
    for part in parts:
        names = part.names
        places = {name: first + i for i, name in enumerate(names)}
        marked_by = {}
        for flag, marked in part.set.flags.items():
            for name in marked:
                if name in places and marked_by.setdefault(name, flag) != flag:
                    raise ValueError(f"Number {name!r} of the set {part.set.name!r} is marked by two flags, "
                                     f"{marked_by[name]!r} and {flag!r}: the encoder reads one flag a number.")
        flags += [places[name] if name in part.set.flags else places.get(marked_by.get(name), -1) for name in names]
        first += len(names)
    return tuple(flags)


def _flag_places(flags, n_numbers: int) -> tuple[int, ...]:
    """Each input's flag, the numbers' from ``flags`` (as ``flags_of`` gives them), then -1 for the offset and the log
    scale. A ValueError for flags that are not one a number, a place that is not -1 or a number's, and a number marked
    by one that is not a flag (a flag is its own)."""
    flags = tuple(flags)
    if len(flags) != n_numbers or any(isinstance(flag, bool) or not isinstance(flag, numbers.Integral)
                                      for flag in flags):
        raise ValueError(f"The flags are one whole number for each of the {n_numbers} numbers; got {flags!r}.")
    for place, flag in enumerate(flags):
        if not -1 <= flag < n_numbers:
            raise ValueError(f"Number {place}'s flag is {flag}: a flag is -1, for none, or the place of one of the "
                             f"{n_numbers} numbers.")
        if flag >= 0 and flags[flag] != flag:
            raise ValueError(f"Number {place} is marked by number {flag}, which is not a flag: a flag is its own "
                             f"flag, and number {flag}'s is {flags[flag]}.")
    return tuple(int(flag) for flag in flags) + (-1, -1)


# ── the scaling ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _inputs(group) -> torch.Tensor:
    """Each recording's numbers, then its offset and its log scale: (n, numbers + 2), in the scaling's order."""
    return torch.cat([group.statistics, group.offset[:, None], group.log_scale[:, None]], dim=1)


def fit_set_scaling(batch, flags) -> Scaling:
    """The scaling of ``batch``'s recordings (a ``SetBatch``), over its finite recordings alone (the module's account):
    for each number, the offset and the log scale, its 0.1 and 99.9 percentiles, numpy's linear percentile in double
    precision, as the bounds, and the values clipped at them, their mean and population standard deviation, a deviation
    of 0 read as 1. A number ``flags`` marks (``flags_of``) is fitted over the recordings where its flag is 1 alone, and
    held at 0 where it is 1 for none (its bounds and its mean 0, its deviation 1); a flag is held as it is (its bounds 0
    and 1, its mean 0, its deviation 1). A ValueError for numbers of another width than the flags', and when no
    recording is finite."""
    flags = tuple(flags)
    n_numbers = len(flags)
    widths = sorted({int(group.statistics.shape[1]) for group in batch.groups} - {n_numbers})
    if widths:
        raise ValueError(f"The flags are one for each of {n_numbers} numbers, and the batch's recordings hold "
                         f"{widths[0]}.")
    places = _flag_places(flags, n_numbers)
    parts = [_inputs(group)[group.finite] for group in batch.groups]
    data = (torch.cat(parts) if parts else torch.empty((0, n_numbers + 2))).to("cpu", torch.float32).numpy()
    if data.shape[0] == 0:
        count = sum(int(group.finite.numel()) for group in batch.groups)
        raise ValueError(f"The scaling reads finite recordings alone, and none of the {count:,} handed in is.")
    columns = n_numbers + 2
    lo, hi, mean, std = np.zeros(columns), np.zeros(columns), np.zeros(columns), np.ones(columns)
    for column, flag in enumerate(places):
        if flag == column:                          # a flag: held as it is
            hi[column] = 1.0
            continue
        values = data[:, column] if flag < 0 else data[data[:, flag] == 1, column]
        if values.size == 0:                        # a flagged number whose flag is 1 for no recording: held at 0
            continue
        values = values.astype(np.float64)
        lo[column], hi[column] = np.percentile(values, _CLIPPED_AT)
        clipped = np.clip(values, lo[column], hi[column])
        mean[column] = clipped.mean()
        deviation = clipped.std()
        std[column] = deviation if deviation > 0 else 1.0
    return Scaling(*(torch.from_numpy(part).to(torch.float32) for part in (lo, hi, mean, std)))


# ── the network ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _in_order(x: torch.Tensor, dim: int) -> torch.Tensor:
    """``x`` summed over ``dim`` one place at a time, in order: a sum taken in one order on any device, to which a
    place holding 0 adds nothing, bit for bit."""
    places = x.unbind(dim)
    if not places:
        return x.sum(dim)
    total = places[0]
    for place in places[1:]:
        total = total + place
    return total


def _shortest_frames(lo: float, frame_interval: float) -> int:
    """The fewest whole frames of ``frame_interval`` a recording at least ``lo`` long holds, ``lo`` within
    ``FRAME_TOLERANCE`` of a whole number of frames counted as that number, as the grid of lengths counts a box's low
    end."""
    return math.ceil(lo / frame_interval * (1 - FRAME_TOLERANCE))


class SetEncoder(nn.Module):
    """The set encoder (the module's account), for recordings of ``n_numbers`` chosen numbers, each with its flag
    (``flags``, as ``flags_of`` gives them), a drive at ``n_entries`` entry points and components tagged by ``n_tag``
    numbers, lengths inside ``length_box`` (its two ends, in the unit of ``frame_interval``, the frame interval), and a
    posterior of ``n_params`` inferred parameters. ``scaling`` (``fit_set_scaling``'s, of ``n_numbers + 2`` columns)
    is held as the buffers ``lo``, ``hi``, ``mean`` and ``std`` alone, and read back from them as ``scaling``;
    ``learned`` keeps the learned part's two branches; ``element_width`` is the element's width and ``width`` the
    representation's, by default 8 times ceil(2 times ``n_params`` / 8).

    A ValueError for a choice with nothing to read (no learned part and no numbers), a scaling of another width, flags
    that do not fit (``flags_of``), a box of lengths that is not two finite numbers above 0, the low one first, a frame
    interval that is not a finite number above 0, a representation narrower than twice the inferred parameters, and,
    with the learned part, a box whose shortest recording holds fewer than ``FEWEST_LEARNED_FRAMES``."""

    def __init__(self, *, n_numbers: int, scaling: Scaling, flags: tuple[int, ...], n_entries: int, n_tag: int,
                 n_params: int, length_box: tuple[float, float], frame_interval: float, learned: bool = True,
                 element_width: int = 64, width: int | None = None):
        super().__init__()
        if not learned and n_numbers == 0:
            raise ValueError("A choice with nothing to read: it holds neither the learned part nor any statistic "
                             "set's numbers, and the offset, the log scale, the tag and the length alone are no "
                             "choice. Choose the learned part, a set, or both.")
        columns = n_numbers + 2
        if any(tuple(part.shape) != (columns,) for part in (scaling.lo, scaling.hi, scaling.mean, scaling.std)):
            raise ValueError(f"The scaling holds {scaling.lo.numel()} columns; an encoder of {n_numbers} numbers reads "
                             f"{columns}: its numbers, then the offset and the log scale.")
        places = _flag_places(flags, n_numbers)
        lo, hi = (float(end) for end in length_box)
        if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= hi):
            raise ValueError(f"The box of lengths is two finite lengths above 0, the shorter first; got "
                             f"{tuple(length_box)!r}.")
        if (isinstance(frame_interval, bool) or not isinstance(frame_interval, numbers.Real)
                or not (math.isfinite(frame_interval) and frame_interval > 0)):
            raise ValueError(f"The frame interval is a finite number above 0; got {frame_interval!r}.")
        if learned and _shortest_frames(lo, frame_interval) < FEWEST_LEARNED_FRAMES:
            raise ValueError(f"The learned part reads each recording's spectrogram in windows of {_N_FFT:,} frames, "
                             f"padded at each end by half a window reflected from the recording itself, so it reads "
                             f"recordings of {FEWEST_LEARNED_FRAMES} frames or more; the box of lengths, from {lo!r} "
                             f"to {hi!r} at frames of {frame_interval!r}, holds recordings of "
                             f"{_shortest_frames(lo, frame_interval):,} frames.")
        least = 2 * int(n_params)
        width = 8 * math.ceil(least / 8) if width is None else int(width)
        if width < least:
            raise ValueError(f"The representation is at least twice the inferred parameters wide, {least} for "
                             f"{n_params}; got a width of {width}.")
        self.n_numbers, self.n_entries, self.n_tag = int(n_numbers), int(n_entries), int(n_tag)
        self.learned, self.element_width, self.width = bool(learned), int(element_width), width
        self.length_box, self.frame_interval = (lo, hi), float(frame_interval)
        for name in ("lo", "hi", "mean", "std"):
            self.register_buffer(name, getattr(scaling, name).detach().to(torch.float32).clone())
        # Each input's flag (the offset and the log scale have none): where it is read, whether the input has one, and
        # whether it is one.
        place, own = torch.tensor(places, dtype=torch.int64), torch.arange(columns)
        self.register_buffer("flag_index", torch.where(place >= 0, place, own), persistent=False)
        self.register_buffer("flagged", place >= 0, persistent=False)
        self.register_buffer("is_flag", place == own, persistent=False)
        joined = columns + _TAG_WIDTH + 1
        if learned:
            self.trace_branch = convolutions(1 + self.n_entries, _TRACE_WIDTHS, _TRACE_KERNEL, _TRACE_STRIDE)
            self.register_buffer("window", torch.hann_window(_N_FFT), persistent=False)
            self.spectrogram_branch = convolutions(_N_FFT // 2 + 1, _SPECTROGRAM_WIDTHS, _SPECTROGRAM_KERNEL, 1)
            joined += 2 * _TRACE_WIDTHS[-1] + 2 * _SPECTROGRAM_WIDTHS[-1]
        self.tag_network = nn.Sequential(nn.Linear(self.n_tag, _TAG_WIDTH), nn.GELU(),
                                         nn.Linear(_TAG_WIDTH, _TAG_WIDTH))
        self.element_network = nn.Sequential(nn.Linear(joined, _HIDDEN), nn.GELU(),
                                             nn.Linear(_HIDDEN, self.element_width))
        self.final_network = nn.Sequential(nn.Linear(2 * self.element_width + 1, _HIDDEN), nn.GELU(),
                                           nn.Linear(_HIDDEN, self.width))

    @property
    def scaling(self) -> Scaling:
        """The scaling the encoder holds, read back from its buffers as float32 copies on the processor: the one it was
        built with, or the one a state loaded into it brought."""
        return Scaling(**{name: getattr(self, name).detach().to("cpu", torch.float32, copy=True)
                          for name in ("lo", "hi", "mean", "std")})

    def forward(self, batch, tags: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The representation of each row of ``batch`` (a ``SetBatch``), its tags ``tags`` (``tag_features``' of the
        batch's designs), and whether the row holds a finite recording: ``(rows, width)`` float32 and ``(rows,)`` bool,
        on the encoder's device.

        No two recordings of ``batch`` share a row and a slot, as the set simulation call lays a batch out, a recording
        at each present slot of its designs: each element is written at a place of its own, and the same batch's giving
        the same bits, on either device, and each row's reading its own recordings alone rest on it. Nothing here
        checks it, which would wait on the card at every call.

        A ValueError as ``elements`` gives one."""
        read = self._read(batch, tags)
        rows, slots = int(tags.shape[0]), int(tags.shape[1])
        device = self.lo.device
        placed = torch.zeros((rows, slots, self.element_width), dtype=torch.float32, device=device)
        held = torch.zeros((rows, slots), dtype=torch.bool, device=device)
        if read:
            at = (torch.cat([group.row for group, _element, _finite in read]),
                  torch.cat([group.slot for group, _element, _finite in read]))
            finite = torch.cat([finite for _group, _element, finite in read])
            element = torch.cat([element for _group, element, _finite in read])
            # Each element at its row and slot, each place written once: nothing is added in an order of its own.
            placed = placed.index_put(at, element.masked_fill(~finite[:, None], 0.0))
            held = held.index_put(at, finite)
        count = held.sum(dim=1)
        some = count > 0
        counted = count.clamp(min=1).to(torch.float32)
        mean = _in_order(placed, dim=1) / counted[:, None]
        largest = placed.masked_fill(~held[:, :, None], -math.inf).amax(dim=1).masked_fill(~some[:, None], 0.0)
        return self.final_network(torch.cat([mean, largest, torch.log(counted)[:, None]], dim=1)), some

    def elements(self, batch, tags: torch.Tensor) -> list[torch.Tensor]:
        """Each group's element vectors, for ``batch`` (a ``SetBatch``) and its tags ``tags``: a ``(n, element width)``
        float32 tensor for each of its groups, in its order, a recording a row, NaN throughout for a recording that is
        not finite. A ValueError for a batch without its designs (None in their place); for tags of another shape
        than the batch's designs and the encoder's tag give, (rows, slots, components, tag), or that are not a tensor;
        for a group whose numbers or drive are of another width than
        the encoder's, or whose traces or drive are not as long as the group; and, with the learned part, for a group of
        fewer than ``FEWEST_LEARNED_FRAMES``."""
        return [element.masked_fill(~finite[:, None], math.nan) for _group, element, finite in self._read(batch, tags)]

    # ── the elements ──────────────────────────────────────────────────────────────────────────────────────────────────
    def _read(self, batch, tags: torch.Tensor) -> list[tuple]:
        """Each group of ``batch``, its recordings' elements and whether each is finite, the refusals ``elements``
        names made first."""
        designs = batch.designs
        if designs is None:
            raise ValueError("A batch is read with its designs, which its tags are read against; got None.")
        wanted = (int(batch.rows), int(designs.present.shape[1]), int(designs.kind.shape[2]), self.n_tag)
        if not isinstance(tags, torch.Tensor) or tuple(tags.shape) != wanted:
            given = tuple(tags.shape) if isinstance(tags, torch.Tensor) else type(tags).__name__
            raise ValueError(f"The tags are one tensor of (rows, slots, components, tag) as the batch's designs and "
                             f"the encoder's tag give them, {wanted}; got {given}.")
        for group in batch.groups:
            if group.statistics.shape[1] != self.n_numbers or group.drive.shape[1] != self.n_entries:
                points = "entry point" if self.n_entries == 1 else "entry points"
                raise ValueError(f"The encoder reads {self.n_numbers} numbers and a drive at {self.n_entries} "
                                 f"{points}; a group holds {group.statistics.shape[1]} numbers and a drive at "
                                 f"{group.drive.shape[1]}.")
            traces, drive = int(group.traces.shape[-1]), int(group.drive.shape[-1])
            if (traces, drive) != (group.frames, group.frames):
                raise ValueError(f"A group of {group.frames:,} frames holds traces of {traces:,} frames and a drive of "
                                 f"{drive:,}: a group's traces and its drive are each as long as the group.")
            if self.learned and group.frames < FEWEST_LEARNED_FRAMES:
                raise ValueError(f"The learned part reads recordings of {FEWEST_LEARNED_FRAMES} frames or more (its "
                                 f"spectrogram's windows of {_N_FFT:,} frames are padded at each end by half a window "
                                 f"reflected from the recording); a group of {group.frames:,} frames was handed in.")
        tags = tags.to(device=self.lo.device, dtype=torch.float32)
        return [(group, self._elements_of(group, tags), group.finite) for group in batch.groups]

    def _elements_of(self, group, tags: torch.Tensor) -> torch.Tensor:
        """The elements of ``group``'s recordings, (n, element width): each part read off a recording that is not
        finite as 0, so that what it holds reaches no other recording's element, nor any gradient."""
        out = ~group.finite
        n = int(out.shape[0])
        parts = []
        if self.learned:
            # Filled in place, the join being a tensor of its own (its backward keeps nothing of it): one copy of the
            # group's frames, not two.
            tracks = torch.cat([group.traces[:, None, :], group.drive], dim=1).masked_fill_(out[:, None, None], 0.0)
            coded = self.trace_branch(tracks)
            spectrum = torch.stft(tracks[:, 0], _N_FFT, _HOP, window=self.window, return_complex=True)
            heard = self.spectrogram_branch(torch.log1p(spectrum.abs()))
            parts += [coded.mean(dim=-1), coded.amax(dim=-1), heard.mean(dim=-1), heard.amax(dim=-1)]
        inputs = _inputs(group).masked_fill_(out[:, None], 0.0)
        scaled = (torch.minimum(torch.maximum(inputs, self.lo), self.hi) - self.mean) / self.std
        scaled = torch.where(self.is_flag, inputs, scaled)
        parts.append(scaled.masked_fill(self.flagged & (inputs.index_select(1, self.flag_index) == 0), 0.0))
        components = tags[group.row, group.slot]
        coded_tags = self.tag_network(components).masked_fill(~(components != 0).any(dim=-1, keepdim=True), 0.0)
        parts.append(_in_order(coded_tags, dim=1))
        parts.append(torch.full((n, 1), self._log_length(group.frames), dtype=torch.float32, device=out.device))
        return self.element_network(torch.cat(parts, dim=1))

    def _log_length(self, frames: int) -> float:
        """The log of a recording's length placed in the box of lengths: -0.5 at its shortest, 0.5 at its longest, and
        0 for a box of one length."""
        lo, hi = self.length_box
        if hi == lo:
            return 0.0
        return (math.log(frames * self.frame_interval) - math.log(lo)) / (math.log(hi) - math.log(lo)) - 0.5
