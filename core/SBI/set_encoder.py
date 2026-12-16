"""The set encoder: the network that reads a row of recordings of different lengths, each under its own drive, as one
set, and maps it to the representation a posterior's flow is conditioned on; the scaling it holds; and each chosen
number's flag.

WHAT IT READS. A batch as the set simulation call returns it (``SetBatch``, core/SBI/set_simulation.py), its recordings
in groups of one length: each recording's row and slot; its traces, each variable's frames less their mean over their
standard deviation, on a variables axis of a place a variable the encoder reads; its drive at each of the family's
entry points, over that entry point's reference amplitude, 0 throughout for a spontaneous recording; the chosen sets'
numbers; its offset and its log scale, the mean and the log of that deviation, one each a variable; the variables it
keeps; and whether these are finite. A group's traces and drive are as long as the group, and no two recordings share
a row and a slot. Beside it, the tags of the batch's designs (``design_draws.tag_features``), (rows, slots,
components, n_tag): each component's kind, entry point, settings placed in their boxes and sign, all 0 for a component
that is absent. Tags of another shape than the designs and the encoder give, a group whose traces or drive are not as
long as the group, and one whose traces hold another count of variables than the encoder's, are refused; for several
variables so is a group whose offsets, log scales or kept variables are not one a variable.

SEVERAL VARIABLES. An encoder of several variables (``n_variables``, named ``variables`` in the experiment's order)
reads their numbers laid out as the statistic sets lay several variables' out (``statistic_sets.columns_of``: each
variable's chosen numbers, the variables in their order, then each pair's numbers, then a presence flag a variable),
and is told which variable each number is of by the names of the numbers' parts (``sets``, the columns' ``parts``). A
variable a recording hides enters as exactly 0, whatever the recording holds of it: its trace, so its spectrogram, its
numbers and the numbers of each pair it is in, its offset and its log scale, each a select, so that nothing it holds,
a number that is not finite among it, reaches an element, the scaling or the range the training read; and each
presence flag is read from the variables the recording keeps. An encoder of one variable reads none of this: its
layers, its first draws and its reading are those an encoder read before several variables were read, bit for bit.

THE ELEMENT. Each recording becomes one vector, its element, from five parts joined:
    * the learned part's two branches, the hybrid representation's (core/SBI/hybrid.py), each pooled by its mean and
      its maximum over time: one-dimensional convolutions over the traces and the drive's tracks, a channel each
      (each variable's trace, in the variables' order, then each entry point's track), of widths 16, 32, 64, 64, 64
      and 64, each of kernel 9, stride 4 and padding 4 and followed by a GELU; and convolutions over each trace's
      log-magnitude spectrogram (a short-time Fourier transform of windows of 1,024 frames, 256 apart, under a Hann
      window, the log of one plus each magnitude; the 513 frequency bins of each variable, a variable's after
      another's, are the channels of convolutions over time of widths 128, 64 and 64, kernel 3, each followed by a
      GELU);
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
the element as exactly 0 where its flag is 0: what its set holds there (0 in the generic set, a sentinel in the
hand-made features) is no measurement, and standardised it would read as one; one whose flag is 1 for no recording is
held at 0 (clipped at 0 and 0). A flag passes as it is, 0 or 1:
its scaling clips it at 0 and 1, less 0, over 1, and the element takes it unscaled whatever scaling is loaded. For
several variables the scaling's columns are the numbers, then each variable's offset, then each variable's log scale,
each a column of its own; a variable's offset and log scale are marked by its presence flag, so that each is fitted
over the recordings that keep its variable alone and enters as exactly 0 where a recording hides it; and a hidden
variable's inputs are read as 0 (SEVERAL VARIABLES), so that nothing a recording holds of a variable it hides enters
the scaling. The encoder holds the scaling as buffers alone, never trained, and reports the one it holds
(``SetEncoder.scaling``), so that a state loaded into it brings its own.

THE RANGE THE TRAINING READ (``SetEncoder.widen``). Beside the scaling the encoder holds, as the buffers ``seen_lo`` and
``seen_hi``, each input's least and largest value over every recording its training read: each number, the offset and
the log scale, raw, as the scaling's clip reads them, over each training batch's finite recordings, a number whose flag
is 0 left out (what its set holds there is no measurement), every input of a variable the recording hides left out,
and a flag read always (``SetEncoder.range_read``). They
start empty, at +inf and -inf; the trainer widens them by each training batch and by nothing else, and nothing the
encoder reads moves them. They are the encoder's state, kept with a kept training and with the posterior, so that a
resume puts them back. A recording's numbers are its own whatever it is read beside, so the padding of a run of lengths
read in one launch never reaches them. An inference holds each recording's numbers to them
(core/SBI/set_inference.py).

THE FLAGS (``flags_of``, the statistic sets' own, core/SBI/statistic_sets.py): each chosen number's flag, by its place
among the chosen numbers: the place of the flag that marks it, from its set's account; a flag's own place for a flag;
and -1 for a number no flag marks. A number reads one flag: a number two flags mark is refused.

THE SHORTEST RECORDING. torch's short-time Fourier transform pads a recording at each end by half a window, reflected
from the recording itself, which a recording of 512 frames or fewer cannot give: the learned part reads recordings of
``FEWEST_LEARNED_FRAMES``, 513, or more. An encoder with the learned part refuses a box of lengths whose shortest
recording is shorter (the fewest whole frames the box holds, an end within ``experiments.FRAME_TOLERANCE`` of a whole
number of frames counted as that number, as the grid of lengths counts it), and refuses a group of recordings that is.

THE READING (``read_buckets``). A batch's lengths are read in runs, ascending, a run taking the next length while it is
at most 1 + ``READ_WASTE`` times the run's shortest, and each run in one launch of each layer over its recordings,
padded with zeros to its longest: each layer's positions past a recording's own output length, read from each
convolution's own kernel, stride, padding and dilation, are set to 0 before the next layer, so that each position a
recording keeps reads what it reads alone; the time pools are taken over its own positions alone; and the spectrogram's
reflected ends are made at its own length before the transform, so that its windows are its own. A run of one group is
read as that group alone. This rests on what each branch is, which the encoder checks once, when it is built: each a
row of one-dimensional convolutions padded with zeros, each followed by a GELU, and each of the spectrogram's keeping
its input's length, so that one mask of a recording's own windows serves every one of them. The numbers, the tags and
the element network read the whole batch at once. The runs are the batch's lengths' alone, no measurement and no device
read, so that a batch reads the same whenever and wherever it is read; a recording reads as it does alone within the
rounding of a launch of another shape. The step is bound by its launches, not by the card's arithmetic, so that fewer
launches train on more rows an hour; what the padding costs in memory is counted by the set trainer's room
(core/SBI/set_training.py) at the most a recording is padded, in whole frames (``most_padded``).

THE PARTS (``SetEncoder.parts``). What an element is read from, part by part, each with its shape: the learned part's
``response`` (the trace the trace branch reads, one number held over a recording's frames), ``drive`` (the drive's
tracks it reads, one number an entry point) and ``spectrogram`` (the log magnitudes the spectrogram branch reads, one
spectrum held over a recording's windows); the numbers' parts, when the encoder was built with them (``sets``, each a
name and its count of numbers, as ``statistic_sets.Columns.parts`` names them), each its numbers after the scaling:
``numbers:<set>`` for each chosen set, a set chosen again named by its turn (``numbers:generic#2``, the second choice
of the generic set), so that each choice is a part of its own; ``offset_scale``, the offset and the log scale after the
scaling; ``tag``, the coded tag, after the tag network and the sum over the components; and ``log_length``, the length
placed in the box. For several variables each variable's response and spectrogram are parts of their own,
``response:<variable>`` and ``spectrogram:<variable>``, beside the one drive; the numbers' parts are named as their
columns name them (``numbers:<set>@<variable>``, a pair's ``numbers:<set>@<first>-<second>``, and ``presence``, the
presence flags); each variable's offset and log scale are ``offset_scale@<variable>``; and each variable is one part
more, ``variable:<variable>``, everything the encoder reads of it at once: its response and its spectrogram, its
numbers and those of each pair it is in, its offset and its log scale, in that order, so that one value replaces all
of it. ``forward`` and ``elements`` take ``replaced``, a value for each part named, which enters the element where the
part is read, in the padded reading as alone: over each finite recording's own frames or windows, the padding past them
0 as before; a number where the range the training read reads it (``range_read``), a number whose flag is down left 0;
the tag under a condition alone, a spontaneous recording's left 0; the rest for each finite recording; a variable's
part where the recording keeps its variable alone. A recording that is not finite reads as it does, and nothing
replaced moves the range the training read. With none replaced the reading is the encoder's own, bit for bit; a
variable's part and one of its own named together are refused, since one value would replace the other.
``part_sums`` gives, for each part, each recording's value as it enters
summed over the recordings that read it, and their count: a track's mean over its own frames, a spectrum's over its own
windows, and the rest as they enter, so that a caller can replace a part by its mean over a draw of rows.

A batch runs through the encoder at once, in float32 on its device; its tags are copied there. Nothing here writes a
file. Both front ends reach this module through the set trainer, the set records and the checks and the inference
that read them: the command line's ``sets`` family (core/tool/sets.py), and the window's Training, Checks, Inference
and Narrowing round steps.
"""
from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from fractions import Fraction
from types import SimpleNamespace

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
#: How far a run of lengths read in one launch reaches: a run takes each next length up to 1 + ``READ_WASTE`` times its
#: shortest. Measured on the development family (16 lengths of 1 to 10 s, a batch of 2^23 frames) under a limit of
#: 6 GiB: at 0.4, six runs, a recording padded at most 1.36 times; a step's launches about 6,300 against 8,600 read a
#: length a launch, 21 batches a call against 28, a pass of 32,768 rows in about 68 s against 78 s, about 1.73 million
#: rows an hour against 1.51. With the room counting the padding as the trainer counts it, 0.6 trained on about as
#: many as 0.4 (1.67 million against 1.69, one run each). Runs of two lengths (0.17) were measured only with the
#: padding counted as the batch's share of the room times the padding factor, where they trained on 1.68 million
#: against 0.4's 1.64.
READ_WASTE = 0.4


# ── the flags ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def flags_of(chosen) -> tuple[int, ...]:
    """Each chosen number's flag, as ``SetEncoder`` and ``fit_set_scaling`` take them, for ``chosen``, a
    ``statistic_sets.Chosen`` or several, their numbers joined in the order chosen (``statistic_sets.compute``): the
    place among them of the flag that marks the number, from its set's account; a flag's own place for a flag; and -1
    for a number that no flag chosen beside it marks. A ValueError for a chosen number two of its set's flags mark: the
    encoder reads one flag a number. The flags are the statistic sets' own (``statistic_sets.flags_of``), which lay out
    the flags of several variables' numbers too (``statistic_sets.columns_of``)."""
    return statistic_sets.flags_of(chosen)


def _flag_places(flags, n_numbers: int, presence: Sequence[int] = ()) -> tuple[int, ...]:
    """Each input's flag: the numbers' from ``flags`` (as ``flags_of`` gives them), then the offset's and the log
    scale's, -1 each for one variable; for several, ``presence`` the place among the numbers of each variable's presence
    flag, in the variables' order, each variable's offset, then each variable's log scale, marked by its variable's
    presence flag. A ValueError for flags that are not one a number, a place that is not -1 or a number's, a number
    marked by one that is not a flag (a flag is its own), and a presence flag that is not a flag."""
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
    for place in presence:
        if flags[place] != place:
            raise ValueError(f"Number {place} is a variable's presence flag, which marks its offset and its log scale, "
                             f"and it is not a flag: its flag is {flags[place]}.")
    return tuple(int(flag) for flag in flags) + ((-1, -1) if not presence else tuple(presence) * 2)


# ── the variables ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _variables_of(n_variables, variables) -> tuple[int, tuple[str, ...]]:
    """``n_variables`` and ``variables``, their names, checked: a whole number from 1, and for several variables as many
    names, each once (one variable may go unnamed). A ValueError otherwise."""
    if isinstance(n_variables, bool) or not isinstance(n_variables, numbers.Integral) or n_variables < 1:
        raise ValueError(f"The count of variables is a whole number from 1; got {n_variables!r}.")
    names = tuple(str(name) for name in variables)
    if (names or n_variables > 1) and (len(names) != n_variables or len(set(names)) != len(names)):
        raise ValueError(f"An encoder of {n_variables} variables names each of them once, in their order; got "
                         f"{list(names)}.")
    return int(n_variables), names


def _numbers_parts(sets, n_numbers: int, n_variables: int, variables: tuple[str, ...]) -> tuple:
    """The numbers' parts ``sets`` names (each a name and its count of numbers, as ``statistic_sets.Columns.parts``
    names them), each with its first number and its count; the variables each part is of, by their places; and the
    places of the presence flags, none for one variable. For one variable every part is of it, and named
    ``numbers:<set>``; for several, a part is named ``numbers:<set>@<variable>``, of that variable,
    ``numbers:<set>@<first>-<second>``, of that pair, or ``presence``, the variables' presence flags, one a variable,
    which is of none, and the parts are named whole. A ValueError for counts that are not the encoder's numbers, a part
    named otherwise, and, for several variables, no parts or no presence flags."""
    listed = [(str(name), int(count)) for name, count in sets]
    named, first = [], 0
    for name, count in listed:
        named.append((name, first, count))
        first += count
    if listed and first != n_numbers:
        raise ValueError(f"The numbers' parts named, {listed}, are each part's name and its count of numbers, "
                         f"{n_numbers} in all; they are not the encoder's.")
    if n_variables == 1:
        wrong = [name for name, _count in listed if not name.startswith("numbers:")]
        if wrong:
            raise ValueError(f"The numbers' parts are named as the statistic sets' columns name them "
                             f"(statistic_sets.columns_of), numbers:<set>; got {wrong}.")
        return tuple(named), ((0,),) * len(named), ()
    if not listed:
        raise ValueError(f"An encoder of the {n_variables} variables {list(variables)} is built with its numbers' "
                         f"parts, as the statistic sets' columns name them (statistic_sets.columns_of), which say "
                         f"which variable each number is of; got none.")
    places = {name: v for v, name in enumerate(variables)}
    owners, presence = [], ()
    for name, first, count in named:
        if name == "presence" and count == n_variables:
            owners.append(())
            presence = tuple(range(first, first + count))
            continue
        head, at, owner = name.rpartition("@")
        pair = owner.split("-")
        if at and head.startswith("numbers:") and owner in places:
            owners.append((places[owner],))
        elif (at and head.startswith("numbers:") and len(pair) == 2 and all(one in places for one in pair)
              and pair[0] != pair[1]):
            owners.append((places[pair[0]], places[pair[1]]))
        else:
            raise ValueError(f"The part {name!r} of {count} numbers is no part of the variables {list(variables)}: a "
                             f"part of an encoder of several variables is named numbers:<set>@<variable>, "
                             f"numbers:<set>@<first>-<second> or presence, the presence flags, one a variable.")
    if not presence:
        raise ValueError(f"The numbers' parts {[name for name, _count in listed]} hold no presence flags, one for each "
                         f"of the variables {list(variables)}, which mark each variable's numbers, offset and log "
                         f"scale.")
    return tuple(named), tuple(owners), presence


def _owned(n_numbers: int, n_variables: int, parts, owners) -> torch.Tensor:
    """Which inputs each variable holds, ``(variables, numbers + 2 times the variables)`` bool: its numbers, the
    numbers of each pair it is in, its offset and its log scale; the presence flags are of none."""
    owned = torch.zeros((n_variables, n_numbers + 2 * n_variables), dtype=torch.bool)
    for (_name, first, count), held in zip(parts, owners):
        for v in held:
            owned[v, first:first + count] = True
    for v in range(n_variables):
        owned[v, n_numbers + v] = owned[v, n_numbers + n_variables + v] = True
    return owned


# ── the scaling ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _inputs(group) -> torch.Tensor:
    """Each recording's numbers, then each variable's offset, then each variable's log scale: (n, numbers + 2 times
    the variables), in the scaling's order; for one variable its numbers, its offset and its log scale."""
    return torch.cat([group.statistics, group.offset, group.log_scale], dim=1)


def _shown(group, owned: torch.Tensor | None,
           presence: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``group``'s inputs (``_inputs``) as the encoder reads them, on the group's device, and which of them are of a
    variable the recording hides, None for one variable: for several (``owned``, as ``_owned`` gives it, and
    ``presence``, the places of the presence flags), each input of a hidden variable 0, a select, whatever the recording
    holds there, and each presence flag the variables the recording keeps. One variable's as they are."""
    inputs = _inputs(group)
    if owned is None:
        return inputs, None
    kept = group.kept.to(inputs.device)
    hidden = ((~kept)[:, :, None] & owned.to(inputs.device)[None]).any(dim=1)
    shown = torch.where(hidden, 0.0, inputs).index_copy(1, presence.to(inputs.device), kept.to(inputs.dtype))
    return shown, hidden


def fit_set_scaling(batch, flags, *, sets=(), variables=()) -> Scaling:
    """The scaling of ``batch``'s recordings (a ``SetBatch``), over its finite recordings alone (the module's account):
    for each number, the offset and the log scale, its 0.1 and 99.9 percentiles, numpy's linear percentile in double
    precision, as the bounds, and the values clipped at them, their mean and population standard deviation, a deviation
    of 0 read as 1. A number ``flags`` marks (``flags_of``) is fitted over the recordings where its flag is 1 alone, and
    held at 0 where it is 1 for none (its bounds and its mean 0, its deviation 1); a flag is held as it is (its bounds 0
    and 1, its mean 0, its deviation 1). For several ``variables`` (their names, in the experiment's order), their
    numbers' parts ``sets`` (as ``SetEncoder`` takes them) say which variable each number is of: the scaling reads each
    recording's inputs as the encoder does, a hidden variable's 0 and each presence flag the variables it keeps
    (SEVERAL VARIABLES), and each variable's offset and log scale, a column each, are marked by its presence flag. A
    ValueError for numbers of another width than the flags', inputs of another count of variables, parts that do not
    name the variables' numbers (``SetEncoder``), and when no recording is finite."""
    flags = tuple(flags)
    n_numbers = len(flags)
    widths = sorted({int(group.statistics.shape[1]) for group in batch.groups} - {n_numbers})
    if widths:
        raise ValueError(f"The flags are one for each of {n_numbers} numbers, and the batch's recordings hold "
                         f"{widths[0]}.")
    n_variables, variables = _variables_of(max(1, len(tuple(variables))), variables)
    parts, owners, presence = _numbers_parts(sets, n_numbers, n_variables, variables)
    places = _flag_places(flags, n_numbers, presence)
    columns = n_numbers + 2 * n_variables
    owned = None if n_variables == 1 else _owned(n_numbers, n_variables, parts, owners)
    presence_index = None if n_variables == 1 else torch.tensor(presence, dtype=torch.int64)
    inputs = [_shown(group, owned, presence_index)[0] for group in batch.groups]
    held = sorted({int(one.shape[1]) for one in inputs} - {columns})
    if held:
        raise ValueError(f"The scaling of {n_variables} variable{'s' if n_variables > 1 else ''} reads {columns} "
                         f"inputs a recording, its numbers and each variable's offset and log scale; the batch's "
                         f"recordings hold {held[0]}.")
    parts = [one[group.finite] for one, group in zip(inputs, batch.groups)]
    data = (torch.cat(parts) if parts else torch.empty((0, columns))).to("cpu", torch.float32).numpy()
    if data.shape[0] == 0:
        count = sum(int(group.finite.numel()) for group in batch.groups)
        raise ValueError(f"The scaling reads finite recordings alone, and none of the {count:,} handed in is.")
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


def _joined(tensors: list[torch.Tensor]) -> torch.Tensor:
    """``tensors`` joined along their first dimension; one tensor as it is."""
    return tensors[0] if len(tensors) == 1 else torch.cat(tensors)


# ── the runs ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def read_buckets(lengths, waste: float | None = None) -> tuple[tuple[int, ...], ...]:
    """The runs ``lengths`` are read in (the module's account), ascending: each length once, a run taking the next
    while it is at most 1 + ``waste`` times the run's shortest, ``READ_WASTE`` when ``waste`` is None. A function of
    the lengths alone."""
    waste = READ_WASTE if waste is None else float(waste)
    runs, run = [], []
    for length in sorted({int(length) for length in lengths}):
        if run and length > (1 + waste) * run[0]:
            runs.append(tuple(run))
            run = []
        run.append(length)
    if run:
        runs.append(tuple(run))
    return tuple(runs)


def most_padded(lengths, waste: float | None = None) -> tuple[int, int]:
    """The recording of ``lengths`` padded the most, read beside any of the others (``read_buckets``, at ``waste``): its
    own length and the length it is padded to, the longest of the run that begins at its own, whole frames both, so
    that a share of the room is scaled by their ratio in whole numbers; the shorter of two that are padded as much.
    ``(1, 1)`` for no lengths; a length and itself where no two lengths share a run."""
    ordered = sorted({int(length) for length in lengths})
    pairs = [(own, read_buckets(ordered[at:], waste)[0][-1]) for at, own in enumerate(ordered)]
    return max(pairs, key=lambda pair: Fraction(pair[1], pair[0]), default=(1, 1))


def read_padding(lengths, waste: float | None = None) -> float:
    """The most a recording of one of ``lengths`` is padded, read beside any of the others (``read_buckets``, at
    ``waste``): the length it is padded to over its own (``most_padded``); 1 where no two lengths share a run, and for
    none."""
    own, padded_to = most_padded(lengths, waste)
    return padded_to / own


def _check_branch(branch: nn.Sequential, name: str, *, keeps_length: bool) -> None:
    """A ValueError unless ``branch`` is what the padded reading reads (the module's account): one-dimensional
    convolutions padded with zeros, each followed by a GELU, and, where ``keeps_length``, each keeping its input's
    length, so that one mask of a recording's own windows serves every layer. ``name`` names the branch."""
    layers = list(branch)
    kinds = [type(layer).__name__ for layer in layers]
    if (len(layers) % 2 or not all(isinstance(layer, nn.Conv1d) for layer in layers[0::2])
            or not all(isinstance(layer, nn.GELU) for layer in layers[1::2])):
        raise ValueError(f"The {name} branch is read padded only as one-dimensional convolutions, each followed by a "
                         f"GELU, whose positions past a recording's own length are set to 0 between them; it holds "
                         f"{', '.join(kinds)}.")
    for at, convolution in enumerate(layers[0::2]):
        if convolution.padding_mode != "zeros" or isinstance(convolution.padding, str):
            raise ValueError(f"The {name} branch's convolution {at} is padded {convolution.padding_mode!r} by "
                             f"{convolution.padding!r}: a recording read padded reads as it does alone only through "
                             f"convolutions padded with zeros by a number of places.")
        (kernel,), (stride,), (padding,), (dilation,) = (convolution.kernel_size, convolution.stride,
                                                         convolution.padding, convolution.dilation)
        if keeps_length and (stride != 1 or 2 * padding != dilation * (kernel - 1)):
            raise ValueError(f"The {name} branch's convolution {at}, of kernel {kernel}, stride {stride}, padding "
                             f"{padding} and dilation {dilation}, does not keep its input's length: the branch is read "
                             f"over the spectrogram's windows, one mask of a recording's own windows for every layer.")


class SetEncoder(nn.Module):
    """The set encoder (the module's account), for recordings of ``n_numbers`` chosen numbers, each with its flag
    (``flags``, as ``flags_of`` gives them), a drive at ``n_entries`` entry points and components tagged by ``n_tag``
    numbers, lengths inside ``length_box`` (its two ends, in the unit of ``frame_interval``, the frame interval), and a
    posterior of ``n_params`` inferred parameters. ``scaling`` (``fit_set_scaling``'s, of ``n_numbers + 2`` columns,
    and of ``n_numbers + 2 * n_variables`` for several variables) is held as the buffers ``lo``, ``hi``, ``mean`` and
    ``std`` alone, and read back from them as ``scaling``; the range the training read as ``seen_lo`` and ``seen_hi``,
    empty until ``widen`` widens it; ``learned`` keeps the learned part's two branches; ``element_width`` is the
    element's width and ``width`` the representation's, by default 8 times ceil(2 times ``n_params`` / 8).
    ``n_variables`` is the count of variables a recording records, ``variables`` their names in the experiment's order
    (one variable may go unnamed); for several the encoder reads them as the module says (SEVERAL VARIABLES).

    ``sets``, the numbers' parts, each a name and its count of numbers, in order, as ``statistic_sets.Columns.parts``
    names them, names each part's numbers (the module's account); for one variable it reads nothing and holds no state,
    and for several it says which variable each number is of, which the encoder must be told.

    A ValueError for a choice with nothing to read (no learned part and no numbers but the presence flags), a count of
    variables that is not a whole number from 1 or names that are not one a variable, parts whose counts of numbers are
    not the encoder's or that do not name several variables' numbers (``_numbers_parts``), a scaling of another width,
    flags that do not fit (``flags_of``), a box of lengths that is not two finite numbers above 0, the low one first, a
    frame interval that is not a finite number above 0, a representation narrower than twice the inferred parameters,
    and, with the learned part, a box whose shortest recording holds fewer than ``FEWEST_LEARNED_FRAMES`` and a branch
    the padded reading cannot read (``_check_branch``)."""

    def __init__(self, *, n_numbers: int, scaling: Scaling, flags: tuple[int, ...], n_entries: int, n_tag: int,
                 n_params: int, length_box: tuple[float, float], frame_interval: float, learned: bool = True,
                 element_width: int = 64, width: int | None = None, sets: Sequence[tuple[str, int]] = (),
                 n_variables: int = 1, variables: Sequence[str] = ()):
        super().__init__()
        n_variables, variables = _variables_of(n_variables, variables)
        parts, owners, presence = _numbers_parts(sets, n_numbers, n_variables, variables)
        if not learned and n_numbers - len(presence) == 0:
            raise ValueError("A choice with nothing to read: it holds neither the learned part nor any statistic "
                             "set's numbers, and the offset, the log scale, the tag and the length alone are no "
                             "choice. Choose the learned part, a set, or both.")
        # Each part of the numbers, its first number and its count, as its columns name it: numbers:generic, then
        # numbers:generic#2 for a set chosen again; numbers:generic@x for a variable's among several.
        self.sets = parts
        columns = n_numbers + 2 * n_variables
        if any(tuple(part.shape) != (columns,) for part in (scaling.lo, scaling.hi, scaling.mean, scaling.std)):
            raise ValueError(f"The scaling holds {scaling.lo.numel()} columns; an encoder of {n_numbers} numbers reads "
                             f"{columns}: its numbers, then "
                             + ("the offset and the log scale." if n_variables == 1 else
                                f"each of its {n_variables} variables' offset, then each one's log scale."))
        places = _flag_places(flags, n_numbers, presence)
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
        self.n_variables, self.variables = n_variables, variables
        self.learned, self.element_width, self.width = bool(learned), int(element_width), width
        self.length_box, self.frame_interval = (lo, hi), float(frame_interval)
        several = n_variables > 1
        # The parts of each variable's track, spectrum, offset and log scale (the module's account): their names and,
        # for the offset and the log scale, their columns.
        self._track_parts = tuple(f"response:{name}" for name in variables) if several else ("response",)
        self._spectrum_parts = tuple(f"spectrogram:{name}" for name in variables) if several else ("spectrogram",)
        self._offset_scale = (tuple((f"offset_scale@{name}", [n_numbers + v, n_numbers + n_variables + v])
                                    for v, name in enumerate(variables)) if several
                              else (("offset_scale", slice(n_numbers, n_numbers + 2)),))
        # Each variable's own part, everything of it in the order the module says.
        self._variable_parts = {} if not several else {
            f"variable:{name}": ((f"response:{name}", f"spectrogram:{name}") if learned else ())
            + tuple(part for (part, _first, _count), held in zip(parts, owners) if v in held)
            + (f"offset_scale@{name}",) for v, name in enumerate(variables)}
        for name in ("lo", "hi", "mean", "std"):
            self.register_buffer(name, getattr(scaling, name).detach().to(torch.float32).clone())
        # Each input's flag (the offset and the log scale of one variable have none): where it is read, whether the
        # input has one, and whether it is one.
        place, own = torch.tensor(places, dtype=torch.int64), torch.arange(columns)
        self.register_buffer("flag_index", torch.where(place >= 0, place, own), persistent=False)
        self.register_buffer("flagged", place >= 0, persistent=False)
        self.register_buffer("is_flag", place == own, persistent=False)
        if several:
            # Which inputs each variable holds, and the places of the presence flags (SEVERAL VARIABLES).
            self.register_buffer("owned", _owned(n_numbers, n_variables, parts, owners), persistent=False)
            self.register_buffer("presence_index", torch.tensor(presence, dtype=torch.int64), persistent=False)
        # The range the training read, empty until the trainer widens it (the module's account).
        self.register_buffer("seen_lo", torch.full((columns,), math.inf, dtype=torch.float32))
        self.register_buffer("seen_hi", torch.full((columns,), -math.inf, dtype=torch.float32))
        joined = columns + _TAG_WIDTH + 1
        if learned:
            self.trace_branch = convolutions(n_variables + self.n_entries, _TRACE_WIDTHS, _TRACE_KERNEL,
                                             _TRACE_STRIDE)
            self.register_buffer("window", torch.hann_window(_N_FFT), persistent=False)
            self.spectrogram_branch = convolutions(n_variables * (_N_FFT // 2 + 1), _SPECTROGRAM_WIDTHS,
                                                   _SPECTROGRAM_KERNEL, 1)
            _check_branch(self.trace_branch, "trace", keeps_length=False)
            _check_branch(self.spectrogram_branch, "spectrogram", keeps_length=True)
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

    @property
    def parts(self) -> dict[str, tuple[int, ...]]:
        """Each part the encoder reads, in the order an element joins them, and the shape of the value that replaces it
        (the module's account): the learned part's response, drive and spectrogram, with the learned part, a response
        and a spectrogram a variable for several; each named part of the numbers; the offset and the log scale, a pair a
        variable for several; the tag; the length; and, for several variables, each variable's whole."""
        shapes = {}
        if self.learned:
            shapes.update({part: () for part in self._track_parts})
            shapes["drive"] = (self.n_entries,)
            shapes.update({part: (_N_FFT // 2 + 1,) for part in self._spectrum_parts})
        shapes.update({part: (count,) for part, _first, count in self.sets})
        shapes.update({part: (2,) for part, _columns in self._offset_scale})
        shapes.update(tag=(_TAG_WIDTH,), log_length=())
        for part, own in self._variable_parts.items():
            shapes[part] = (sum(math.prod(shapes[one]) for one in own),)
        return shapes

    def _replacements(self, replaced: Mapping | None) -> dict | None:
        """``replaced`` checked against ``parts`` and each value on the encoder's device in float32, a variable's whole
        unfolded into its own parts, each its piece of the value; None when nothing is replaced. A ValueError naming a
        part the encoder does not read, a value of another shape than its part's, one that is not finite, and a
        variable's whole named beside one of its own parts or beside another variable's whole that shares one (a
        pair's numbers)."""
        if not replaced:
            return None
        shapes, given = self.parts, {}
        for name, value in replaced.items():
            if name not in shapes:
                raise ValueError(f"The encoder reads the parts {', '.join(shapes)}; {name!r} is none of them (a set's "
                                 f"numbers are a part of an encoder built with its numbers' parts).")
            value = torch.as_tensor(value).to(device=self.lo.device, dtype=torch.float32)
            if tuple(value.shape) != shapes[name]:
                raise ValueError(f"The part {name!r} is replaced by a value of shape {shapes[name]}; got "
                                 f"{tuple(value.shape)}.")
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"The part {name!r} is replaced by finite numbers; got a value holding "
                                 f"{int((~torch.isfinite(value)).sum())} that are not.")
            given[name] = value
        for name, own in self._variable_parts.items():
            if name not in given:
                continue
            twice = [part for part in own if part in given]
            if twice:
                raise ValueError(f"The part {name!r} replaces {', '.join(own)} at once; {', '.join(twice)} named "
                                 f"beside it would be replaced twice.")
            value = given.pop(name)
            for part, piece in zip(own, value.split([math.prod(shapes[part]) for part in own])):
                given[part] = piece.reshape(shapes[part])
        return given

    def _shown(self, group) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``group``'s inputs as the encoder reads them, on the group's device, and which are of a hidden variable
        (``_shown``, the module's): one variable's as they are, and None."""
        if self.n_variables == 1:
            return _inputs(group), None
        return _shown(group, self.owned, self.presence_index)

    def inputs_of(self, group) -> torch.Tensor:
        """``group``'s inputs as the encoder reads them, raw, before the scaling: each number, then each variable's
        offset, then each one's log scale, ``(n, numbers + 2 times the variables)`` float32 on the encoder's device; for
        several variables a hidden variable's 0 and each presence flag the variables kept (SEVERAL VARIABLES)."""
        return self._shown(group)[0].to(device=self.lo.device, dtype=torch.float32)

    # ── the range the training read ───────────────────────────────────────────────────────────────────────────────────
    def range_read(self, group) -> tuple[torch.Tensor, torch.Tensor]:
        """What the range the training read reads of ``group``'s recordings (the module's account): their inputs, each
        number, the offset and the log scale, raw, as the encoder reads them (``inputs_of``), ``(n, numbers + 2 times
        the variables)`` float32 on the encoder's device, and whether each is read, of the same shape, bool: an input
        of a finite recording, but for a number whose flag is 0 and every input of a variable the recording hides."""
        shown, hidden = self._shown(group)
        inputs = shown.to(device=self.lo.device, dtype=torch.float32)
        finite = group.finite.to(self.lo.device)
        unmeasured = self.flagged & ~self.is_flag & (inputs.index_select(1, self.flag_index) == 0)
        read = finite[:, None] & ~unmeasured
        return inputs, read if hidden is None else read & ~hidden.to(self.lo.device)

    @torch.no_grad()
    def widen(self, batch) -> None:
        """The range the training read, widened by ``batch``'s recordings (a ``SetBatch``): each input's least and
        largest over what ``range_read`` reads of them joined to what the range held. The trainer calls it with each
        training batch, and nothing else does."""
        groups = [group for group in batch.groups if int(group.finite.shape[0])]
        if not groups:
            return
        fields = ("statistics", "offset", "log_scale", "finite") + (("kept",) if self.n_variables > 1 else ())
        joined = SimpleNamespace(**{part: _joined([getattr(group, part) for group in groups]) for part in fields})
        inputs, read = self.range_read(joined)
        self.seen_lo.copy_(torch.minimum(self.seen_lo, torch.where(read, inputs, math.inf).amin(dim=0)))
        self.seen_hi.copy_(torch.maximum(self.seen_hi, torch.where(read, inputs, -math.inf).amax(dim=0)))

    def forward(self, batch, tags: torch.Tensor, *, replaced: Mapping[str, torch.Tensor] | None = None,
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """The representation of each row of ``batch`` (a ``SetBatch``), its tags ``tags`` (``tag_features``' of the
        batch's designs), and whether the row holds a finite recording: ``(rows, width)`` float32 and ``(rows,)`` bool,
        on the encoder's device. ``replaced`` names parts (``parts``) and the value each is replaced by where it is
        read (the module's account); None, or none named, reads as today, bit for bit.

        No two recordings of ``batch`` share a row and a slot, as the set simulation call lays a batch out, a recording
        at each present slot of its designs: each element is written at a place of its own, and the same batch's giving
        the same bits, on either device, and each row's reading its own recordings alone rest on it. Nothing here
        checks it, which would wait on the card at every call.

        A ValueError as ``elements`` gives one."""
        read = self._read(batch, tags, replaced)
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

    def elements(self, batch, tags: torch.Tensor, *, replaced: Mapping[str, torch.Tensor] | None = None,
                 ) -> list[torch.Tensor]:
        """Each group's element vectors, for ``batch`` (a ``SetBatch``) and its tags ``tags``, ``replaced`` as
        ``forward`` takes it: a ``(n, element width)`` float32 tensor for each of its groups, in its order, a recording
        a row, NaN throughout for a recording that is not finite. A ValueError for a batch without its designs (None in
        their place); for tags of another shape than the batch's designs and the encoder's tag give, (rows, slots,
        components, tag), or that are not a tensor; for a group whose numbers or drive are of another width than the
        encoder's, whose traces or drive are not as long as the group, or whose traces hold another count of variables
        than the encoder's, or, for several variables, whose offsets, log scales or kept variables are not one a
        variable; with the learned part, for a group of fewer than ``FEWEST_LEARNED_FRAMES``; and for a part replaced
        that the encoder does not read, or by a value of another shape than its own or that is not finite, or a
        variable's whole named beside one of its own parts."""
        return [element.masked_fill(~finite[:, None], math.nan)
                for _group, element, finite in self._read(batch, tags, replaced)]

    @torch.no_grad()
    def part_sums(self, batch, tags: torch.Tensor) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """For each part (``parts``, in its order), each recording's value as it enters an element, summed over the
        recordings of ``batch`` that read it, and their count, column by column (the module's account): a float64 and
        an int64 tensor of the part's shape, on the encoder's device. A track's value is its mean over the recording's
        own frames and the spectrogram's its log magnitudes' mean over its own windows, each over its finite recordings;
        a number's, the offset's and the log scale's their scaled value where the range the training read reads them
        (``range_read``); the coded tag's under a condition alone; the placed length's over the finite recordings; a
        variable's track and spectrum over the finite recordings that keep it; and a variable's whole, each of its own
        parts' sums and counts, flattened and joined in its order. A ValueError as ``elements`` gives one, the parts
        replaced aside."""
        tags = self._checked(batch, tags)
        device = self.lo.device
        shapes = self.parts
        sums = {name: (torch.zeros(shape, dtype=torch.float64, device=device),
                       torch.zeros(shape, dtype=torch.int64, device=device))
                for name, shape in shapes.items() if name not in self._variable_parts}

        def add(name: str, values: torch.Tensor, read: torch.Tensor) -> None:
            total, count = sums[name]
            total += torch.where(read, values, 0.0).double().sum(dim=0)
            count += read.sum(dim=0)

        for group in batch.groups:
            finite = group.finite.to(device)
            n = int(finite.shape[0])
            if self.learned:
                traces = self._traces_shown(group).to(device).masked_fill(~finite[:, None, None], 0.0)
                kept = finite[:, None] if self.n_variables == 1 else finite[:, None] & group.kept.to(device)
                drive = group.drive.to(device).masked_fill(~finite[:, None, None], 0.0).mean(dim=-1)
                add("drive", drive, finite[:, None].expand_as(drive))
                for v, (track, spectrum_part) in enumerate(zip(self._track_parts, self._spectrum_parts)):
                    add(track, traces[:, v].mean(dim=-1), kept[:, v])
                    spectrum = torch.stft(traces[:, v], _N_FFT, _HOP, window=self.window, return_complex=True)
                    heard = torch.log1p(spectrum.abs()).mean(dim=-1)
                    add(spectrum_part, heard, kept[:, v, None].expand_as(heard))
            inputs, read = self.range_read(group)
            scaled = self._scaled(inputs.masked_fill(~finite[:, None], 0.0))
            for part, first, count in self.sets:
                add(part, scaled[:, first:first + count], read[:, first:first + count])
            for part, columns in self._offset_scale:
                add(part, scaled[:, columns], read[:, columns])
            components = tags[group.row.to(device), group.slot.to(device)]
            present = (components != 0).any(dim=-1, keepdim=True)
            coded = _in_order(self.tag_network(components).masked_fill(~present, 0.0), dim=1)
            add("tag", coded, (present.any(dim=1) & finite[:, None]).expand_as(coded))
            add("log_length", torch.full((n,), self._log_length(group.frames), dtype=torch.float32, device=device),
                finite)
        for name, own in self._variable_parts.items():
            sums[name] = tuple(torch.cat([sums[part][at].reshape(-1) for part in own]) for at in (0, 1))
        return {name: sums[name] for name in shapes}

    # ── the elements ──────────────────────────────────────────────────────────────────────────────────────────────────
    def _read(self, batch, tags: torch.Tensor, replaced: Mapping | None = None) -> list[tuple]:
        """Each group of ``batch``, its recordings' elements, ``replaced`` replacing what it names, and whether each is
        finite, the refusals ``elements`` names made first."""
        tags = self._checked(batch, tags)
        given = self._replacements(replaced)
        groups = tuple(batch.groups)
        if not groups:
            return []
        counts = [int(group.finite.shape[0]) for group in groups]
        elements = self._elements_of(groups, counts, tags, given).split(counts)
        return [(group, element, group.finite) for group, element in zip(groups, elements)]

    def _checked(self, batch, tags: torch.Tensor) -> torch.Tensor:
        """``tags`` on the encoder's device in float32, the refusals ``elements`` names of ``batch`` and its tags made
        first."""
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
            count = self.n_variables
            if group.traces.dim() != 3 or group.traces.shape[1] != count:
                said = "one variable" if count == 1 else f"{count} variables"
                raise ValueError(f"The encoder reads recordings of {said}, each trace ({count}, frames); a group holds "
                                 f"traces of {tuple(group.traces.shape)}.")
            if count > 1:
                n = int(group.finite.shape[0])
                for name in ("offset", "log_scale", "kept"):
                    if tuple(getattr(group, name).shape) != (n, count):
                        raise ValueError(f"The encoder reads recordings of {count} variables, each recording's "
                                         f"{name.replace('_', ' ')} one a variable, ({n}, {count}) for a group of "
                                         f"{n}; a group holds {tuple(getattr(group, name).shape)}.")
            if self.learned and group.frames < FEWEST_LEARNED_FRAMES:
                raise ValueError(f"The learned part reads recordings of {FEWEST_LEARNED_FRAMES} frames or more (its "
                                 f"spectrogram's windows of {_N_FFT:,} frames are padded at each end by half a window "
                                 f"reflected from the recording); a group of {group.frames:,} frames was handed in.")
        return tags.to(device=self.lo.device, dtype=torch.float32)

    def _scaled(self, inputs: torch.Tensor) -> torch.Tensor:
        """``inputs`` (``_inputs``', a recording that is not finite read as 0) as they enter an element: each clipped
        and standardised by the scaling, a flag as it is, and a number whose flag is down 0."""
        scaled = (torch.minimum(torch.maximum(inputs, self.lo), self.hi) - self.mean) / self.std
        scaled = torch.where(self.is_flag, inputs, scaled)
        return scaled.masked_fill(self.flagged & (inputs.index_select(1, self.flag_index) == 0), 0.0)

    def _numbers_replaced(self, numbers: torch.Tensor, inputs: torch.Tensor, finite: torch.Tensor,
                          given: dict, hidden: torch.Tensor | None = None) -> torch.Tensor:
        """``numbers`` (``_scaled``'s) with each set's numbers and the offset and the log scale that ``given`` names
        replaced where the range the training read reads them (``range_read``): a finite recording's, a number whose
        flag is down left as it is, 0, and, for several variables, an input of a variable the recording hides
        (``hidden``) left 0."""
        value = torch.zeros_like(self.lo)
        which = torch.zeros(value.shape, dtype=torch.bool, device=value.device)
        for part, first, count in self.sets:
            if part in given:
                value[first:first + count] = given[part]
                which[first:first + count] = True
        for part, columns in self._offset_scale:
            if part in given:
                value[columns] = given[part]
                which[columns] = True
        if not bool(which.any()):
            return numbers
        unmeasured = self.flagged & ~self.is_flag & (inputs.index_select(1, self.flag_index) == 0)
        read = finite[:, None] & ~unmeasured & which
        return torch.where(read if hidden is None else read & ~hidden, value, numbers)

    def _traces_shown(self, group) -> torch.Tensor:
        """``group``'s traces as the encoder reads them: one variable's as they are; for several a hidden variable's 0,
        a select, whatever the recording holds of it."""
        if self.n_variables == 1:
            return group.traces
        return torch.where(group.kept[:, :, None].to(group.traces.device), group.traces, 0.0)

    def _channels_shown(self, group) -> torch.Tensor | None:
        """Which of the trace branch's channels each of ``group``'s recordings reads, ``(n, variables + entry
        points)`` bool, each variable's where the recording keeps it and the drive's always; None for one variable."""
        if self.n_variables == 1:
            return None
        kept = group.kept.to(group.traces.device)
        return torch.cat([kept, kept.new_ones((kept.shape[0], self.n_entries))], dim=1)

    def _each_variable(self, tracks: torch.Tensor) -> torch.Tensor:
        """The traces among ``tracks`` (recordings, variables + entry points, frames), one a row: (recordings, frames)
        for one variable, and (recordings times variables, frames), each recording's variables in their order, for
        several."""
        if self.n_variables == 1:
            return tracks[:, 0]
        return tracks[:, :self.n_variables].reshape(-1, tracks.shape[-1])

    def _stacked(self, spectra: torch.Tensor, n: int) -> torch.Tensor:
        """Spectra of ``_each_variable``'s rows, (rows, bins, windows), as the spectrogram branch reads them: each
        recording's variables' bins stacked, a variable's after another's, (n, variables times bins, windows)."""
        if self.n_variables == 1:
            return spectra
        return spectra.reshape(n, self.n_variables * spectra.shape[1], spectra.shape[2])

    def _spectra_replaced(self, magnitudes: torch.Tensor, at: torch.Tensor, given: dict | None,
                          kept: torch.Tensor | None = None) -> torch.Tensor:
        """``magnitudes`` (recordings, variables times bins, windows), each spectrogram ``given`` names replaced at the
        positions ``at`` holds (each finite recording's own windows), a variable's where the recording keeps it
        (``kept``, (recordings, variables), None for one variable)."""
        if not given or not any(part in given for part in self._spectrum_parts):
            return magnitudes
        if self.n_variables == 1:
            return torch.where(at, given["spectrogram"][None, :, None], magnitudes)
        bins = _N_FFT // 2 + 1
        value = torch.zeros(self.n_variables * bins, dtype=torch.float32, device=magnitudes.device)
        which = torch.zeros(value.shape, dtype=torch.bool, device=magnitudes.device)
        for v, part in enumerate(self._spectrum_parts):
            if part in given:
                value[v * bins:(v + 1) * bins], which[v * bins:(v + 1) * bins] = given[part], True
        read = at & which[None, :, None] & kept.repeat_interleave(bins, dim=1)[:, :, None]
        return torch.where(read, value[None, :, None], magnitudes)

    def _tracks_replaced(self, tracks: torch.Tensor, kept: torch.Tensor, given: dict | None,
                         shown: torch.Tensor | None = None) -> torch.Tensor:
        """``tracks`` (recordings, variables + entry points, frames), the responses and the drive ``given`` names
        replaced at the positions ``kept`` (recordings, 1, frames) holds: each finite recording's own frames; a
        variable's where the recording keeps it (``shown``, ``_channels_shown``'s, None for one variable)."""
        if not given or not any(part in given for part in self._track_parts + ("drive",)):
            return tracks
        count = self.n_variables
        value = torch.zeros(count + self.n_entries, dtype=torch.float32, device=tracks.device)
        which = torch.zeros(value.shape, dtype=torch.bool, device=tracks.device)
        for v, part in enumerate(self._track_parts):
            if part in given:
                value[v], which[v] = given[part], True
        if "drive" in given:
            value[count:], which[count:] = given["drive"], True
        at = kept & which[None, :, None]
        return torch.where(at if shown is None else at & shown[:, :, None], value[None, :, None], tracks)

    def _elements_of(self, groups, counts: list[int], tags: torch.Tensor, given: dict | None = None) -> torch.Tensor:
        """The elements of ``groups``' recordings, ``counts`` of them a group, in their order, (recordings, element
        width): each part read off a recording that is not finite as 0, so that what it holds reaches no other
        recording's element, nor any gradient; a variable a recording hides read as 0 (SEVERAL VARIABLES); the learned
        part a run of lengths a launch (the module's account), the rest every group at once; each part ``given`` names
        replaced where it is read."""
        out = ~_joined([group.finite for group in groups])
        parts = [self._codes_of(groups, counts, given)] if self.learned else []
        shown = [self._shown(group) for group in groups]
        inputs = _joined([inputs for inputs, _hidden in shown]).masked_fill_(out[:, None], 0.0)
        numbers = self._scaled(inputs)
        if given:
            hidden = None if self.n_variables == 1 else _joined([hidden for _inputs, hidden in shown])
            numbers = self._numbers_replaced(numbers, inputs, ~out, given, hidden)
        parts.append(numbers)
        components = tags[_joined([group.row for group in groups]), _joined([group.slot for group in groups])]
        present = (components != 0).any(dim=-1, keepdim=True)
        coded_tags = _in_order(self.tag_network(components).masked_fill(~present, 0.0), dim=1)
        if given and "tag" in given:
            coded_tags = torch.where(present.any(dim=1) & ~out[:, None], given["tag"], coded_tags)
        parts.append(coded_tags)
        log_lengths = torch.tensor([self._log_length(group.frames) for group in groups], dtype=torch.float32)
        log_lengths = log_lengths.repeat_interleave(torch.tensor(counts)).to(out.device)[:, None]
        if given and "log_length" in given:
            log_lengths = torch.where(~out[:, None], given["log_length"], log_lengths)
        parts.append(log_lengths)
        return self.element_network(torch.cat(parts, dim=1))

    def _codes_of(self, groups, counts: list[int], given: dict | None = None) -> torch.Tensor:
        """The learned part's codes of ``groups``' recordings, ``counts`` of them a group, in their order: each one's
        trace branch and spectrogram branch pooled by their mean and their maximum over time, each run of the groups'
        lengths (``read_buckets``) read at once, a run of one group as that group alone; each part ``given`` names
        replaced where it is read."""
        codes = [None] * len(groups)
        for run in read_buckets([group.frames for group in groups]):
            members = [at for at, group in enumerate(groups) if group.frames in run]
            read = (self._codes_alone(groups[members[0]], given) if len(members) == 1
                    else self._codes_padded([groups[at] for at in members], [counts[at] for at in members], given))
            for at, part in zip(members, read.split([counts[at] for at in members])):
                codes[at] = part
        return _joined(codes)

    def _codes_alone(self, group, given: dict | None = None) -> torch.Tensor:
        """The learned part's codes of one group's recordings, read at the group's own length; the response, the drive
        and the spectrogram ``given`` names replaced over each finite recording's frames and windows, the spectrogram
        read off the recording's own trace."""
        out = ~group.finite
        # Filled in place, the join being a tensor of its own (its backward keeps nothing of it): one copy of the
        # group's frames, not two. The traces are its variables', on their variables axis, a hidden one's 0.
        tracks = torch.cat([self._traces_shown(group), group.drive], dim=1).masked_fill_(out[:, None, None], 0.0)
        coded = self.trace_branch(self._tracks_replaced(tracks, group.finite[:, None, None], given,
                                                        self._channels_shown(group)))
        spectrum = torch.stft(self._each_variable(tracks), _N_FFT, _HOP, window=self.window, return_complex=True)
        magnitudes = self._stacked(torch.log1p(spectrum.abs()), int(out.shape[0]))
        magnitudes = self._spectra_replaced(magnitudes, group.finite[:, None, None], given,
                                            None if self.n_variables == 1 else group.kept)
        heard = self.spectrogram_branch(magnitudes)
        return torch.cat([coded.mean(dim=-1), coded.amax(dim=-1), heard.mean(dim=-1), heard.amax(dim=-1)], dim=1)

    def _codes_padded(self, groups, counts: list[int], given: dict | None = None) -> torch.Tensor:
        """The learned part's codes of several groups' recordings, ``counts`` of them a group, in their order, read in
        one launch of each layer over the recordings padded with zeros to the longest group: each layer's positions
        past a recording's own output length set to 0 before the next layer, the time pools over its own positions
        alone, and its spectrogram's ends reflected at its own length, so that each recording reads as it does alone.
        The response, the drive and the spectrogram ``given`` names are replaced over each finite recording's own
        frames and windows alone, the padding past them 0, the spectrogram read off the recording's own trace."""
        device = self.window.device
        longest = max(group.frames for group in groups)
        count_of = self.n_variables
        # Each recording's frames, its length after each layer of the trace branch, and its spectrogram's windows.
        own = torch.tensor([self._lengths_of(group.frames) for group in groups], dtype=torch.int64)
        own = own.repeat_interleave(torch.tensor(counts), dim=0).to(device)
        tracks = torch.zeros((sum(counts), count_of + self.n_entries, longest), dtype=torch.float32, device=device)
        first = 0
        for group, count in zip(groups, counts):
            tracks[first:first + count, :count_of, :group.frames] = self._traces_shown(group)
            tracks[first:first + count, count_of:, :group.frames] = group.drive
            first += count
        finite = torch.cat([group.finite for group in groups])
        tracks.masked_fill_(~finite[:, None, None], 0.0)
        variables_kept = None if count_of == 1 else torch.cat([group.kept for group in groups]).to(device)
        shown = None if count_of == 1 else torch.cat([self._channels_shown(group) for group in groups]).to(device)
        positions = torch.arange(max(longest, _N_FFT), device=device)
        layers = list(self.trace_branch)
        coded = self._tracks_replaced(tracks, (finite[:, None] & (positions[:longest] < own[:, :1]))[:, None, :],
                                      given, shown) if given else tracks
        for layer, (convolution, gelu) in enumerate(zip(layers[0::2], layers[1::2]), start=1):
            coded = gelu(convolution(coded))
            kept = positions[:coded.shape[-1]] < own[:, layer, None]
            coded = torch.where(kept[:, None, :], coded, 0.0)
        # Each end padded by half a window reflected from the recording itself, the right one at its own length, the
        # windows then taken as they lie.
        half = _N_FFT // 2
        # Each variable's trace a row, at its recording's own length.
        trace = self._each_variable(tracks)
        ends = own[:, :1] if count_of == 1 else own[:, :1].repeat_interleave(count_of, dim=0)
        padded = torch.cat([trace[:, 1:half + 1].flip(-1), trace, trace.new_zeros((trace.shape[0], half))], dim=1)
        padded = padded.scatter(1, ends + positions[half:_N_FFT], trace.gather(1, ends - positions[2:half + 2]))
        spectrum = torch.stft(padded, _N_FFT, _HOP, window=self.window, center=False, return_complex=True)
        heard_kept = (positions[:spectrum.shape[-1]] < own[:, -1:])[:, None, :]
        heard = torch.where(heard_kept, self._stacked(torch.log1p(spectrum.abs()), int(finite.shape[0])), 0.0)
        if given:
            heard = self._spectra_replaced(heard, heard_kept & finite[:, None, None], given, variables_kept)
        layers = list(self.spectrogram_branch)
        for convolution, gelu in zip(layers[0::2], layers[1::2]):
            heard = torch.where(heard_kept, gelu(convolution(heard)), 0.0)
        counted = own[:, -2:].to(torch.float32)
        return torch.cat([coded.sum(dim=-1) / counted[:, :1],
                          torch.where(kept[:, None, :], coded, -math.inf).amax(dim=-1),
                          heard.sum(dim=-1) / counted[:, 1:],
                          torch.where(heard_kept, heard, -math.inf).amax(dim=-1)], dim=1)

    def _lengths_of(self, frames: int) -> list[int]:
        """A recording of ``frames`` frames: its frames, its length after each convolution of the trace branch, read
        from the convolution's own kernel, stride, padding and dilation, and its spectrogram's windows."""
        lengths = [int(frames)]
        for convolution in list(self.trace_branch)[0::2]:
            (kernel,), (stride,), (padding,), (dilation,) = (convolution.kernel_size, convolution.stride,
                                                             convolution.padding, convolution.dilation)
            lengths.append((lengths[-1] + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1)
        return lengths + [1 + int(frames) // _HOP]

    def _log_length(self, frames: int) -> float:
        """The log of a recording's length placed in the box of lengths: -0.5 at its shortest, 0.5 at its longest, and
        0 for a box of one length."""
        lo, hi = self.length_box
        if hi == lo:
            return 0.0
        return (math.log(frames * self.frame_interval) - math.log(lo)) / (math.log(hi) - math.log(lo)) - 0.5
