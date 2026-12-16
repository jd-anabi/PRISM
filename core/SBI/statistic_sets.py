"""Statistic sets: named, versioned blocks of numbers that a posterior can read off a batch of one variable's recordings,
or of a pair of variables' recordings, and how they are laid out for recordings of several variables.

WHAT A SET IS. A name; a version, raised by hand when what the set computes changes (as the fused simulator's version
is); the names of its numbers, in order, its validity flags among them; which numbers each flag marks; groups, each a
shortcut for several of its names; whether it is a set of pairs; and a function of a batch's ``SetInput`` to ``(rows,
len(names))`` float32 on the recordings' device, or for a set of pairs of two ``SetInput``s, the pair's first variable's
and its second's. It computes in the recordings' own precision and leaves them as they were. A recording with a
frame that is not finite gives a row of NaN, which the trainer drops and counts, and its neighbours the numbers they
would have without it. A choice (``choose``) is a set whole, or a subset of its numbers named one by one or by group, a
flag coming with the numbers it marks; ``compute`` computes the sets of a choice and joins their numbers in the order
chosen, a set of pairs refused there (it is read on a pair of variables, ``compute_columns``). Nothing here writes a
file. Both front ends reach this module: the command line's ``sets`` family
(core/tool/sets.py), and the window, whose first step lists its sets and whose Training, Checks, Inference and
Narrowing round steps compute them through the set modules.

WHAT A SET IS GIVEN (``SetInput``), checked when it is made: the recordings' raw response, ``(rows, frames)`` in the
channel's units, float32 or float64; the frame interval, in the cell's time unit; for driven recordings, the drive at
each entry point, ``(rows, entry points, frames)`` in the entry points' units, float32 or float64; and each recording's
tones, ``(rows, 2, 2)`` float64, each a frequency, in cycles per unit of the frame interval's time, and the index of the
entry point it drives, NaN where there is none (a drive's component of another kind is no tone). Tones need a drive; a
drive without tones holds no tone. Spontaneous recordings have neither.

THE GENERIC SET ("generic", version 3): core/SBI/generic_set.py, which gives its account; 73 numbers, version 2's 47 off
the response alone, then 26 read at the tones of a driven recording's drive (group "driven").

THE HAND-MADE FEATURES ("features", version ``statistics.FEATURE_SET_VERSION``): groups A to F of the hand-made
summary statistics, 30 numbers, then their 8 validity flags, computed by their own code (``summaries.gen_stats`` on the
spontaneous recordings, as the earlier design's training computed them). Each flag marks the features its comment in
core/SBI/statistics.py names; groups "A" to "F" are shortcuts for their letters' features. That code is not held to what
the generic set guarantees: it computes in sub-batches of 256 rows, so a row's features depend on the rows reduced
beside it, and in their ill-conditioned numbers can move far past their last bits when those change.

THE BETWEEN SET ("between", version 1): core/SBI/between_set.py, which gives its account and registers it here; a set
of pairs, 19 numbers read off a pair of a recording's variables, how the two move together: the coherence in 9 bands
(group "coherence"), the cross-correlation at 9 lags (group "cross_correlation"), and the flag both_kept, which marks
every one of them.

THE FLAGS (``flags_of``): each chosen number's flag, by its place among the chosen numbers: the place of the flag that
marks it, from its set's account; a flag's own place for a flag; and -1 for a number no flag chosen beside it marks. A
number reads one flag: a number two of its set's flags mark is refused.

SEVERAL VARIABLES (``Columns``, ``columns_of``, ``compute_columns``). A recording of several variables (an experiment's
channels, in their order) has the chosen sets read on each variable's recording alone, the variables in their order,
then the chosen sets of pairs read on each pair of variables, the pairs in the experiment's order ((x, p), (x, q), (p,
q) for x, p and q), each pair's first variable the earlier, then one presence flag a variable: 1 where the recording
keeps the variable, 0 where its design hides it. A hidden variable's numbers are 0, its flags among them, so that it
reads as a variable nothing was measured of, and so are the numbers of every pair it is in, their flags among them. A
number keeps the flag its set gives it, and a number no flag of its set marks is marked by its variable's presence
flag; a pair's every number is marked by a flag of its own set, since no presence flag says whether both of a pair's
variables were kept. A variable's names are prefixed ``<variable>:``, a pair's ``<first>-<second>:`` (a channel's name
holds no hyphen). For one variable the columns are the chosen sets' own, bit for bit, with no presence flag, and a set
of pairs is refused: one variable holds no pair.
"""
from __future__ import annotations

import difflib
import functools
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from core.SBI import generic_set, statistics


@dataclass(frozen=True, eq=False)
class SetInput:
    """What a set is given of a batch of one channel's recordings (the module's account, above): ``traces`` (rows,
    frames), the raw response; ``frame_interval``, in the cell's time unit; ``drive`` (rows, entry points, frames) and
    ``tones`` (rows, 2, 2) float64, each tone's frequency and entry point, for driven recordings, else None. Checked
    when made, a ValueError for what does not fit; the traces and the drive are held detached and contiguous, the frame
    interval as a float."""
    traces: torch.Tensor
    frame_interval: float
    drive: torch.Tensor | None = None
    tones: torch.Tensor | None = None

    def __post_init__(self):
        traces, interval = generic_set.checked(self.traces, self.frame_interval)
        rows, frames = traces.shape
        drive, tones = self.drive, self.tones
        if drive is not None:
            if (not isinstance(drive, torch.Tensor) or drive.dim() != 3 or drive.shape[0] != rows
                    or drive.shape[2] != frames or drive.shape[1] < 1):
                shape = tuple(drive.shape) if isinstance(drive, torch.Tensor) else type(drive).__name__
                raise ValueError(f"the drive must be one tensor of (rows, entry points, frames) for recordings of "
                                 f"{(rows, frames)}; got {shape}")
            if drive.dtype not in (torch.float32, torch.float64) or drive.device != traces.device:
                raise ValueError(f"the drive must be float32 or float64 on the recordings' device ({traces.device}); "
                                 f"got {drive.dtype} on {drive.device}")
            drive = drive.detach().contiguous()
        if tones is not None:
            if drive is None:
                raise ValueError("tones need the drive they are components of; got tones without a drive")
            if not isinstance(tones, torch.Tensor) or tuple(tones.shape) != (rows, 2, 2):
                shape = tuple(tones.shape) if isinstance(tones, torch.Tensor) else type(tones).__name__
                raise ValueError(f"the tones must be one tensor of (rows, 2, 2) for {rows} recordings; got {shape}")
            if tones.dtype != torch.float64 or tones.device != traces.device:
                raise ValueError(f"the tones must be float64 on the recordings' device ({traces.device}); got "
                                 f"{tones.dtype} on {tones.device}")
            tones = tones.detach().contiguous()
        object.__setattr__(self, "traces", traces)
        object.__setattr__(self, "frame_interval", interval)
        object.__setattr__(self, "drive", drive)
        object.__setattr__(self, "tones", tones)


@dataclass(frozen=True, eq=False)
class StatisticSet:
    """A named, versioned set of numbers read off a batch of recordings (the module's account, above). ``compute`` maps
    a batch's ``SetInput`` to ``(rows, len(names))`` float32 on the recordings' device; for a set of ``pairs``, two
    ``SetInput``s, a pair's first variable's recordings and its second's."""
    name: str
    version: int
    names: tuple[str, ...]
    flags: dict[str, tuple[str, ...]]
    groups: dict[str, tuple[str, ...]]
    compute: Callable[..., torch.Tensor]
    pairs: bool = False


@dataclass(frozen=True)
class Chosen:
    """A set, whole or in part: ``columns`` are places in ``set.names``, in the set's order, each flag of a chosen
    number among them."""
    set: StatisticSet
    columns: tuple[int, ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.set.names[i] for i in self.columns)


# ── the hand-made features ──────────────────────────────────────────────────────────────────────────────────────────
_FEATURE_LABELS = tuple(statistics.FEATURE_LABELS)
if not all(label[0] in "ABCDEF" for label in _FEATURE_LABELS):
    raise ImportError("the hand-made features are no longer groups A to F alone")
# Each flag and the features its comment in core/SBI/statistics.py names: the pair of secondary-peak features shares one.
_FEATURE_FLAGS = {
    "V_B1_Q": ("B1_log_Q",),
    "V_B7_secondary": ("B7_log_sec_freq_ratio", "B7_sec_height_ratio"),
    "V_C6_slowenv_tau": ("C6_log_slowenv_corrtime",),
    "V_C7_slowenv": ("C7_log_slowenv_relvar",),
    "V_E1_tau_fast": ("E1_log_tau_fast",),
    "V_E1_tau_slow": ("E1_log_tau_slow",),
    "V_E2_h2": ("E2_log_h2",),
    "V_E2_h3": ("E2_log_h3",),
}
if tuple(_FEATURE_FLAGS) != tuple(statistics.VALID_FLAG_LABELS) or not all(
        label in _FEATURE_LABELS for marked in _FEATURE_FLAGS.values() for label in marked):
    raise ImportError("the hand-made features' validity flags are not those the features set names")


@torch.no_grad()
def _features(inputs: SetInput) -> torch.Tensor:
    """The hand-made groups A to F and their flags, by their own code on the recordings' device, off the response alone;
    a recording that is not finite is handed over as zeros, and its row is then NaN."""
    from core.SBI import summaries      # here, not at the top: the features are read only when this set is chosen
    x, interval = inputs.traces, inputs.frame_interval
    width = len(_FEATURE_LABELS) + len(statistics.VALID_FLAG_LABELS)
    if x.shape[0] == 0:
        return torch.empty((0, width), dtype=torch.float32, device=x.device)
    lo, hi = torch.aminmax(x, dim=-1)
    finite = torch.isfinite(lo) & torch.isfinite(hi)
    if not bool(finite.all()):
        x = torch.where(finite[:, None], x, torch.zeros_like(x))
    numbers = summaries.gen_stats(x, interval, device=x.device).to(device=x.device, dtype=torch.float32)
    return torch.where(finite[:, None], numbers, torch.full_like(numbers, math.nan))


# ── the sets, and choosing ──────────────────────────────────────────────────────────────────────────────────────────
GENERIC = StatisticSet(name="generic", version=3, names=generic_set.GENERIC_V3_NAMES,
                       flags=generic_set.GENERIC_V3_FLAGS, groups=generic_set.GENERIC_V3_GROUPS,
                       compute=generic_set.version_3)
FEATURES = StatisticSet(
    name="features", version=statistics.FEATURE_SET_VERSION,
    names=_FEATURE_LABELS + tuple(statistics.VALID_FLAG_LABELS), flags=_FEATURE_FLAGS,
    groups={letter: tuple(label for label in _FEATURE_LABELS if label[0] == letter) for letter in "ABCDEF"},
    compute=_features)
SETS: dict[str, StatisticSet] = {"generic": GENERIC, "features": FEATURES}


def _nearest_first(name: str, known: Sequence[str]) -> str:
    return ", ".join(difflib.get_close_matches(name, list(known), n=len(known), cutoff=0.0))


def choose(name: str, only: Sequence[str] | None = None) -> Chosen:
    """The set ``name``, whole, or the numbers ``only`` names: each a number's name or a group's, a flag coming with
    the numbers it marks, the columns in the set's order. A ValueError, naming the known names with the nearest first,
    for an unknown set or name; a ValueError for an empty choice."""
    if name not in SETS:
        raise ValueError(f"there is no statistic set {name!r}; the sets, the nearest first: "
                         f"{_nearest_first(name, tuple(SETS))}")
    chosen_set = SETS[name]
    if only is None:
        return Chosen(chosen_set, tuple(range(len(chosen_set.names))))
    if isinstance(only, str):
        only = (only,)
    wanted: set[str] = set()
    for item in only:
        if item in chosen_set.groups:
            wanted.update(chosen_set.groups[item])
        elif item in chosen_set.names:
            wanted.add(item)
        else:
            known = tuple(dict.fromkeys((*chosen_set.names, *chosen_set.groups)))
            raise ValueError(f"the {name} set has no number or group {item!r}; its names, the nearest first: "
                             f"{_nearest_first(item, known)}")
    if not wanted:
        raise ValueError(f"an empty choice of the {name} set: name at least one of its numbers or groups")
    for flag, marked in chosen_set.flags.items():
        if wanted.intersection(marked):
            wanted.add(flag)
    return Chosen(chosen_set, tuple(i for i, number in enumerate(chosen_set.names) if number in wanted))


@functools.cache
def places(columns: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """A choice's ``columns`` as an index on ``device``, (len(columns),) int64: copied to the device once a process for
    each choice and kept for its life, so that no batch copies them again (a copy to the card waits on it, and a
    captured graph replays what it read)."""
    return torch.tensor(columns, dtype=torch.long, device=device)


def compute(chosen: Sequence[Chosen] | Chosen, inputs: SetInput) -> torch.Tensor:
    """The chosen sets' numbers for a batch's ``SetInput``: ``(rows, sum of the chosen widths)`` float32 on the
    recordings' device, the sets in the order chosen, each set computed once however often it is chosen. A row whose
    recording has a frame that is not finite is NaN. A ValueError for a set of pairs, which reads two variables'
    recordings, not one's (``compute_columns``)."""
    if isinstance(chosen, Chosen):
        chosen = (chosen,)
    if not isinstance(inputs, SetInput):
        raise TypeError(f"the sets are computed from a SetInput; got {type(inputs).__name__}")
    paired = [part.set.name for part in chosen if part.set.pairs]
    if paired:
        raise ValueError(f"The {paired[0]} set reads a pair of variables' recordings, not one variable's: it is read "
                         f"on each pair of a recording of several variables.")
    x = inputs.traces
    if not chosen:
        return torch.empty((x.shape[0], 0), dtype=torch.float32, device=x.device)
    computed: dict[int, torch.Tensor] = {}
    parts = []
    for part in chosen:
        if id(part.set) not in computed:
            computed[id(part.set)] = part.set.compute(inputs)
        parts.append(computed[id(part.set)].index_select(1, places(part.columns, x.device)))
    return torch.cat(parts, dim=1)


# ── the flags, and the columns of several variables ───────────────────────────────────────────────────────────────
def _as_chosen(chosen) -> tuple[Chosen, ...]:
    """``chosen``, a ``Chosen`` or several, as a tuple; a TypeError for anything else."""
    held = (chosen,) if isinstance(chosen, Chosen) else tuple(chosen)
    for one in held:
        if not isinstance(one, Chosen):
            raise TypeError(f"the chosen sets are each a Chosen; got {type(one).__name__}")
    return held


def flags_of(chosen) -> tuple[int, ...]:
    """Each chosen number's flag for ``chosen``, a ``Chosen`` or several, their numbers joined in the order chosen
    (``compute``): the place among them of the flag that marks the number, from its set's account; a flag's own place
    for a flag; and -1 for a number that no flag chosen beside it marks. A ValueError for a chosen number two of its
    set's flags mark: a number reads one flag."""
    flags, first = [], 0
    for part in _as_chosen(chosen):
        names = part.names
        own = {name: first + i for i, name in enumerate(names)}
        marked_by = {}
        for flag, marked in part.set.flags.items():
            for name in marked:
                if name in own and marked_by.setdefault(name, flag) != flag:
                    raise ValueError(f"Number {name!r} of the set {part.set.name!r} is marked by two flags, "
                                     f"{marked_by[name]!r} and {flag!r}: the encoder reads one flag a number.")
        flags += [own[name] if name in part.set.flags else own.get(marked_by.get(name), -1) for name in names]
        first += len(names)
    return tuple(flags)


def _part_names(chosen: tuple[Chosen, ...]) -> tuple[str, ...]:
    """Each choice's part name, ``numbers:<set>``, a set chosen again named by its turn (``numbers:generic#2``)."""
    named, turns = [], {}
    for part in chosen:
        turns[part.set.name] = turns.get(part.set.name, 0) + 1
        turn = turns[part.set.name]
        named.append(f"numbers:{part.set.name}" if turn == 1 else f"numbers:{part.set.name}#{turn}")
    return tuple(named)


@dataclass(frozen=True)
class Columns:
    """How the numbers of a recording of several variables are laid out (``columns_of``): ``variables``, in their
    order; ``chosen``, the sets read on each of them; ``pairs``, the sets of pairs read on each pair of them, none for
    one variable; ``names``, each column's name, a variable's own prefixed ``<variable>:`` and a pair's
    ``<first>-<second>:`` when there are several; ``flags``, each column's flag, as ``flags_of`` gives them; ``parts``,
    the encoder's parts of the numbers, each a name and its count of columns, in order; and ``width``, the count of
    columns."""
    variables: tuple[str, ...]
    chosen: tuple[Chosen, ...]
    pairs: tuple
    names: tuple[str, ...]
    flags: tuple[int, ...]
    parts: tuple[tuple[str, int], ...]
    width: int


def pairs_of(variables: Sequence[str]) -> tuple[tuple[int, int], ...]:
    """The pairs of ``variables``, each the places of its first and its second, in the experiment's order: (0, 1),
    (0, 2), (1, 2) for three."""
    return tuple(itertools.combinations(range(len(variables)), 2))


def columns_of(chosen, variables: Sequence[str]) -> Columns:
    """The columns of ``chosen`` (a ``Chosen`` or several) read on each of ``variables``: each variable's chosen
    numbers, the variables in their order, then, for several variables, the chosen sets of pairs' numbers on each pair
    of them (``pairs_of``), then one presence flag a variable, 1 where the recording keeps it and 0 where it hides it.
    The sets read on each variable are the chosen sets that are not of pairs, in the order chosen (``Columns.chosen``),
    and the sets of pairs the others, in the order chosen (``Columns.pairs``). For one variable they are what the chosen
    sets give it (``compute``), their names, their flags (``flags_of``) and one part a choice, named ``numbers:<set>``,
    a set chosen again by its turn (``numbers:generic#2``). For several, a variable's names are prefixed
    ``<variable>:``, a pair's ``<first>-<second>:``, a variable's presence flag named ``<variable>:presence``; each
    number keeps the flag its set gives it, and a number of a variable that no flag of its set marks is marked by its
    variable's presence flag, so that every number of a hidden variable reads a flag of 0; the parts are each choice on
    each variable, ``numbers:<set>@<variable>`` (``numbers:generic#2@x``), then each choice of pairs on each pair,
    ``numbers:<set>@<first>-<second>`` (``numbers:between@x-p``), then ``presence``, the variables' presence flags. A
    ValueError for no variable, a variable named twice, a set of pairs chosen for one variable, and a set of pairs'
    number no flag of its own chosen beside it marks."""
    chosen = _as_chosen(chosen)
    variables = tuple(str(name) for name in variables)
    if not variables:
        raise ValueError("The columns are read on one variable at least; got none.")
    if len(set(variables)) != len(variables):
        twice = sorted({name for name in variables if variables.count(name) > 1})
        raise ValueError(f"The variables {list(variables)} hold {twice} named twice: each variable is read once.")
    paired = tuple(part for part in chosen if part.set.pairs)
    chosen = tuple(part for part in chosen if not part.set.pairs)
    own_names = tuple(name for part in chosen for name in part.names)
    own_flags = flags_of(chosen)
    counts = tuple(len(part.columns) for part in chosen)
    if len(variables) == 1:
        if paired:
            raise ValueError(f"The {paired[0].set.name} set reads a pair of variables; the recordings hold one, "
                             f"{variables[0]!r}, and so no pair.")
        parts = tuple(zip(_part_names(chosen), counts))
        return Columns(variables=variables, chosen=chosen, pairs=(), names=own_names, flags=own_flags, parts=parts,
                       width=len(own_names))
    pair_names = tuple(name for part in paired for name in part.names)
    pair_flags = flags_of(paired)
    first = 0
    for part in paired:
        unmarked = [name for name, flag in zip(part.names, pair_flags[first:]) if flag < 0]
        first += len(part.columns)
        if unmarked:
            raise ValueError(f"Number {unmarked[0]!r} of the set of pairs {part.set.name!r} is marked by no flag of "
                             f"its set chosen beside it: a pair's numbers are 0 where either of its variables is "
                             f"hidden, which only a flag of the pair says.")
    pair_counts = tuple(len(part.columns) for part in paired)
    width, pairs_width, pairs = len(own_names), len(pair_names), pairs_of(variables)
    presence = len(variables) * width + len(pairs) * pairs_width
    names, flags, parts = [], [], []
    for v, variable in enumerate(variables):
        start = v * width
        names += [f"{variable}:{name}" for name in own_names]
        flags += [start + flag if flag >= 0 else presence + v for flag in own_flags]
        parts += [(f"{name}@{variable}", count) for name, count in zip(_part_names(chosen), counts)]
    for j, (first, second) in enumerate(pairs):
        start, pair = len(variables) * width + j * pairs_width, f"{variables[first]}-{variables[second]}"
        names += [f"{pair}:{name}" for name in pair_names]
        flags += [start + flag for flag in pair_flags]
        parts += [(f"{name}@{pair}", count) for name, count in zip(_part_names(paired), pair_counts)]
    names += [f"{variable}:presence" for variable in variables]
    flags += [presence + v for v in range(len(variables))]
    parts.append(("presence", len(variables)))
    return Columns(variables=variables, chosen=chosen, pairs=paired, names=tuple(names), flags=tuple(flags),
                   parts=tuple(parts), width=len(names))


def compute_columns(columns: Columns, inputs: Sequence[SetInput], kept: torch.Tensor, *,
                    statistics: Callable[[SetInput], torch.Tensor] | None = None) -> torch.Tensor:
    """The numbers of a batch of recordings of ``columns``' variables, laid out in its columns (``columns_of``),
    ``(rows, columns.width)`` float32 on the recordings' device: ``inputs``, one ``SetInput`` a variable, in
    ``columns.variables``' order, each variable's recordings, the same rows on one device; ``kept`` (rows, variables)
    bool on that device, the variables each recording keeps. Each variable's numbers are the chosen sets computed on its
    own recordings alone, by ``statistics`` when given (a ``GraphedStatistics`` of ``columns.chosen``, called once a
    variable, so that variables of one length replay one shape's graphs) and else by ``compute``; a variable a recording
    hides has numbers of 0 there, its flags among them, whatever its recordings hold. Each pair's numbers are the sets
    of pairs (``columns.pairs``) computed on its two variables' recordings, each set once a pair, and are 0, their flags
    among them, where the recording hides either variable. For one variable kept in every recording they are the sets'
    own, bit for bit. A ValueError for inputs that are not one a variable of the same rows on one device, and for kept
    variables that are not one a variable for every row in bool on that device."""
    if not isinstance(columns, Columns):
        raise TypeError(f"the columns are a Columns (columns_of); got {type(columns).__name__}")
    inputs = tuple(inputs)
    count = len(columns.variables)
    if len(inputs) != count or not all(isinstance(one, SetInput) for one in inputs):
        raise ValueError(f"The recordings are one SetInput for each of the {count} variables "
                         f"{list(columns.variables)}, in that order; got {len(inputs)}.")
    rows, device = int(inputs[0].traces.shape[0]), inputs[0].traces.device
    if any(int(one.traces.shape[0]) != rows or one.traces.device != device for one in inputs):
        raise ValueError(f"Each variable's recordings are the same {rows} rows on one device; got "
                         f"{[(int(one.traces.shape[0]), str(one.traces.device)) for one in inputs]}.")
    if (not isinstance(kept, torch.Tensor) or tuple(kept.shape) != (rows, count) or kept.dtype != torch.bool
            or kept.device != device):
        given = (f"{tuple(kept.shape)} {kept.dtype} on {kept.device}" if isinstance(kept, torch.Tensor)
                 else type(kept).__name__)
        raise ValueError(f"The kept variables are one tensor of (rows, variables) bool on the recordings' device, for "
                         f"{rows} recordings of {count} variables on {device}; got {given}.")
    numbers = functools.partial(compute, columns.chosen) if statistics is None else statistics
    # Each variable's numbers as soon as they are computed, hidden ones put to 0: a select, so that a kept variable's
    # numbers are their own bits, a NaN among them.
    blocks = [torch.where(kept[:, v, None], numbers(one), 0.0) for v, one in enumerate(inputs)]
    if count > 1 and columns.pairs:
        for first, second in pairs_of(columns.variables):
            both = kept[:, first] & kept[:, second]
            blocks.append(torch.where(both[:, None], _pair_numbers(columns.pairs, inputs[first], inputs[second]), 0.0))
    if count > 1:
        blocks.append(kept.to(torch.float32))
    return blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=1)


def _pair_numbers(paired: tuple[Chosen, ...], first: SetInput, second: SetInput) -> torch.Tensor:
    """The sets of pairs ``paired`` computed on a pair's ``first`` and ``second`` variables' recordings, each set once,
    their chosen numbers joined in the order chosen."""
    computed: dict[int, torch.Tensor] = {}
    parts = []
    for part in paired:
        if id(part.set) not in computed:
            computed[id(part.set)] = part.set.compute(first, second)
        parts.append(computed[id(part.set)].index_select(1, places(part.columns, first.traces.device)))
    return torch.cat(parts, dim=1)


# The between set, a set of pairs: its module registers it in SETS, whichever of the two is imported first.
from core.SBI import between_set  # noqa: E402,F401
