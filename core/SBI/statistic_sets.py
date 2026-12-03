"""Statistic sets: named, versioned blocks of numbers that a posterior can read off a batch of one channel's recordings.

WHAT A SET IS. A name; a version, raised by hand when what the set computes changes (as the fused simulator's version
is); the names of its numbers, in order, its validity flags among them; which numbers each flag marks; groups, each a
shortcut for several of its names; and a function of a batch's ``SetInput`` to ``(rows, len(names))`` float32 on the
recordings' device. It computes in the recordings' own precision and leaves them as they were. A recording with a
frame that is not finite gives a row of NaN, which the trainer drops and counts, and its neighbours the numbers they
would have without it. A choice (``choose``) is a set whole, or a subset of its numbers named one by one or by group, a
flag coming with the numbers it marks; ``compute`` computes the sets of a choice and joins their numbers in the order
chosen. Nothing here writes a file; of the front ends, only the command line's ``sets`` family (core/tool/sets.py)
reaches this module, and the window does not yet.

WHAT A SET IS GIVEN (``SetInput``), checked when it is made: the recordings' raw response, ``(rows, frames)`` in the
channel's units, float32 or float64; the frame interval, in the cell's time unit; for driven recordings, the drive at
each entry point, ``(rows, entry points, frames)`` in the entry points' units, float32 or float64; and each recording's
tones, ``(rows, 2, 2)`` float64, each a frequency, in cycles per unit of the frame interval's time, and the index of the
entry point it drives, NaN where there is none (a drive's component of another kind is no tone). Tones need a drive; a
drive without tones holds no tone. Spontaneous recordings have neither.

THE GENERIC SET ("generic", version 3): core/SBI/generic_set.py, which gives its account; 73 numbers, version 2's 47 off
the response alone, then 26 read at the tones of a driven recording's drive (group "driven").

TODAY'S FEATURES ("features", version ``statistics.FEATURE_SET_VERSION``): groups A to F of today's hand-made summary
statistics, 30 numbers, then their 8 validity flags, computed by calling today's code unchanged
(``summaries.gen_stats`` on the spontaneous recordings, as today's training computes them), group G's 11 columns, the
response to a tone, left out. Each flag marks the features its comment in core/SBI/statistics.py names; groups "A" to
"F" are shortcuts for their letters' features. Today's code is not held to what the generic set guarantees: it computes
in sub-batches of 256 rows, so a row's features depend on the rows reduced beside it, and in their ill-conditioned
numbers can move far past their last bits when those change.
"""
from __future__ import annotations

import difflib
import functools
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
    a batch's ``SetInput`` to ``(rows, len(names))`` float32 on the recordings' device."""
    name: str
    version: int
    names: tuple[str, ...]
    flags: dict[str, tuple[str, ...]]
    groups: dict[str, tuple[str, ...]]
    compute: Callable[[SetInput], torch.Tensor]


@dataclass(frozen=True)
class Chosen:
    """A set, whole or in part: ``columns`` are places in ``set.names``, in the set's order, each flag of a chosen
    number among them."""
    set: StatisticSet
    columns: tuple[int, ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.set.names[i] for i in self.columns)


# ── today's features ────────────────────────────────────────────────────────────────────────────────────────────────
_FEATURE_LABELS = tuple(label for label in statistics.FEATURE_LABELS if label[0] in "ABCDEF")
if tuple(statistics.FEATURE_LABELS[:len(_FEATURE_LABELS)]) != _FEATURE_LABELS:
    raise ImportError("today's features no longer list groups A to F first, before group G")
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
    raise ImportError("today's validity flags are not those the features set names")


@torch.no_grad()
def _features(inputs: SetInput) -> torch.Tensor:
    """Today's groups A to F and their flags, by today's code on the recordings' device, off the response alone; a
    recording that is not finite is handed over as zeros, and its row is then NaN."""
    # here, not at the top: the pipeline brings the training stack with it, and it must be imported before summaries,
    # which it imports at its foot (summaries imported first would meet it half-built)
    from core.SBI import pipeline  # noqa: F401
    from core.SBI import summaries
    x, interval = inputs.traces, inputs.frame_interval
    width = len(_FEATURE_LABELS) + len(statistics.VALID_FLAG_LABELS)
    if x.shape[0] == 0:
        return torch.empty((0, width), dtype=torch.float32, device=x.device)
    lo, hi = torch.aminmax(x, dim=-1)
    finite = torch.isfinite(lo) & torch.isfinite(hi)
    if not bool(finite.all()):
        x = torch.where(finite[:, None], x, torch.zeros_like(x))
    today = summaries.gen_stats(x, None, interval, None, None, None, device=x.device, spontaneous_only=True)
    every = len(statistics.FEATURE_LABELS)
    numbers = torch.cat([today[:, :len(_FEATURE_LABELS)], today[:, every:]], dim=1)
    numbers = numbers.to(device=x.device, dtype=torch.float32)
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
    recording has a frame that is not finite is NaN."""
    if isinstance(chosen, Chosen):
        chosen = (chosen,)
    if not isinstance(inputs, SetInput):
        raise TypeError(f"the sets are computed from a SetInput; got {type(inputs).__name__}")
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
