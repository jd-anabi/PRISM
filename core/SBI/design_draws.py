"""The designs a training draws: each row's experiment design drawn from an experiment's family (``draw_designs``), the
design of an experiment's own recordings (``designs_of``), a design's tones and its tags (``tag_features``), and the
grid of lengths a drawn recording takes (``length_grid``).

A DESIGN is one row of recordings: how many are spontaneous; which conditions the others are made under, and how many
times each is recorded; each condition's components, each a carrier of a kind of ``experiments.SETTINGS`` on an entry
point, with its settings; each recording's length, in frames; and which of the experiment's variables its observation
records, the same for each of its recordings. ``Designs`` holds a batch of them, a row a design and a slot a recording,
each tensor on the processor. A drawn row's slots are filled from its first: its spontaneous recordings, then each
condition's recordings together, the conditions in their order; its other slots are absent. An experiment's own design
(``designs_of``) holds its recordings in the order they are given, a slot each, whatever their conditions. A slot's
condition is its condition's place among its row's (-1 for a spontaneous recording and an absent slot), and its
components are its condition's, in their order: each its kind's place in ``KINDS``, its entry point's place among the
family's (``Designs.entry_points`` names them), its settings in its kind's order in ``SETTINGS``, in physical units as
an experiment gives them, NaN past its kind's, and its sign, an exponential's, 1 for every other kind. An absent
component's kind and entry point are -1, and its settings and its sign NaN. A row's kept variables are a mask over the
experiment's channels, in their order (``Designs.variables`` names them): an experiment's own design keeps every one,
or the subset named (``experiments.subset_of``).

THE DRAW (``draw_designs``) reads the generator it is given and no other, in a fixed order, so that the same generator in
the same state gives the same designs, bit for bit, and torch's own generators are left as they were. Each count is
drawn uniformly over its range in the family -- the spontaneous recordings, the conditions, and each condition's
recordings and components -- and every count of a design is drawn again, all of them together, until its recordings in
all lie within the family's range and number at least one. Each component's kind is drawn by the family's weights, its
entry point uniformly among the family's, and each of its settings from its box: uniformly on a linear box,
log-uniformly on a log box, the value of a fixed one, and an exponential's sign uniformly among a choice's. Each
recording's length is drawn uniformly from the grid of lengths, each recording its own. Last, each variable is kept
with its chance in the family's ``keep``, independently, a design at a time: a variable kept at 1 always is, and reads
nothing of the generator, so that a family whose every variable is kept at 1 reads it no further than the lengths and
draws the designs a family of one variable draws; each variable kept below 1 is kept where a uniform number drawn for
it is under its chance.

THE GRID OF LENGTHS (``length_grid``). The statistics are computed in batches of one length, so a drawn recording takes
one of ``LENGTH_GRID_SIZE`` lengths spread over the family's box of lengths, log-spaced on a log box and evenly on a
linear one, each a whole number of frames inside the box. An observation's recording is read at its own length,
wherever it lies in the box.

THE TONES (``Designs.tones``) are what the generic set's driven numbers read of a recording's drive: its ``sin``
components, the two lowest in frequency. THE TAGS (``tag_features``) are what the network reads of a recording's
condition: a tag a component, its kind, its entry point, its settings placed in their boxes and its sign, each the
component's own whatever its place among its condition's, so that a sum over a condition's components does not depend
on their order.

Nothing here writes a file or touches the card. Both front ends reach this module through the set trainer and the
checks and the inference that draw as it draws: the command line's ``sets`` family (core/tool/sets.py), and the
window's Training, Checks, Inference and Narrowing round steps.
"""
from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from core import drives, experiments
from core.experiments import Box, Experiment, Family, Fixed

#: The lengths a grid spreads over a box of lengths.
LENGTH_GRID_SIZE = 16
#: The kinds of component, in the order of ``experiments.SETTINGS``: a component's kind is its place here.
KINDS: tuple[str, ...] = tuple(experiments.SETTINGS)
# A component's settings are as many as the most a kind has, NaN past its own kind's.
_WIDTH = max(len(names) for names in experiments.SETTINGS.values())
_SINE = KINDS.index("sin")
_FREQUENCY = experiments.SETTINGS["sin"].index("freq")
_EXPONENTIAL = KINDS.index("exponential")
#: The tensor fields of ``Designs``, in their order: what a cut of its rows, a join of several and a design repeated
#: for every row carry.
DESIGN_FIELDS: tuple[str, ...] = ("present", "frames", "condition", "kind", "entry", "settings", "sign", "kept")


@dataclass(frozen=True, eq=False)
class Designs:
    """A batch of designs (the module's account), each tensor on the processor, a row a design and a slot a recording:
    ``present`` (rows, slots) bool; ``frames`` (rows, slots) int64, each recording's length in frames, 0 for an absent
    slot; ``condition`` (rows, slots) int64, the place of its condition among its row's, -1 for a spontaneous recording
    and an absent slot; and its condition's components, in their order: ``kind`` (rows, slots, components) int64, a
    place in ``KINDS``; ``entry`` (rows, slots, components) int64, a place in ``entry_points``; ``settings`` (rows,
    slots, components, 4) float64, in their kind's order in ``experiments.SETTINGS``, in physical units, NaN past their
    kind's; and ``sign`` (rows, slots, components) float64, an exponential's sign, 1 for every other kind. An absent
    component's kind and entry point are -1, and its settings and its sign NaN. ``kept`` (rows, variables) bool, whether
    each row's observation records each of ``variables``. ``entry_points`` names the entry points, the family's, in its
    order; ``variables`` names the variables, the experiment's channels, in their order."""
    present: torch.Tensor
    frames: torch.Tensor
    condition: torch.Tensor
    kind: torch.Tensor
    entry: torch.Tensor
    settings: torch.Tensor
    sign: torch.Tensor
    kept: torch.Tensor
    entry_points: tuple[str, ...]
    variables: tuple[str, ...]

    def components(self, row: int, slot: int) -> list[drives.Component]:
        """The components of the recording at ``row`` and ``slot``, as ``drives.condition_components`` gives a
        condition's: each on its entry point, of its kind, with its kind's settings as floats in physical units and its
        sign as a float, in their condition's order; none for a spontaneous recording. A ValueError for a slot that holds
        no recording."""
        if not bool(self.present[row, slot]):
            raise ValueError(f"Row {row}, slot {slot} of the designs holds no recording, so it has no components.")
        made = []
        for kind, entry, settings, sign in zip(self.kind[row, slot].tolist(), self.entry[row, slot].tolist(),
                                               self.settings[row, slot].tolist(), self.sign[row, slot].tolist()):
            if kind >= 0:
                names = experiments.SETTINGS[KINDS[kind]]
                made.append(drives.Component(self.entry_points[entry], KINDS[kind], dict(zip(names, settings)), sign))
        return made

    def tones(self) -> torch.Tensor:
        """Each recording's tones, (rows, slots, 2, 2) float64, as ``statistic_sets.SetInput`` holds a recording's:
        each a frequency and the place of the entry point it drives, NaN where there is none. A recording's tones are
        its ``sin`` components, the two lowest in frequency, two at one frequency in order of entry point, the lower
        first, as the generic set reads them; a component of another kind is no tone, and a sine past the two lowest is
        told by its tag alone. The frequencies are in hertz, as the experiment gives them: whoever builds a ``SetInput``
        converts them to its tones' unit, cycles per unit of the frame interval's time, the cell's time unit (31.64 Hz
        is 0.03164 a millisecond)."""
        sine = self.kind == _SINE
        frequency = torch.where(sine, self.settings[..., _FREQUENCY], math.inf)
        entry = torch.where(sine, self.entry.to(torch.float64), math.inf)
        # sorted by entry point, and then, stably, by frequency: in order of frequency, two at one by entry point
        order = torch.sort(entry, dim=-1, stable=True).indices
        frequency, entry = frequency.gather(-1, order), entry.gather(-1, order)
        order = torch.sort(frequency, dim=-1, stable=True).indices
        frequency, entry = frequency.gather(-1, order), entry.gather(-1, order)
        held = min(2, frequency.shape[-1])
        lowest = torch.stack([frequency[..., :held], entry[..., :held]], dim=-1)
        tones = torch.full(tuple(self.kind.shape[:2]) + (2, 2), math.nan, dtype=torch.float64)
        tones[..., :held, :] = torch.where(torch.isinf(lowest[..., :1]), math.nan, lowest)
        return tones


def length_grid(length: Box | Fixed, frame_interval: float, size: int = LENGTH_GRID_SIZE) -> tuple[int, ...]:
    """The lengths a drawn recording takes, in frames of ``frame_interval`` seconds, ascending, each once: ``size``
    lengths spread over the box of lengths ``length``, in seconds, its two ends among them, log-spaced on a log box and
    evenly on a linear one, each rounded to the nearest whole number of frames that lies inside the box (an end within
    ``experiments.FRAME_TOLERANCE`` of a whole number of frames counted as that number, as a recording's length is) and
    is at least ``experiments.FEWEST_FRAMES``, the duplicates rounding makes taken out; a fixed length is a grid of
    one. The development family's box, 1 to 10 s on a log scale at frames of 1 ms, gives 1,000 frames times 10 to the
    i/15, i from 0 to 15.

    A ValueError for a frame interval that is not a finite number above 0, a size that is not a whole number from 2, a
    fixed length that is not a whole number of frames, at least two, and a box that holds no such length."""
    if (isinstance(frame_interval, bool) or not isinstance(frame_interval, numbers.Real)
            or not (math.isfinite(frame_interval) and frame_interval > 0)):
        raise ValueError(f"The frame interval is a finite number of seconds above 0; got {frame_interval!r}.")
    fewest, tolerance = experiments.FEWEST_FRAMES, experiments.FRAME_TOLERANCE
    if isinstance(length, Fixed):
        frames = length.value / frame_interval
        if not (math.isfinite(frames) and abs(frames - round(frames)) <= tolerance * frames and round(frames) >= fewest):
            raise ValueError(f"A fixed length of {length.value!r} s is {frames:.12g} frames of {frame_interval!r} s, not "
                             f"a whole number of frames, at least {fewest}.")
        return (round(frames),)
    if not isinstance(length, Box):
        raise ValueError(f"A box of lengths is a Box or a Fixed length; got {length!r}.")
    if isinstance(size, bool) or not isinstance(size, numbers.Integral) or size < 2:
        raise ValueError(f"A grid of lengths over a box has a size, a whole number from 2; got {size!r}.")
    lo, hi = length.lo / frame_interval, length.hi / frame_interval
    first, last = max(math.ceil(lo * (1 - tolerance)), fewest), math.floor(hi * (1 + tolerance))
    if first > last:
        raise ValueError(f"The box of lengths, {length.lo!r} to {length.hi!r} s, holds no whole number of frames of "
                         f"{frame_interval!r} s, at least {fewest}.")
    steps = [i / (size - 1) for i in range(size)]
    if length.scale == "log":
        points = [lo * (hi / lo) ** step for step in steps]
    else:
        points = [lo + (hi - lo) * step for step in steps]
    return tuple(sorted({min(max(round(point), first), last) for point in points}))


def draw_designs(family: Family, rows: int, generator: torch.Generator, grid: tuple[int, ...]) -> Designs:
    """``rows`` designs drawn from ``family`` (the module's account) by ``generator`` alone, a processor generator, each
    recording's length one of ``grid``'s, in frames (``length_grid``): a row has a slot for each of the family's most
    recordings in all, and a slot a place for each of its most components a condition; its variables are the family's
    (``tuple(family.keep)``, the experiment's channels in order). The generator is read in this order: the counts, every
    row still to draw at each round; then each condition's components, their kinds, their entry points, their settings
    and their signs, at every place whether it is kept or not; then the lengths, at every slot; then, for the variables
    kept below 1 alone, in their order, a uniform number a row each, the variable kept where it is under its chance; a
    variable kept at 1 is kept in every row and reads nothing.

    A ValueError for rows that are not a whole number from 1; a generator that is not a processor's torch generator
    (with none, torch would read its own, and the same generator would no longer give the same designs); a grid that
    is not whole numbers of frames, at least two, ascending, each once; and a family that draws a condition with no
    kind or no entry point to draw its components from, or none of whose designs holds a number of recordings within
    its range of recordings in all and at least one, which would be drawn again for ever."""
    if isinstance(rows, bool) or not isinstance(rows, numbers.Integral) or rows < 1:
        raise ValueError(f"The rows drawn are a whole number from 1; got {rows!r}.")
    if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise ValueError(f"The designs are drawn by the generator given, a processor's torch generator, and by no "
                         f"other; got {generator!r}.")
    grid = tuple(grid)
    fewest = experiments.FEWEST_FRAMES
    if (not grid or any(isinstance(frames, bool) or not isinstance(frames, numbers.Integral) or frames < fewest
                        for frames in grid) or any(one >= other for one, other in zip(grid, grid[1:]))):
        raise ValueError(f"The grid of lengths is whole numbers of frames, at least {fewest}, ascending, each once; "
                         f"got {grid!r}.")
    _refuse_a_family_with_no_design(family)
    rows = int(rows)
    spontaneous, repeats, components = _drawn_counts(family, rows, generator)
    kind, entry, settings, sign = _drawn_components(family, components, generator)
    picked = torch.randint(0, len(grid), (rows, family.recordings[1]), generator=generator)
    frames = torch.tensor([int(length) for length in grid], dtype=torch.int64)[picked]
    kept = _drawn_kept(family, rows, generator)
    return _in_slots(family, spontaneous, repeats, (kind, entry, settings, sign), frames, kept)


def designs_of(experiment: Experiment, slots: Sequence[tuple[str | None, int]] | None = None, *,
               variables: Sequence[str] | None = None) -> Designs:
    """The design of one row of ``experiment``'s recordings: a slot for each of ``slots``, in their order, each the name
    of its condition (None for a spontaneous recording) and its length in frames of the experiment's frame interval; by
    default the experiment's own recordings at their own lengths. A slot's condition is its condition's place among the
    experiment's, and its components are the condition's, their entry points placed among its family's; a slot has a
    place for each of its family's most components a condition, or for the most a condition named holds, if more. Its
    variables are the experiment's channels, in their order, and it keeps the subset ``variables`` names
    (``experiments.subset_of``), every one when None, whatever its family's chances.

    A ValueError for a subset that names no variable of the experiment, one twice or none, no slot, a condition the
    experiment does not hold, a length that is not a whole number of frames, at least two, and a component on an entry
    point its family does not name."""
    chosen = experiments.subset_of(experiment, variables)
    names = tuple(channel.name for channel in experiment.channels)
    if slots is None:
        slots = [(recording.condition, round(recording.length / experiment.frame_interval))
                 for recording in experiment.recordings]
    slots = list(slots)
    if not slots:
        raise ValueError("A design holds at least one recording; no recording was given.")
    places = {condition.name: place for place, condition in enumerate(experiment.conditions)}
    fewest = experiments.FEWEST_FRAMES
    for name, frames in slots:
        if name is not None and name not in places:
            raise ValueError(f"The experiment '{experiment.name}' holds no condition {name!r}; its conditions are "
                             f"{list(places)}.")
        if isinstance(frames, bool) or not isinstance(frames, numbers.Integral) or frames < fewest:
            raise ValueError(f"A recording's length is a whole number of frames, at least {fewest}; got {frames!r}.")
    entry_points = tuple(experiment.family.entry_points)
    named = [experiment.conditions[places[name]] for name, _ in slots if name is not None]
    width = max([experiment.family.components[1]] + [len(condition.components) for condition in named])
    count = len(slots)
    kind = torch.full((1, count, width), -1, dtype=torch.int64)
    entry = torch.full((1, count, width), -1, dtype=torch.int64)
    settings = torch.full((1, count, width, _WIDTH), math.nan, dtype=torch.float64)
    sign = torch.full((1, count, width), math.nan, dtype=torch.float64)
    for slot, (name, _) in enumerate(slots):
        for place, component in enumerate(() if name is None else experiment.conditions[places[name]].components):
            if component.entry_point not in entry_points:
                raise ValueError(f"The condition {name!r} drives the entry point {component.entry_point!r}, which the "
                                 f"experiment's family does not name; its entry points are {list(entry_points)}.")
            kind[0, slot, place] = KINDS.index(component.kind)
            entry[0, slot, place] = entry_points.index(component.entry_point)
            for i, setting in enumerate(experiments.SETTINGS[component.kind]):
                settings[0, slot, place, i] = float(component.settings[setting])
            sign[0, slot, place] = float(component.sign)
    return Designs(present=torch.ones((1, count), dtype=torch.bool),
                   frames=torch.tensor([[int(frames) for _, frames in slots]], dtype=torch.int64),
                   condition=torch.tensor([[-1 if name is None else places[name] for name, _ in slots]],
                                          dtype=torch.int64),
                   kind=kind, entry=entry, settings=settings, sign=sign,
                   kept=torch.tensor([name in chosen for name in names], dtype=torch.bool).reshape(1, len(names)),
                   entry_points=entry_points, variables=names)


def tag_features(designs: Designs, family: Family) -> torch.Tensor:
    """Each component's tag, (rows, slots, components, n_tag) float32 on the processor, n_tag the family's kinds, then
    its entry points, then 4 and 1: the component's kind one-hot over the family's kinds, its entry point one-hot over
    the family's, each of its settings placed in [0, 1] by its box in the family (where it lies from the box's low end,
    0, to its high one, 1, in the log on a log box; 0.5 for a fixed setting; 0 past its kind's settings), and its sign;
    an absent component's tag is all 0. A component's tag is its own, whatever its place among its condition's, so that
    a sum over a condition's components does not depend on their order.

    A ValueError for a component its family could not draw: of a kind it does not draw, on an entry point it does not
    name, or with a setting, an exponential's sign among them, outside its box."""
    there = designs.kind >= 0
    drawn = list(family.kinds)
    # each kind's and each entry point's place in the family, -1 for one it does not hold; the last place, an absent
    # component's
    kind_places = torch.full((len(KINDS) + 1,), -1, dtype=torch.int64)
    for place, name in enumerate(drawn):
        kind_places[KINDS.index(name)] = place
    kind = kind_places[torch.where(there, designs.kind, len(KINDS))]
    entry_places = torch.tensor([family.entry_points.index(name) if name in family.entry_points else -1
                                 for name in designs.entry_points] + [-1], dtype=torch.int64)
    entry = entry_places[torch.where(there, designs.entry, len(designs.entry_points))]
    if bool((there & (kind < 0)).any()):
        name = KINDS[int(designs.kind[there & (kind < 0)][0])]
        raise ValueError(f"A component of the kind {name!r} is not among the kinds the family draws, {drawn}: the family "
                         f"could not draw it.")
    if bool((there & (entry < 0)).any()):
        name = designs.entry_points[int(designs.entry[there & (entry < 0)][0])]
        raise ValueError(f"A component drives the entry point {name!r}, which the family does not name; its entry "
                         f"points are {list(family.entry_points)}: the family could not draw it.")
    placed = torch.zeros(designs.settings.shape, dtype=torch.float64)
    for name in drawn:
        mine = designs.kind == KINDS.index(name)
        if not bool(mine.any()):
            continue
        for i, setting in enumerate(experiments.SETTINGS[name]):
            box, values = family.boxes[name][setting], designs.settings[..., i]
            _refuse_outside(box, values[mine], name, setting)
            placed[..., i] = torch.where(mine, _placed(box, values), placed[..., i])
        if name == "exponential":
            _refuse_outside(family.boxes[name]["sign"], designs.sign[mine], name, "sign")
    one_hot_kind = kind[..., None] == torch.arange(len(drawn))
    one_hot_entry = entry[..., None] == torch.arange(len(family.entry_points))
    sign = torch.where(there, designs.sign, 0.0)
    return torch.cat([one_hot_kind.to(torch.float64), one_hot_entry.to(torch.float64), placed, sign[..., None]],
                     dim=-1).to(torch.float32)


# ── the draw's parts ─────────────────────────────────────────────────────────────────────────────────────────────────

def _refuse_a_family_with_no_design(family: Family) -> None:
    """A ValueError for a family the draw cannot draw from: one that draws a condition with no kind or no entry point
    to draw its components from; and one none of whose designs holds a number of recordings within its range of
    recordings in all and at least one. With a count of conditions, the recordings in all run over every whole number
    from the fewest spontaneous and fewest recordings a condition to the most of each."""
    if family.conditions[1] > 0 and not (family.kinds and family.entry_points):
        raise ValueError(f"The family draws up to {family.conditions[1]} conditions and no kind or no entry point to "
                         f"draw their components from.")
    least, most = max(family.recordings[0], 1), family.recordings[1]
    (spontaneous_lo, spontaneous_hi), (repeats_lo, repeats_hi) = family.spontaneous, family.repeats
    if not any(spontaneous_lo + count * repeats_lo <= most and spontaneous_hi + count * repeats_hi >= least
               for count in range(family.conditions[0], family.conditions[1] + 1)):
        raise ValueError(f"The family draws no design of {least} to {most} recordings in all, its range of recordings "
                         f"in all, from its ranges of spontaneous recordings, conditions and recordings a condition.")


def _uniform(span: tuple[int, int], shape: tuple[int, ...], generator: torch.Generator) -> torch.Tensor:
    """Whole numbers drawn uniformly from ``span``'s low end to its high one, both included."""
    return torch.randint(span[0], span[1] + 1, shape, generator=generator, dtype=torch.int64)


def _drawn_counts(family: Family, rows: int, generator: torch.Generator):
    """Each row's spontaneous recordings, (rows,), and each of its conditions' recordings and components, (rows, the
    family's most conditions), 0 past its conditions: every count drawn uniformly over its range, and all of a row's
    drawn again together, the rows still to draw in their order, until its recordings in all lie within the family's
    range and number at least one."""
    most = family.conditions[1]
    least, at_most = max(family.recordings[0], 1), family.recordings[1]
    spontaneous = torch.zeros(rows, dtype=torch.int64)
    repeats = torch.zeros((rows, most), dtype=torch.int64)
    components = torch.zeros((rows, most), dtype=torch.int64)
    waiting = torch.arange(rows)
    while waiting.numel():
        count = waiting.numel()
        drawn = _uniform(family.spontaneous, (count,), generator)
        held = torch.arange(most) < _uniform(family.conditions, (count, 1), generator)
        drawn_repeats = _uniform(family.repeats, (count, most), generator) * held
        drawn_components = _uniform(family.components, (count, most), generator) * held
        total = drawn + drawn_repeats.sum(1)
        kept = (total >= least) & (total <= at_most)
        spontaneous[waiting[kept]] = drawn[kept]
        repeats[waiting[kept]] = drawn_repeats[kept]
        components[waiting[kept]] = drawn_components[kept]
        waiting = waiting[~kept]
    return spontaneous, repeats, components


def _drawn_components(family: Family, components: torch.Tensor, generator: torch.Generator):
    """Each condition's components, (rows, most conditions, most components) each and their settings (..., 4): a kind
    by the family's weights, an entry point uniformly among the family's, each setting from its box and an
    exponential's sign from its own, drawn at every place and kept at the first ``components`` (rows, most conditions)
    of each condition, the rest absent."""
    rows, most = components.shape
    shape = (rows, most, family.components[1])
    kind = torch.full(shape, -1, dtype=torch.int64)
    entry = torch.full(shape, -1, dtype=torch.int64)
    settings = torch.full(shape + (_WIDTH,), math.nan, dtype=torch.float64)
    sign = torch.full(shape, math.nan, dtype=torch.float64)
    if not most:
        return kind, entry, settings, sign
    there = torch.arange(shape[2]) < components[..., None]
    drawn = list(family.kinds)
    weights = torch.tensor([family.kinds[name] for name in drawn], dtype=torch.float64)
    cumulative = torch.cumsum(weights / weights.sum(), 0)
    chosen = torch.searchsorted(cumulative, torch.rand(shape, generator=generator, dtype=torch.float64), right=True)
    places = torch.tensor([KINDS.index(name) for name in drawn], dtype=torch.int64)
    kind = torch.where(there, places[chosen.clamp(max=len(drawn) - 1)], -1)
    entry = torch.where(there, torch.randint(0, len(family.entry_points), shape, generator=generator), -1)
    where = torch.rand(shape + (_WIDTH,), generator=generator, dtype=torch.float64)
    for name in drawn:
        mine = kind == KINDS.index(name)
        for i, setting in enumerate(experiments.SETTINGS[name]):
            settings[..., i] = torch.where(mine, _from_box(family.boxes[name][setting], where[..., i]), settings[..., i])
    picked = torch.rand(shape, generator=generator, dtype=torch.float64)
    sign = torch.ones(shape, dtype=torch.float64).masked_fill_(~there, math.nan)
    if "exponential" in family.kinds:
        sign = torch.where(kind == _EXPONENTIAL, _sign_from_box(family.boxes["exponential"]["sign"], picked), sign)
    return kind, entry, settings, sign


def _drawn_kept(family: Family, rows: int, generator: torch.Generator) -> torch.Tensor:
    """Each row's kept variables, (rows, the family's variables) bool, in the order of ``family.keep``: a variable kept
    at 1 in every row, reading nothing; the variables kept below 1 drawn together, a uniform number a row each, in
    their order, each kept where its number is under its chance."""
    chances = list(family.keep.values())
    kept = torch.ones((rows, len(chances)), dtype=torch.bool)
    below = [place for place, chance in enumerate(chances) if chance < 1.0]
    if below:
        drawn = torch.rand((rows, len(below)), generator=generator, dtype=torch.float64)
        # indexed by the list ``below``: the j-th column drawn is the place below[j]'s, in the list's order
        kept[:, below] = drawn < torch.tensor([chances[place] for place in below], dtype=torch.float64)
    return kept


def _from_box(box, where: torch.Tensor) -> torch.Tensor:
    """A setting drawn from its box at ``where``, uniform numbers from 0 to below 1: uniformly on a linear box and
    log-uniformly on a log box, each kept inside its box against rounding, and a fixed setting at its value."""
    if isinstance(box, Fixed):
        return torch.full_like(where, float(box.value))
    if box.scale == "log":
        lo, hi = math.log(box.lo), math.log(box.hi)
        return torch.exp(lo + (hi - lo) * where).clamp(box.lo, box.hi)
    return (box.lo + (box.hi - box.lo) * where).clamp(box.lo, box.hi)


def _sign_from_box(box, where: torch.Tensor) -> torch.Tensor:
    """An exponential's sign drawn at ``where``, uniform numbers from 0 to below 1: a fixed sign, or one of a choice's,
    uniformly."""
    if isinstance(box, Fixed):
        return torch.full_like(where, float(box.value))
    signs = torch.tensor([float(sign) for sign in box.values], dtype=torch.float64)
    return signs[(where * len(signs)).long().clamp(max=len(signs) - 1)]


def _in_slots(family: Family, spontaneous: torch.Tensor, repeats: torch.Tensor, drawn: tuple,
              frames: torch.Tensor, kept: torch.Tensor) -> Designs:
    """The drawn designs in their slots: a row's spontaneous recordings first, then each condition's recordings
    together, the conditions in their order, each with its condition's ``drawn`` components (their kinds, entry points,
    settings and signs, (rows, most conditions, most components) each); each present slot at its drawn length in
    ``frames``; the rest absent; and each row's ``kept`` variables, the family's."""
    rows, slots = frames.shape
    place = torch.arange(slots)
    present = place < (spontaneous + repeats.sum(1))[:, None]
    driven = present & (place >= spontaneous[:, None])
    condition = torch.full((rows, slots), -1, dtype=torch.int64)
    absent = (-1, -1, math.nan, math.nan)
    in_slots = [torch.full((rows, slots) + tuple(part.shape[2:]), empty, dtype=part.dtype)
                for part, empty in zip(drawn, absent)]
    most = repeats.shape[1]
    if most:
        # each slot's condition: how many of its row's conditions end at or before it, counted from the first slot
        ends = spontaneous[:, None] + torch.cumsum(repeats, 1)
        of = torch.searchsorted(ends, place.expand(rows, slots).contiguous(), right=True).clamp(max=most - 1)
        condition = torch.where(driven, of, -1)
        in_slots = []
        for part, empty in zip(drawn, absent):
            trailing = (1,) * (part.dim() - 2)
            index = of.view(rows, slots, *trailing).expand(rows, slots, *part.shape[2:])
            in_slots.append(torch.where(driven.view(rows, slots, *trailing), part.gather(1, index), empty))
    kind, entry, settings, sign = in_slots
    return Designs(present=present, frames=torch.where(present, frames, 0), condition=condition, kind=kind,
                   entry=entry, settings=settings, sign=sign, kept=kept, entry_points=tuple(family.entry_points),
                   variables=tuple(family.keep))


def _refuse_outside(box, values: torch.Tensor, kind: str, setting: str) -> None:
    """A ValueError naming the first of ``values``, a ``kind``'s ``setting``, that lies outside its ``box``: below a
    box's low end or above its high one, other than a fixed setting's value, or not among a choice's."""
    if isinstance(box, Box):
        inside = (values >= box.lo) & (values <= box.hi)
    elif isinstance(box, Fixed):
        inside = values == box.value
    else:
        inside = torch.isin(values, torch.tensor([float(value) for value in box.values], dtype=values.dtype))
    if not bool(inside.all()):
        raise ValueError(f"A {kind} component's {setting}, {float(values[~inside][0])!r}, lies outside its box in the "
                         f"family, {box}: the family could not draw it.")


def _placed(box, values: torch.Tensor) -> torch.Tensor:
    """Where ``values`` lie in their box, from 0 at its low end to 1 at its high one, in the log on a log box; a fixed
    setting at 0.5."""
    if isinstance(box, Fixed):
        return torch.full_like(values, 0.5)
    if box.scale == "log":
        lo, hi = math.log(box.lo), math.log(box.hi)
        return (torch.log(values) - lo) / (hi - lo)
    return (values - box.lo) / (box.hi - box.lo)
