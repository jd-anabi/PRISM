"""The three sets of recordings a trained posterior is checked on, made from the experiment it was trained for.

A posterior is only ever as good as the sets it was checked on, and those are of its own experiment: ``made`` makes each
of ``NAMES`` over the experiment's ranges, recording its variables at its frame interval.

    ``spontaneous-pair``  two spontaneous recordings, each as long as the longest of the experiment's own;
    ``bench``             the experiment's own recordings, its usual set;
    ``largest``           the most the ranges draw: as many spontaneous recordings as they allow, lowered until one
                          drive fits beside them where a drive is drawn at all; then as many drives as fit in what is
                          left, at the fewest recordings each; then each drive recorded as many times as still fits,
                          the first drives once more each where that leaves some over; every recording of the longest
                          length. Its drives are single tones spread evenly on a log scale over the frequency's range,
                          both ends among them, the others at four figures, on the model's inputs in turn, at the
                          amplitude the usual set drives an input with (the middle of its range with none).

EACH LIES INSIDE THE RANGES, so that the checks never refuse it. Where the ranges hold no such set, or the usual set was
typed for other ranges, the set is the nearest they hold: the number of drives nearest the one asked for, then the
counts brought inside, a count too many taken from the largest and one too few added to the smallest; a length, or a
setting of a drive, at the nearest value of its range; a drive the ranges do not draw replaced by a tone they do. Ranges
that draw no tone (steps alone, or growing and decaying drives) give one drive of the first kind they draw, as early as
it may set in, each of its other settings at the middle of its range, its amplitudes spread as the tones' frequencies
are. ``about`` says in a sentence what each set holds, and when it is the nearest the ranges hold. Ranges no set of
recordings satisfies are refused under the experiment.

FROM A FILE, OR MADE. ``read`` gives the set of one of the three names for an experiment: the file of that name in the
model's folder of experiments, or else the one file named after it (``bench-*.json``, its twin), when it stands for the
made set: the same recordings (``equal``), of the same variables, recorded alike and with the same measurement noise,
over the same ranges, at the same frame interval. Its words and its text are then the file's, so a record's text is
what was simulated. Otherwise the made set. So the recordings of a set are always the made set's; the files written by
hand for the hair bundle, which hold them, are read as they always were for a posterior trained for the experiment they
were written for; and a posterior is never checked on another's. Where the set is made though files of its name are
there, one line of the log names each with why it was passed over, in a warning when one of them cannot be read or two
twins could each stand for the set.

WHAT A RECORD WAS READ AT. A verdict is of recordings, not of a name: an earlier build read every posterior at the
model's own files, so what a name stood for then may be another set than what it stands for now. ``recorded_at`` gives
the set a record's entry was read at, from the text it holds or, for one of an earlier build, which holds that text's
digest alone, from the model's files and today's sets; ``equal`` then says whether it is a design's now.

WHERE THE BAR ON NARROWING IS JUDGED (``bar_of``, ``judged``). The bar of 0.69 was measured on tier-1's twelve
parameters (``TIER_1``) at two spontaneous recordings of ``MEASURED_S`` seconds, and is the bar of a posterior of those
parameters whose spontaneous pair is that one, judged there. Any other posterior must have learned something, judged at
its experiment's own recordings, its usual set, or at the earlier set they are, its time scale read against the part of
its range they leave it (core/SBI/set_pass_rule.py): for one of other parameters no bar was measured, and for one of
those twelve whose spontaneous pair is another the bar was measured on other recordings (``measured_elsewhere``).

``equal`` says whether two sets are the same recordings under the same drives, whatever they are named and in whatever
order they stand: the pass rule checks such a set once (core/SBI/set_pass_rule.py).

STANDARD LIBRARY ONLY, but for core/experiments.py and the refusals: a page shows the three sets while the ranges are
typed, before anything heavy is imported.
"""
from __future__ import annotations

import functools
import hashlib
import itertools
import logging
import math
from dataclasses import replace
from pathlib import Path

from core import experiments
from core.experiments import Box, Choice, ComponentSpec, Condition, Experiment, Family, Fixed, Recording
from core.refusals import Refusal

log = logging.getLogger(__name__)

#: The three sets, by the names the checks and their records hold them under, in the order they are checked in.
NAMES = ("spontaneous-pair", "bench", "largest")
#: The set the measured bar is judged at; the usual set, any other posterior's; and the largest.
PAIR, USUAL, LARGEST = NAMES
#: What a posterior's narrowing is held to: the bar measured, or that it learned something.
MEASURED, LEARNED = "measured", "learned"
#: What the measured bar was measured on: tier-1's twelve parameters, the hair bundle's but the temperature, at two
#: spontaneous recordings of this many seconds.
TIER_1 = ("k", "n", "beta", "f_max", "s", "lam", "temp", "tau", "tau_c", "delta_E", "x_scale", "t_scale")
MEASURED_S = 10.0
#: The kinds of drive that are tones, the first drawn taken.
TONES = ("sin", "triangular")
#: The figures a tone's frequency, and an amplitude read off the middle of its range, are rounded to.
FIGURES = 4
#: How far apart, relatively, two ends of a range may lie and be the same end: a rounding of either.
_ROUNDING = 1e-9


# ── the three sets ───────────────────────────────────────────────────────────────────────────────────────────────────
def made(name: str, experiment: Experiment) -> Experiment:
    """The set ``name``, one of ``NAMES``, made from ``experiment`` (the module's account): an experiment of that name
    whose recordings are the set, of the same variables over the same ranges at the same frame interval. A Refusal,
    under the experiment, for ranges no set of recordings satisfies; a ValueError for any other name."""
    if name not in NAMES:
        raise ValueError(f"The sets a posterior is checked on are {', '.join(map(repr, NAMES))}; got {name!r}.")
    conditions, recordings, about = {"spontaneous-pair": _pair, "bench": _usual, "largest": _largest}[name](experiment)
    return replace(experiment, name=name, about=about, conditions=conditions, recordings=recordings)


def _pair(experiment: Experiment) -> tuple:
    family = experiment.family
    # with no spontaneous recording drawn, two recordings under one drive
    spontaneous, repeats = _nearest_counts(experiment, 2, [2] if family.spontaneous[1] == 0 else [])
    length = _length_near(experiment, _usual_length(experiment))
    conditions = _own_or_spread(experiment, experiment.conditions, len(repeats), length)
    recordings = _recordings(experiment, [length] * spontaneous, conditions, [[length] * count for count in repeats])
    if not repeats and spontaneous == 2:
        return conditions, recordings, f"Two spontaneous recordings of {length:g} s."
    return conditions, recordings, (f"The nearest the experiment's ranges hold to two spontaneous recordings: "
                                    f"{words(recordings)}.")


def _usual(experiment: Experiment) -> tuple:
    named = {condition.name: condition for condition in experiment.conditions}
    own = [named[name] for name in dict.fromkeys(one.condition for one in experiment.recordings if one.condition)]
    if _inside(experiment):
        return (experiment.conditions, experiment.recordings,
                f"The experiment's own recordings: {words(experiment.recordings)}.")
    lengths = {name: [_length_near(experiment, one.length) for one in experiment.recordings if one.condition == name]
               for name in (None, *(condition.name for condition in own))}
    spontaneous, repeats = _nearest_counts(experiment, len(lengths[None]), [len(lengths[one.name]) for one in own])
    usual = _length_near(experiment, _usual_length(experiment))
    conditions = _own_or_spread(experiment, own, len(repeats), usual)
    recordings = _recordings(experiment, _as_many(lengths[None], spontaneous, usual), conditions,
                             [_as_many(lengths.get(condition.name, []), count, usual)
                              for condition, count in zip(conditions, repeats)])
    return conditions, recordings, (f"The experiment's own recordings, brought inside its ranges: "
                                    f"{words(recordings)}.")


def _largest(experiment: Experiment) -> tuple:
    spontaneous, repeats = _most_counts(experiment)
    length = _length_near(experiment, math.inf)
    conditions = _spread(experiment, len(repeats))
    recordings = _recordings(experiment, [length] * spontaneous, conditions, [[length] * count for count in repeats])
    under = "" if not conditions else f", under {len(conditions)} drive" + ("" if len(conditions) == 1 else "s")
    return conditions, recordings, f"The largest set the experiment's ranges hold: {words(recordings)}{under}."


# ── the counts ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _drives(family: Family) -> int:
    """The most drives the ranges ``family`` draw in a set; none where they draw no kind of drive, or on no input."""
    return family.conditions[1] if family.kinds and family.entry_points else 0


def _most_counts(experiment: Experiment) -> tuple[int, list]:
    """The largest set's counts (the module's account): its spontaneous recordings, and the recordings of each drive, as
    many of each as fit; where that leaves some over, the first drives once more each."""
    family, drawn = experiment.family, _drives(experiment.family)
    fewest, most = max(family.recordings[0], 1), family.recordings[1]
    for spontaneous in range(min(family.spontaneous[1], most), family.spontaneous[0] - 1, -1) if drawn else ():
        left = most - spontaneous
        for drives in range(min(drawn, left // family.repeats[0]), max(family.conditions[0], 1) - 1, -1):
            if spontaneous + drives * family.repeats[1] >= fewest:
                each, over = divmod(min(left, drives * family.repeats[1]), drives)
                return spontaneous, [each + (at < over) for at in range(drives)]
    return _nearest_counts(experiment, most, [])                     # no drive drawn, or none that fits


def _nearest_counts(experiment: Experiment, spontaneous: int, repeats: list) -> tuple[int, list]:
    """The counts the ranges hold nearest ``spontaneous`` spontaneous recordings and a drive recorded each of
    ``repeats`` times (the module's account): the spontaneous recordings, and the recordings of each drive. Refused
    under the experiment when they hold none."""
    family = experiment.family
    fewest, most = max(family.recordings[0], 1), family.recordings[1]
    held = [count for count in range(family.conditions[0], _drives(family) + 1)
            if family.spontaneous[0] + count * family.repeats[0] <= most
            and family.spontaneous[1] + count * family.repeats[1] >= fewest]
    if not held:
        raise Refusal(f"The ranges of the experiment '{experiment.name}' hold no set of recordings: no count of "
                      f"spontaneous recordings, of drives and of recordings of each gives {fewest} to {most} in all.",
                      field="experiment")
    drives = min(held, key=lambda count: (abs(count - len(repeats)), count))
    asked = [spontaneous, *(repeats + [family.repeats[0]] * drives)[:drives]]
    ranges = [family.spontaneous] + [family.repeats] * drives
    counts = [min(max(count, lo), hi) for count, (lo, hi) in zip(asked, ranges)]
    while sum(counts) > most:
        counts[max((at for at, (lo, _hi) in enumerate(ranges) if counts[at] > lo),
                   key=lambda at: (counts[at], at))] -= 1
    while sum(counts) < fewest:
        counts[min((at for at, (_lo, hi) in enumerate(ranges) if counts[at] < hi),
                   key=lambda at: (counts[at], at))] += 1
    return counts[0], counts[1:]


# ── the lengths ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _usual_length(experiment: Experiment) -> float:
    """The longest of the experiment's own recordings, in seconds; the longest its ranges allow for one that has
    none."""
    return max((one.length for one in experiment.recordings), default=math.inf)


def _length_near(experiment: Experiment, length: float) -> float:
    """The length nearest ``length`` that the ranges draw, in seconds, a whole number of frames; refused under the
    experiment when their lengths hold no whole number of frames. An end of the range that is one is taken as
    written."""
    box, interval = experiment.family.length, experiment.frame_interval
    lo, hi = _ends(box)

    def whole(value: float) -> bool:
        frames = value / interval
        return abs(frames - round(frames)) <= experiments.FRAME_TOLERANCE * frames and (
            round(frames) >= experiments.FEWEST_FRAMES)

    if lo <= length <= hi and whole(length):
        return length
    first = lo if whole(lo) else max(math.ceil(lo / interval), experiments.FEWEST_FRAMES) * interval
    last = hi if whole(hi) else math.floor(hi / interval) * interval
    if not lo <= first <= last <= hi:
        raise Refusal(f"The ranges of the experiment '{experiment.name}' hold no set of recordings: a recording of "
                      f"{lo:g} to {hi:g} s holds no whole number of frames, at least {experiments.FEWEST_FRAMES}, at "
                      f"{interval:g} s a frame.", field="experiment")
    if length <= first or length >= last:
        return first if length <= first else last
    near = round(length / interval) * interval
    return min(max(near, first), last)


def _as_many(lengths: list, count: int, usual: float) -> list:
    """``count`` lengths, those of ``lengths`` first and over again, ``usual`` each when there is none."""
    return [(lengths or [usual])[at % len(lengths or [usual])] for at in range(count)]


# ── the drives ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _ends(box) -> tuple[float, float]:
    """The two ends of the range ``box``, one value twice for a range of one."""
    return (box.lo, box.hi) if isinstance(box, Box) else (box.value, box.value)


def _nearest(value: float, box) -> float:
    """The value of the range ``box`` nearest ``value``."""
    if isinstance(box, Choice):
        return value if value in box.values else box.values[0]
    lo, hi = _ends(box)
    return min(max(value, lo), hi)


def _figured(value: float, box) -> float:
    """``value`` at ``FIGURES`` figures, inside the range ``box``."""
    return _nearest(float(f"{value:.{FIGURES}g}"), box)


def _middle(box) -> float:
    """The middle of the range ``box``, on its own scale, at ``FIGURES`` figures."""
    if isinstance(box, Fixed):
        return box.value
    return _figured(math.sqrt(box.lo * box.hi) if box.scale == "log" else 0.5 * (box.lo + box.hi), box)


def _spaced(box, count: int) -> list:
    """``count`` values spread evenly over the range ``box``, both ends among them, on a log scale where it lies above
    0, the others at ``FIGURES`` figures (as they are when two would round to one); the middle of it alone for one; one
    value, over again, for a range of one."""
    lo, hi = _ends(box)
    if lo == hi:
        return [lo] * count

    def at(share: float) -> float:
        return lo * (hi / lo) ** share if lo > 0 else lo + (hi - lo) * share

    if count == 1:
        return [_figured(at(0.5), box)]
    exact = [_nearest(at(i / (count - 1)), box) for i in range(1, count - 1)]
    rounded = [_figured(value, box) for value in exact]
    values = [lo, *rounded, hi]
    return values if len(set(values)) == count else [lo, *exact, hi]


def _amplitude(experiment: Experiment, kind: str, entry_point: str) -> float:
    """The amplitude the usual set drives ``entry_point`` with, by a drive of ``kind`` where it has one; else the first
    it drives any other input with; inside its range. The middle of the range where the usual set has no drive."""
    box = experiment.family.boxes[kind]["amp"]
    used = [one for condition in experiment.conditions for one in condition.components if "amp" in one.settings]
    used.sort(key=lambda one: (one.entry_point != entry_point, one.kind != kind))
    return _nearest(used[0].settings["amp"], box) if used else _middle(box)


def _spread(experiment: Experiment, count: int, taken=()) -> tuple[Condition, ...]:
    """``count`` drives spread over the ranges (the module's account), under names none of ``taken`` holds; of the
    fewest components the ranges draw in one, each a place of its own along the spread."""
    if not count:
        return ()
    family = experiment.family
    kind = next((one for one in TONES if one in family.kinds), next(iter(family.kinds)))
    boxes, together = family.boxes[kind], max(family.components[0], 1)
    along = "freq" if kind in TONES else "amp"
    values = _spaced(boxes[along], count * together)

    def component(place: int, value: float) -> ComponentSpec:
        entry_point = family.entry_points[place % len(family.entry_points)]
        settings = {setting: _nearest(0.0, boxes[setting]) if setting in ("phase", "offset", "onset")
                    else _middle(boxes[setting]) for setting in experiments.SETTINGS[kind]}
        settings["amp"] = _amplitude(experiment, kind, entry_point)
        settings[along] = value
        return ComponentSpec(kind, entry_point, settings,
                             int(_nearest(-1, boxes["sign"])) if kind == "exponential" else 1)

    width, names, at = max(len(str(count)), 2), [], 1
    while len(names) < count:
        name = f"{'tone' if kind in TONES else 'drive'}_{at:0{width}d}"
        at += 1
        if name not in taken:
            names.append(name)
    return tuple(Condition(name, tuple(component(i + k, values[i + k * count]) for k in range(together)))
                 for i, name in enumerate(names))


def _own_or_spread(experiment: Experiment, own, count: int, length: float) -> tuple[Condition, ...]:
    """``count`` drives: those of ``own`` first, each brought inside the ranges, then others spread over them. A drive
    of ``own`` sets in before a recording ``length`` seconds long ends."""
    own = list(own)[:count]
    spread = _spread(experiment, count, taken={condition.name for condition in own})
    family = experiment.family
    fewest, most = max(family.components[0], 1), family.components[1]
    held = []
    for condition, other in zip(own, spread):
        spare = itertools.cycle(other.components)
        components = [_brought_inside(one, family, length) or next(spare) for one in condition.components[:most]]
        components += [next(spare) for _ in range(len(components), fewest)]
        held.append(replace(condition, components=tuple(components)))
    return (*held, *spread[len(held):])


def _brought_inside(component: ComponentSpec, family: Family, length: float) -> "ComponentSpec | None":
    """``component`` with each setting at the nearest value of its range, setting in before a recording of ``length``
    seconds ends; None for one of a kind, or on an input, the ranges do not draw."""
    if component.kind not in family.kinds or component.entry_point not in family.entry_points:
        return None
    boxes = family.boxes[component.kind]
    settings = {setting: _nearest(value, boxes[setting]) for setting, value in component.settings.items()}
    if settings.get("onset", 0.0) >= length:
        settings["onset"] = _ends(boxes["onset"])[0]
    sign = int(_nearest(component.sign, boxes["sign"])) if component.kind == "exponential" else component.sign
    return replace(component, settings=settings, sign=sign)


# ── a set as an experiment ───────────────────────────────────────────────────────────────────────────────────────────
def _recordings(experiment: Experiment, spontaneous: list, conditions, driven: list) -> tuple[Recording, ...]:
    """The spontaneous recordings, of the lengths ``spontaneous``, and then each drive's, of the lengths in its place of
    ``driven``; one that would end before its drive sets in as long as the ranges allow."""
    recordings = [Recording(None, length) for length in spontaneous]
    for condition, lengths in zip(conditions, driven):
        onset = max(one.settings.get("onset", 0.0) for one in condition.components)
        recordings += [Recording(condition.name, length if length > onset else _length_near(experiment, math.inf))
                       for length in lengths]
    return tuple(recordings)


def _inside(experiment: Experiment) -> bool:
    """Whether the experiment's own recordings lie inside its ranges, as the reader of its file judges them."""
    try:
        experiments.experiment_text(experiment)
    except experiments.ExperimentRefusal:
        return False
    return True


def described(one: Experiment) -> str:
    """What the set ``one`` says of itself: its description, and what it holds where the file it was read from gives none."""
    return one.about or f"{words(one.recordings)}."


def words(recordings) -> str:
    """What a set holds, in words: how many recordings of what length, and how many of them are driven."""
    driven = sum(one.condition is not None for one in recordings)
    spontaneous = len(recordings) - driven
    shortest, longest = min(one.length for one in recordings), max(one.length for one in recordings)
    of = f"of {longest:g} s" if f"{shortest:g}" == f"{longest:g}" else f"of {shortest:g} to {longest:g} s"
    if driven and spontaneous:
        return f"{len(recordings)} recordings {of}, {spontaneous} spontaneous and {driven} driven"
    kind = "driven" if driven else "spontaneous"
    return f"{len(recordings)} {kind} recording" + ("" if len(recordings) == 1 else "s") + f" {of}"


# ── two sets beside each other ───────────────────────────────────────────────────────────────────────────────────────
def equal(one: Experiment, other: Experiment) -> bool:
    """Whether the sets ``one`` and ``other`` are the same recordings under the same drives: as many spontaneous
    recordings of each length, and the same drives, each of the same components and recorded as many times at each
    length, in whatever order, whatever they are named. What is recorded of the cell is no part of it."""
    return _held(one) == _held(other)


def _held(experiment: Experiment) -> tuple:
    interval = float(experiment.frame_interval)

    def frames(name) -> tuple:
        return tuple(sorted(round(one.length / interval) for one in experiment.recordings if one.condition == name))

    drives = sorted((tuple(sorted((one.kind, one.entry_point, tuple(one.settings.items()), one.sign)
                                  for one in condition.components)), frames(condition.name))
                    for condition in experiment.conditions)
    return frames(None), tuple(one for one in drives if one[1])


def _same_box(one, other) -> bool:
    if type(one) is not type(other):
        return False
    if isinstance(one, Box):
        return one.scale == other.scale and _same(one.lo, other.lo) and _same(one.hi, other.hi)
    return _same(one.value, other.value) if isinstance(one, Fixed) else set(one.values) == set(other.values)


def _same(one: float, other: float) -> bool:
    return math.isclose(one, other, rel_tol=_ROUNDING, abs_tol=0.0)


def same_ranges(one: Family, other: Family) -> bool:
    """Whether the ranges ``one`` and ``other`` draw the same sets of recordings: the same counts, kinds of drive,
    inputs in their order, range of each setting and lengths. How often each kind of drive, and each variable, is drawn
    is no part of it."""
    counts = [(family.spontaneous, family.conditions, family.repeats, family.components, family.recordings)
              for family in (one, other)]
    return (counts[0] == counts[1] and set(one.kinds) == set(other.kinds) and one.entry_points == other.entry_points
            and _same_box(one.length, other.length)
            and all(set(one.boxes[kind]) == set(other.boxes[kind])
                    and all(_same_box(box, other.boxes[kind][setting]) for setting, box in one.boxes[kind].items())
                    for kind in one.kinds))


def _why_not(experiment: Experiment, own: Experiment) -> str:
    """Why a file holding ``experiment`` does not stand for the made set ``own`` (the module's account), as a sentence
    goes on after the file's name; "" for one that does."""
    if not experiments.recorded_alike(experiment.channels, own.channels):
        return "records other variables"
    if not experiments.same_interval(experiment.frame_interval, own.frame_interval):
        return "is at another frame interval"
    if not same_ranges(experiment.family, own.family):
        return "is over other ranges"
    if not all(_same(one.noise, its.noise) for one, its in zip(experiment.channels, own.channels)):
        return "records with another measurement noise"
    return "" if equal(experiment, own) else f"holds other recordings ({told_apart(experiment, own)})"


# ── the bar ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def _where_measured(experiment: Experiment) -> bool:
    """Whether the set ``experiment`` is the one the measured bar was measured at."""
    frames = round(MEASURED_S / experiment.frame_interval)
    return _held(experiment) == ((frames, frames), ())


def bar_of(parameters, pair: Experiment, usual: Experiment) -> tuple[str, str]:
    """What the narrowing of a posterior of ``parameters`` (the temperatures left out) is held to, ``MEASURED`` or
    ``LEARNED``, and the name of the set it is judged at, given its spontaneous pair ``pair`` and its usual set
    ``usual``."""
    if sorted(parameters) == sorted(TIER_1) and _where_measured(pair):
        return MEASURED, PAIR
    return LEARNED, PAIR if equal(pair, usual) else USUAL


def measured_elsewhere(parameters, pair: Experiment) -> bool:
    """Whether the bar was measured on a posterior's ``parameters`` (the temperatures left out), but on other recordings
    than its spontaneous pair ``pair``."""
    return sorted(parameters) == sorted(TIER_1) and not _where_measured(pair)


def judged(rule: str, experiment: Experiment, usual: Experiment) -> bool:
    """Whether the bar ``rule`` is judged at the set ``experiment`` of a posterior whose usual set is ``usual``: the
    measured one at the recordings it was measured at, the other at the usual set's, whatever name they are checked
    under."""
    return _where_measured(experiment) if rule == MEASURED else equal(experiment, usual)


def draws_a_drive(experiment: Experiment) -> bool:
    """Whether the largest set ``experiment``'s ranges hold has a driven recording: with none, no set a posterior
    trained for it is checked on has one, however many drives the ranges draw at most. For ranges that hold no set at
    all, whether they draw a drive."""
    try:
        return any(one.condition is not None for one in made(LARGEST, experiment).recordings)
    except Refusal:
        return _drives(experiment.family) > 0


def never_driven(experiment: Experiment) -> tuple[str, ...]:
    """The drives the ranges of ``experiment`` draw that no recording of any of the three sets made from it is driven on,
    in the ranges' order: a set holds fewer drives than the model has where its ranges leave no room for more, so a
    posterior trained on them all is not checked on each. None where no recording of the sets is driven at all, which
    ``draws_a_drive`` tells, nor for ranges that hold no set."""
    try:
        on = {component.entry_point for name in NAMES for condition in made(name, experiment).conditions
              for component in condition.components}
    except Refusal:
        return ()
    return tuple(one for one in experiment.family.driven if on and one not in on)


# ── what a record was read at ────────────────────────────────────────────────────────────────────────────────────────
def digest(experiment: Experiment) -> "str | None":
    """The sha256 a record names ``experiment`` by: of its file's whole text as the software writes it
    (``experiments.experiment_text``); None for one that cannot be written so."""
    try:
        return hashlib.sha256(experiments.experiment_text(experiment).encode("utf-8")).hexdigest()
    except (Refusal, ValueError):            # a text UTF-8 cannot hold, half of a pair of codes in it, is the second
        return None


def by_digest(folder) -> dict:
    """Each experiment of the model's folder ``folder``, by its ``digest``: what tells the recordings of a record of an
    earlier build, which holds that digest and no text. A file that cannot be read is left out, and nothing is said of
    it here; no folder gives none."""
    found = {}
    for path in sorted(Path(folder).glob("*.json")):
        try:
            held = experiments.read_experiment(path)
        except experiments.ExperimentRefusal:
            continue
        found[digest(held)] = held
    found.pop(None, None)
    return found


def recorded_at(entry, sets=(), files=None) -> "Experiment | None":
    """The set a record's ``entry`` for a design was read at: the one its ``text`` holds; for an entry of an earlier
    build, which holds the sha256 alone, or one whose text cannot be read, the one of the model's ``files``
    (``by_digest``), or of today's ``sets``, whose digest that is. None where neither tells it."""
    text, held = entry.get("text"), entry.get("sha256")
    read = _of_text(text) if isinstance(text, str) else None
    if read is not None or not isinstance(held, str):
        return read
    return (files or {}).get(held) or next((one for one in sets if one is not None and digest(one) == held), None)


@functools.lru_cache(maxsize=256)
def _of_text(text: str) -> "Experiment | None":
    """The experiment of a record's text, read once however often a page asks; None for one that cannot be read."""
    try:
        return experiments.read_text(text, "")
    except experiments.ExperimentRefusal:
        return None


def told_apart(read: Experiment, now: Experiment) -> str:
    """What the set ``read`` holds, beside ``now``, a set of other recordings: in words, and, where the words are the
    same for both, that its recordings are of other lengths or under other drives."""
    said = words(read.recordings)
    if said != words(now.recordings):
        return said
    lengths = [sorted((one.condition is None, round(one.length / each.frame_interval)) for one in each.recordings)
               for each in (read, now)]
    return f"{said}, under other drives" if lengths[0] == lengths[1] else f"{said}, of other lengths"


# ── from a file, or made ─────────────────────────────────────────────────────────────────────────────────────────────
def read(folder, name: str, trained: Experiment, *, say: bool = True) -> Experiment:
    """The set ``name``, one of ``NAMES``, of the experiment ``trained`` (the module's account): from its file in
    ``folder``, the model's folder of experiments, where one stands for it, else made. The log names the files passed
    over unless ``say`` is False, as for a page that reads the sets again at each of its readings. A Refusal, under the
    experiment, for ranges no set satisfies."""
    folder, own = Path(folder), made(name, trained)
    unread, passed = [], []

    def stands(path: Path) -> "Experiment | None":
        try:
            held = experiments.read_experiment(path)
        except experiments.ExperimentRefusal as error:
            unread.append(f"'{path.name}' cannot be read: {str(error).rstrip('.')}")
            passed.append(unread[-1])
            return None
        why = _why_not(held, own)
        if why:
            passed.append(f"'{path.name}' {why}")
        return None if why else held

    named = folder / f"{name}.json"
    found = stands(named) if named.is_file() else None
    if found is None:
        twins = [(path, held) for path in sorted(folder.glob(f"{name}-*.json")) if path.is_file()
                 for held in (stands(path),) if held is not None]
        if len(twins) == 1:
            found = twins[0][1]
        elif twins:
            passed.append(f"{' and '.join(repr(path.name) for path, _held in twins)} could each be read as it")
    if say and found is None and passed:
        (log.warning if unread or len(twins) > 1 else log.info)(
            f"[sets] the set '{name}' is made from the experiment '{trained.name}': {'; '.join(passed)}.")
    elif say and unread:
        log.warning(f"[sets] the set '{name}' is read from '{found.name}.json': {'; '.join(unread)}.")
    return own if found is None else found
