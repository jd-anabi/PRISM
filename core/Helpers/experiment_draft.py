"""An experiment as its form holds it while it is typed: opened from its file, its ranges proposed, read, judged, and
saved.

    draft = open_experiment(model, name)      one of a model's experiments; new_experiment(model) for a new one
    reading = read_experiment_draft(draft)    what is wrong, what a training would draw, and what a save would write
    save_experiment_draft(draft)              the save, refused for whatever the reading calls an error

THE DRAFT holds what a person records of a cell, half typed or wrong: a number is None while its field is blank. The
usual set is a count of spontaneous recordings and a row a drive, each of recordings of one length. No window is needed
to read or to save one, and a reading changes nothing of the draft it is handed, so a page may hand a copy to a thread.

THE RANGES a training draws its sets from are proposed from the usual set (``proposed_ranges``), and follow it until a
person types one: a range in ``ExperimentDraft.typed`` is theirs and stays. One opened with the numbers PRISM would
propose is PRISM's still. A usual set without a drive draws none, and a range of the drives typed before stays in the
draft for the drive that comes back. The amplitude, the frequency and the length are drawn on a log scale, the phase and
the constant force evenly. Every drive's amplitude is drawn from one range, so the drives of an experiment share one
unit.

FRAMES. The interval is held in seconds. A recording is a whole number of frames, so a length typed is taken to the
nearest one when the experiment is made of the draft, and an end of the range of lengths no further than half a frame
from a length of the usual set is that length: 10 s at 2,400 frames a second, whose interval is no short decimal, is
24,000 frames wherever it is typed. A training reads recordings of ``SHORTEST_FRAMES`` or more, and frames show no
frequency of half their rate or above.

WHAT THE FORM HOLDS is an experiment of sine drives. A file that holds anything it has no field for, another kind of
drive above all, is opened as it was saved and stays so (``ExperimentDraft.not_held``), its sets shown from the file.
Whether the form holds one is not guessed: what the draft makes is held beside what the file holds.

WHAT A SAVE MAY DO. It writes one file. An experiment that a posterior or a kept training holds stays as it is, and so
does one named for a set PRISM checks its trainings on; each can be saved as a copy, under another name. No file is
written over but one PRISM wrote, byte for byte, that is still what was opened. A kept training's record holds the ranges
of its experiment and no more, so one of those ranges stays as it is too, and says that it is the ranges that are the same.
A copy in which nothing differs yet is not saved: it holds what the record does, so it would stay as it is as well.
"""
from __future__ import annotations

import copy
import hashlib
import logging
import math
import re
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path

from core import config, drives, experiments
from core.artifacts import used as records
from core.experiments import Box, Channel, ComponentSpec, Condition, Experiment, Family, Fixed, Recording
from core.Helpers import file_manager, model_draft, model_store
from core.Helpers.model_draft import Line, used_sentence
from core.Helpers.model_import import counted, listed
from core.Helpers.units import dimension
from core.refusals import Refusal
from core.SBI import check_sets, frame_steps, set_models

log = logging.getLogger(__name__)

#: The fewest frames of a recording a training reads: its learned part reads none shorter (core/SBI/set_encoder.py).
SHORTEST_FRAMES = 513
#: What a new experiment's usual set is: so many spontaneous recordings, each of so many seconds.
FIRST_COUNT, FIRST_LENGTH = 2, 10.0
#: The most a count may be: a training holds a place for each recording of the largest set it may draw.
MOST = 1000
#: The fewest fine steps the simulator takes from a frame to the next at any time scale under the model's longest.
FEWEST_STEPS = 2
#: The sets shown beside the ranges.
SETS_SHOWN = 3
#: What the ranges are of, in the order the form shows them: each of the parts of the family of designs a training draws
#: from, a drive's settings among them, and the drives it draws.
RANGES = ("spontaneous", "conditions", "repeats", "recordings", "length", "freq", "amp", "entries", "components", "phase",
          "offset")
#: The ranges that are not of the drives, which an experiment of spontaneous recordings has.
OF_ANY = ("spontaneous", "recordings", "length")
#: Any phase at all.
FULL_CIRCLE = (0.0, 2 * math.pi)
#: How the numbers of each range are drawn.
_SCALES = {"length": "log", "freq": "log", "amp": "log", "phase": "linear", "offset": "linear"}
_COUNTS = {"spontaneous": 0, "conditions": 0, "repeats": 1, "recordings": 1, "components": 1}   # each with its least
# The upper ends proposed for the counts, raised to hold the usual set.
_MOST_PROPOSED = {"spontaneous": 8, "conditions": 12, "repeats": 6, "recordings": 32}
# Of half the frame rate, the most a frequency is proposed up to.
_SHOWN = 0.99
_NAME = re.compile(r"\w(?:[\w.-]*[\w-])?")
_NAME_MOST = 64
_A_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# What each kind of drive the form has no field for is called.
_KINDS = {"step": "steps", "triangular": "triangular waves", "exponential": "drives that grow or decay"}
_NOTHING = "Nothing has changed, so a save writes no file."
# What each range is called in a sentence, but the constant part of a drive, which its unit names (``_called``).
_CALLED = {"spontaneous": "spontaneous recordings", "conditions": "different drives", "repeats": "recordings of each drive",
           "recordings": "recordings in all", "length": "the length of a recording", "freq": "the drive's frequency",
           "amp": "the drive's amplitude", "components": "tones at once", "phase": "the drive's phase"}
_UNITS = {"length": "s", "freq": "Hz", "phase": "rad"}
# What a drive that stays the same is, by a unit of its kind.
_CONSTANT = {"N": "force", "m/s": "speed", "m": "displacement"}


@dataclass(frozen=True)
class OfModel:
    """What a form needs of its model: its ``name``, ``compiled``, the unit each of its ``drives`` is given in, the unit
    of each of its ``scales`` that what is recorded can be shown in, the ``longest`` time scale of its ranges, in
    seconds, None where no file says, and ``ranged``, which answers what scales its bounds files range
    (``set_models.scales_ranged``): one that they alone name is taken where an experiment has it, and offered nowhere."""
    name: str
    compiled: object
    drives: dict
    scales: dict
    longest: float | None = None
    ranged: object = None

    def __deepcopy__(self, memo) -> "OfModel":
        return self                                             # read, and never changed


@dataclass(frozen=True)
class Opened:
    """The file a draft was opened from: the ``experiment`` it held, the ``digest`` of its bytes, and whether they are
    what PRISM writes of it, ``own``."""
    experiment: Experiment
    digest: str
    own: bool


@dataclass
class ExperimentDraft:
    """An experiment as its form holds it. ``interval`` is in seconds. ``variables`` are rows of what is recorded: its
    ``name``, the ``expr`` it is, the ``scale`` it is shown in (None for no unit, "" while none is chosen), its
    ``noise`` (a text where it reads as no number, None where it is blank) and how often a set records it, ``keep``.
    ``spontaneous`` is the ``count`` and the ``length`` of the usual set's recordings without a drive, and ``drives`` a
    row a drive: its ``name`` in the file, "" for one just added, the ``entry`` it drives, ``freq``, ``amp``, ``count``
    and ``length``. ``ranges`` holds the two ends of each of ``RANGES`` a person typed, or a page shows, "entries" the
    names of the drives drawn; ``typed`` are those a person typed. ``alone`` tells an opened experiment whose ranges
    draw drives and whose usual set has none. ``seed`` draws the sets shown beside the ranges.

    ``original`` is the name of the experiment it was opened from, None for a new one, and ``opened`` its file; ``copied``
    tells one that a person opened to be a copy of that one, whatever name is typed in it; ``used`` are the records that
    hold it, the newest first; ``not_held`` says what of it the form has no field for, "" for nothing. ``of`` is the
    model. ``as_opened`` is the draft as it was opened, saved or begun."""
    model: str
    name: str = ""
    about: str = ""
    interval: float | None = experiments.FRAME_INTERVAL_S
    variables: list = field(default_factory=list)
    spontaneous: dict = field(default_factory=lambda: {"count": FIRST_COUNT, "length": FIRST_LENGTH})
    drives: list = field(default_factory=list)
    ranges: dict = field(default_factory=dict)
    typed: set = field(default_factory=set)
    alone: bool = False
    seed: int = 0
    original: str | None = None
    opened: Opened | None = None
    copied: bool = False
    used: tuple = ()
    not_held: str = ""
    of: OfModel | None = None
    as_opened: "ExperimentDraft | None" = field(default=None, repr=False)


@dataclass(frozen=True)
class Reading:
    """What a draft holds, as it was read. ``lines`` are what is said before a save, the errors first, each error with
    its ``part``, which of the fields it is about, and its ``row``: a variable's or a drive's place, "spontaneous", or
    None for a range or for a field there is one of. ``filled`` is the draft with the ranges as they stand, PRISM's
    proposals among them and none that is not drawn. ``experiment`` is the experiment it makes, None while something is
    blank or wrong; ``drawn`` the sets a training might draw, and ``checked`` those it will be checked on, each (its
    name, the set), both empty while the ranges cannot be drawn from. ``unit`` is what the amplitudes are given in, ""
    for drives of several. ``stays`` says why the experiment stays as it is, "" when it may change, and ``can_copy``
    whether it can be saved under another name then."""
    lines: tuple[Line, ...]
    filled: ExperimentDraft
    experiment: Experiment | None = None
    drawn: tuple[Experiment, ...] = ()
    checked: tuple[tuple[str, Experiment], ...] = ()
    unit: str = ""
    stays: str = ""
    can_copy: bool = False


# ── the model ────────────────────────────────────────────────────────────────────────────────────────────────────────
def of_model(model) -> OfModel:
    """What a form needs of ``model``, read from its files; refused where its file is gone, and as the store refuses one
    that does not read."""
    if not Path(config.model_file(model)).is_file():
        raise Refusal(f"The model {model} is not here any more: its file was moved or deleted.", field="experiment")
    doc = model_store.load_user_model(config.model_file(model))
    name, entries = doc["name"], doc.get("entry_points", ())
    units = model_draft.units_of_scales(doc, _units_of(doc))
    # a scale that is worked out is no number of the ranges, so nothing can be shown in it
    own = [entry["scale"] for entry in entries if "scale" in entry
           and ("derived" not in entry or entry["scale"] in doc["rescale"])]
    return OfModel(name, model_store.compile_model(doc), {entry["name"]: drives.given_in(entry) for entry in entries},
                   {scale: units[scale] for scale in dict.fromkeys(("x_scale", *own, "t_scale"))},
                   _longest_time_scale(name, doc, units), set_models.scales_ranged(set_models.bounds_files(name)))


def _units_of(doc: dict) -> tuple:
    """The words of the units file of the model of ``doc``, or with no such file the units its own two scales are in."""
    file = config.units_file(doc["name"])
    return file_manager.parse_units_file(file) if file.is_file() else tuple(
        doc["rescale"][scale]["unit"] for scale in ("x_scale", "t_scale"))


def longest_time_scale(model, words: tuple = ()) -> float | None:
    """The upper limit of the time scale of ``model``, in seconds, in the ranges the model is opened with; None where no file
    says, or none that reads. ``words`` are those of its units file where a caller has read them; it is read otherwise."""
    try:
        doc = model_store.load_user_model(config.model_file(model))
        return _longest_time_scale(doc["name"], doc, model_draft.units_of_scales(doc, words or _units_of(doc)))
    except (OSError, ValueError):                               # a refusal is a ValueError too
        return None


def _longest_time_scale(name: str, doc: dict, units: dict) -> float | None:
    """The upper limit of the time scale, in seconds, in the ranges the model is opened with: its bounds file
    ``default``, else the first by name, else the model file's own."""
    stems = model_draft.ranges_of(name)
    ranges = next((stem for stem in stems if stem.lower() == "default"), stems[0] if stems else None)
    scales = (model_draft.file_of_ranges(name, ranges)[1] if ranges else None) or {}
    hi, unit = scales.get("t_scale", (None, None))[1], units["t_scale"]
    if hi is None:
        hi, unit = doc["rescale"]["t_scale"]["hi"], doc["rescale"]["t_scale"]["unit"]
    try:
        return model_draft.in_seconds(hi, unit) if _number(hi) else None
    except ValueError:                                          # a unit of no time, which the model's own page refuses
        return None


def experiments_of(model) -> list[str]:
    """The experiments of ``model``, by name, the bench ones left out."""
    return sorted((path.stem for path in model_draft.experiment_files(config.experiments_folder(model))),
                  key=lambda stem: (stem.casefold(), stem))


# ── a new one, and one of a file ─────────────────────────────────────────────────────────────────────────────────────
def first_variable(name: str) -> dict:
    """The row of what a new experiment records first: the variable ``name``, on the model's length scale, in every
    set."""
    return {"name": name, "expr": name, "scale": "x_scale", "noise": 0.0, "keep": 1.0}


def another_variable(draft: ExperimentDraft) -> dict:
    """The row a variable added to ``draft`` starts as: the model's next one that is not recorded yet, if there is any,
    in half of the sets, with what it is shown in still to be chosen."""
    taken = {str(one["expr"]).strip() for one in draft.variables} | {str(one["name"]).strip() for one in draft.variables}
    name = next((one for one in draft.of.compiled.var_names if one not in taken), "")
    return {"name": name, "expr": name, "scale": "", "noise": 0.0, "keep": 0.5}


def another_drive(draft: ExperimentDraft) -> dict:
    """The row a drive added to ``draft`` starts as: its frequency and its amplitude to be typed, recorded as the last
    drive is, or else as the spontaneous recordings are."""
    last = draft.drives[-1] if draft.drives else {"entry": next(iter(draft.of.drives), ""), **draft.spontaneous}
    return {"name": "", "entry": last["entry"], "freq": None, "amp": None, "count": last["count"] or FIRST_COUNT,
            "length": last["length"]}


def new_experiment(model) -> ExperimentDraft:
    """A new experiment of ``model``, with no name yet: its first variable, two spontaneous recordings, no drive."""
    of = of_model(model)
    return begun(ExperimentDraft(model=of.name, variables=[first_variable(of.compiled.var_names[0])], of=of))


def open_experiment(model, name: str) -> ExperimentDraft:
    """The experiment ``name`` of ``model``, as the form holds it; refused under the experiment, in the reader's words,
    when its file does not read. It reads alone."""
    of = of_model(model)
    path = config.experiments_folder(of.name) / f"{name}.json"
    experiment = experiments.read_experiment(path)
    data = path.read_bytes()
    draft = ExperimentDraft(model=of.name, name=experiment.name, about=experiment.about, original=experiment.name, of=of,
                            interval=experiment.frame_interval,
                            opened=Opened(experiment, _digest(data), _is_prisms_own(data, experiment)),
                            used=tuple(records.records_of_experiment(of.name, experiment)))
    _hold(draft, experiment)
    draft.not_held = _not_held(draft, experiment)
    return begun(draft)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_prisms_own(data: bytes, experiment: Experiment) -> bool:
    """Whether ``data``, the bytes of the file of ``experiment``, are what PRISM writes of it, with either line end: the
    rule a bench experiment's file is held to as well."""
    text = experiments.experiment_text(experiment)
    return data in (text.encode("utf-8"), text.replace("\n", "\r\n").encode("utf-8"))


def begun(draft: ExperimentDraft) -> ExperimentDraft:
    """``draft``, noting that what it holds now is what it began with: nothing is typed in it yet."""
    draft.as_opened = replace(copy.deepcopy(draft), as_opened=None)
    return draft


def _hold(draft: ExperimentDraft, experiment: Experiment) -> None:
    """Give ``draft`` the rows and the ranges of ``experiment``, as far as the form has fields for them."""
    family, lengths = experiment.family, {}
    for one in experiment.recordings:
        lengths.setdefault(one.condition, []).append(one.length)
    draft.variables = [{"name": one.name, "expr": one.expr, "scale": one.scale, "noise": one.noise,
                        "keep": family.keep[one.name]} for one in experiment.channels]
    alone = lengths.get(None, [])
    draft.spontaneous = {"count": len(alone), "length": alone[0] if alone else max(one[0] for one in lengths.values())}
    for condition in experiment.conditions:
        first, held = condition.components[0], lengths[condition.name]
        draft.drives.append({"name": condition.name, "entry": first.entry_point, "freq": first.settings.get("freq"),
                             "amp": first.settings["amp"], "count": len(held), "length": held[0]})
    draft.alone = family.conditions[1] > 0 and not draft.drives
    boxes = family.boxes.get("sin", {}) if family.conditions[1] else {}
    held = {"spontaneous": family.spontaneous, "recordings": family.recordings, "length": _ends(family.length)}
    if family.conditions[1] or draft.drives:
        held.update(conditions=family.conditions, repeats=family.repeats, components=family.components,
                    entries=family.entry_points, **{key: _ends(box) for key, box in boxes.items()})
    draft.ranges = {key: list(held[key]) for key in RANGES if key in held}
    proposed = proposed_ranges(draft)
    draft.typed = {key for key, ends in draft.ranges.items() if list(proposed.get(key, ())) != ends}


def _ends(box) -> tuple[float, float]:
    return (box.lo, box.hi) if isinstance(box, Box) else (box.value, box.value)


def kinds_beside(experiment: Experiment) -> list[str]:
    """The kinds of drive ``experiment`` holds that the form has no field for, in its usual set or its ranges, each in
    words."""
    held = {one.kind for condition in experiment.conditions for one in condition.components}
    if experiment.family.conditions[1]:
        held |= set(experiment.family.kinds)
    return [words for kind, words in _KINDS.items() if kind in held]


def _not_held(draft: ExperimentDraft, experiment: Experiment) -> str:
    """What of ``experiment``, which ``draft`` was just filled from, the form has no field for, in a sentence; "" when
    it has one for everything. The last word is the comparison of the two: the ones before it say what it is."""
    family, lengths = experiment.family, {}
    for one in experiment.recordings:
        lengths.setdefault(one.condition, set()).add(one.length)
    others = kinds_beside(experiment)
    if others:
        return (f"This experiment holds {listed(others)}, and this page types sine drives alone, so it is shown as it was "
                f"saved.")
    first = [condition.components[0].settings for condition in experiment.conditions]
    drawn = {**(family.boxes.get("sin", {}) if family.conditions[1] else {}), "length": family.length}
    otherwise = [(_called(key, draft), "evenly" if box.scale == "linear" else "on a log scale") for key, box in drawn.items()
                 if isinstance(box, Box) and box.scale != _SCALES[key]]
    made = _experiment(_filled(draft))
    reason = next((said for said, holds in (
        ("drives a cell of its usual set with several tones at once",
         any(len(condition.components) > 1 for condition in experiment.conditions)),
        (f"gives a drive of its usual set a phase or a {_constant_in(draft)}",
         any(settings["phase"] or settings["offset"] for settings in first)),
        ("gives recordings of one kind several lengths", any(len(held) > 1 for held in lengths.values())),
        (f"records {listed(one.name for one in experiment.channels if one.offset)} shifted",
         any(one.offset for one in experiment.channels)),
        (f"draws {' '.join(next(iter(otherwise), ()))}", otherwise),
        ("holds something of its own", made is None or not _same(made, experiment))) if holds), "")
    return f"This experiment {reason}, which this page has no field for, so it is shown as it was saved." if reason else ""


def _same(made: Experiment, held: Experiment) -> bool:
    """Whether ``made`` is ``held``: what is recorded, at which interval, in which set, over which ranges; the order of
    the recordings is no part of it, and nor is what a family that draws no drive says of drives."""
    mine, theirs = made.family, held.family
    quiet = mine.conditions == theirs.conditions == (0, 0)
    return (made.channels == held.channels and made.frame_interval == held.frame_interval and mine.keep == theirs.keep
            and {one.name: one for one in made.conditions} == {one.name: one for one in held.conditions}
            and sorted(map(repr, made.recordings)) == sorted(map(repr, held.recordings))
            and (mine == theirs or (quiet and (mine.spontaneous, mine.recordings, mine.length)
                                    == (theirs.spontaneous, theirs.recordings, theirs.length))))


def constant_words(unit: str) -> str:
    """What is constant in a drive given in ``unit``: "constant force", "constant speed"; "constant part" for a unit no word
    is known for, and for "", drives of several."""
    kind = _dimension(unit)
    return f"constant {next((word for known, word in _CONSTANT.items() if kind == _dimension(known)), 'part')}"


@cache
def _dimension(unit: str) -> object:
    try:
        return dimension(unit) if unit else None
    except ValueError:                                          # a unit pint cannot read
        return None


def _constant_in(draft: ExperimentDraft) -> str:
    """The same of the drives of ``draft``, those of its usual set and its ranges."""
    return constant_words(_unit_of(draft, (*(one["entry"] for one in draft.drives), *draft.ranges.get("entries", ()))))


def _called(key: str, draft: ExperimentDraft) -> str:
    """What the range ``key`` of ``draft`` is called in a sentence."""
    return f"the {_constant_in(draft)}" if key == "offset" else _CALLED[key]


def _unit_of(draft: ExperimentDraft, entries) -> str:
    """The unit the drives ``entries`` share, those of them that the model has, or else its first; "" for drives of
    several."""
    driven = [name for name in entries if name in draft.of.drives] or list(draft.of.drives)[:1]
    return "" if drives.one_unit(draft.of.compiled, driven) or not driven else draft.of.drives[driven[0]]


# ── what PRISM proposes ──────────────────────────────────────────────────────────────────────────────────────────────
def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _above(value) -> bool:
    return _number(value) and value > 0


def _count(value) -> int:
    """``value`` where it is a count, and 0 where its field is blank or holds none."""
    return value if isinstance(value, int) and value > 0 else 0


def _written(value: float) -> float:
    """``value`` to 12 digits, as a person would write it, and not with the last ones the arithmetic leaves."""
    return float(f"{value:.12g}")


def _in_frames(length: float, interval) -> float:
    """``length`` as it stands where it is a whole number of frames, and the nearest whole number of them otherwise, one
    at the least."""
    if not _above(interval):
        return length
    frames = length / interval
    if not math.isfinite(frames) or abs(frames - round(frames)) <= experiments.FRAME_TOLERANCE * frames:
        return length
    return max(round(frames), 1) * interval


def _shortest(interval: float) -> float:
    """The shortest recording a training reads, in seconds, at frames ``interval`` apart."""
    return _written(SHORTEST_FRAMES * interval)


def _usual_lengths(draft: ExperimentDraft) -> list[float]:
    """The lengths of the usual set's recordings, each a whole number of frames; none that is blank or of no
    recording."""
    held = [draft.spontaneous] if _count(draft.spontaneous["count"]) else []
    return [_in_frames(one["length"], draft.interval) for one in (*held, *draft.drives) if _above(one["length"])]


def draws_drives(draft: ExperimentDraft) -> bool:
    """Whether the ranges of ``draft`` are of drives too: its usual set has one, or its file drew them without."""
    return bool(draft.drives) or draft.alone


def proposed_ranges(draft: ExperimentDraft) -> dict:
    """The ranges PRISM proposes from the usual set of ``draft``, each two ends, None while the usual set gives no
    number to propose them from, and the names of the drives it has. The counts are those of ``_MOST_PROPOSED``, raised
    to hold the usual set. A length goes from a tenth of the longest up to it, and no lower than a training can read nor
    any higher than the shortest; a frequency from a tenth to ten times the usual, under what the frames show; an
    amplitude from a twentieth to three times. With no drive in the usual set, only the ranges of the spontaneous
    ones."""
    count, counts = _count(draft.spontaneous["count"]), [_count(one["count"]) for one in draft.drives]
    lengths, blank = _usual_lengths(draft), (None, None)
    usual = {"spontaneous": count, "conditions": len(counts), "repeats": max(counts, default=0),
             "recordings": count + sum(counts)}
    proposed = {key: (_COUNTS[key], max(most, usual[key])) for key, most in _MOST_PROPOSED.items()}
    if lengths:
        floor = _shortest(draft.interval) if _above(draft.interval) else 0.0
        hi = max(max(lengths), floor)
        proposed["length"] = (min(max(min(_written(hi / 10), min(lengths)), floor), hi), hi)
    else:
        proposed["length"] = blank
    if draft.drives:
        tones, sizes = ([one[key] for one in draft.drives if _above(one[key])] for key in ("freq", "amp"))
        shown = _SHOWN / (2 * draft.interval) if _above(draft.interval) else math.inf
        proposed["freq"] = ((_written(min(tones) / 10), max(min(_written(10 * max(tones)), _written(shown)), max(tones)))
                            if tones else blank)
        proposed["amp"] = (_written(min(sizes) / 20), _written(3 * max(sizes))) if sizes else blank
        driven = {one["entry"] for one in draft.drives}
        proposed.update(entries=tuple(name for name in draft.of.drives if name in driven), components=(1, 2),
                        phase=FULL_CIRCLE, offset=(0.0, 0.0))
    return {key: proposed[key] for key in RANGES if key in proposed and (draft.drives or key in OF_ANY)}


def _filled(draft: ExperimentDraft) -> ExperimentDraft:
    """A copy of ``draft`` whose ranges are those that are drawn: a person's own, and PRISM's proposals for the others.
    One proposed follows from the usual set, so only a person's is judged."""
    filled = copy.deepcopy(draft)
    if draft.not_held:                                          # shown as its file has them
        return filled
    keys = RANGES if draws_drives(draft) else OF_ANY
    held = {**proposed_ranges(draft), **{key: draft.ranges[key] for key in draft.typed if key in draft.ranges}}
    filled.ranges = {key: list(held.get(key, () if key == "entries" else (None, None))) for key in keys}
    return filled


# ── the experiment a draft makes ─────────────────────────────────────────────────────────────────────────────────────
def _names(rows: list[dict]) -> list[str]:
    """The name of each drive in the file: the one it has, and one of its own for a drive just added."""
    names, taken = [], {one["name"] for one in rows if one["name"]}
    for one in rows:
        name, at = one["name"] or "tone", 2
        while not one["name"] and name in taken:
            name, at = f"tone_{at}", at + 1
        taken.add(name)
        names.append(name)
    return names


def _drawn_from(key: str, ends) -> "Box | Fixed":
    """The range a training draws the setting ``key`` from: a fixed value where the two ends are one."""
    lo, hi = (float(end) for end in ends)
    return Fixed(lo) if lo == hi else Box(lo, hi, _SCALES[key])


def _length_from(ends, usual: list[float], interval: float) -> "Box | Fixed":
    """The range of lengths, an end no further than half a frame from a length of the usual set being that length; one
    length alone is a whole number of frames."""
    lo, hi = (next((one for one in usual if abs(one - end) <= 0.5 * interval), float(end)) for end in ends)
    return Fixed(_in_frames(lo, interval)) if lo == hi else Box(lo, hi, _SCALES["length"])


def _family(filled: ExperimentDraft) -> Family:
    """The designs a training draws, of a draft whose ranges are filled and sound."""
    ranges = filled.ranges
    counts = {key: tuple(ranges[key]) if key in ranges else (1, 1) if least else (0, 0) for key, least in _COUNTS.items()}
    driven = counts["conditions"][1] > 0
    boxes = {"sin": {key: _drawn_from(key, ranges[key]) for key in experiments.SETTINGS["sin"]}} if driven else {}
    return Family(**counts, kinds={"sin": 1.0} if driven else {}, entry_points=tuple(ranges["entries"]) if driven else (),
                  boxes=boxes, length=_length_from(ranges["length"], _usual_lengths(filled), filled.interval),
                  keep={str(one["name"]).strip(): float(one["keep"]) for one in filled.variables})


def _experiment(filled: ExperimentDraft) -> Experiment | None:
    """The experiment a draft whose ranges are filled makes; None while a number it needs is blank or none of its
    kind."""
    names, interval = _names(filled.drives), filled.interval
    try:
        conditions = tuple(Condition(name, (ComponentSpec("sin", one["entry"], {
            "amp": float(one["amp"]), "freq": float(one["freq"]), "phase": 0.0, "offset": 0.0}),))
            for name, one in zip(names, filled.drives))
        rows = [(None, filled.spontaneous)] if filled.spontaneous["count"] else []
        recordings = tuple(Recording(name, _in_frames(float(one["length"]), interval))
                           for name, one in (*rows, *zip(names, filled.drives)) for _at in range(one["count"]))
        return Experiment(
            name=str(filled.name).strip(), model=filled.model, about=str(filled.about).strip(),
            frame_interval=float(interval), conditions=conditions, recordings=recordings, family=_family(filled),
            channels=tuple(Channel(str(one["name"]).strip(), str(one["expr"]).strip(), one["scale"], 0.0,
                                   float(one["noise"] or 0.0)) for one in filled.variables))
    except (TypeError, KeyError, ZeroDivisionError, OverflowError):
        return None


# ── the judgement ────────────────────────────────────────────────────────────────────────────────────────────────────
def _said(number: float) -> str:
    return f"{number:,}" if isinstance(number, int) else f"{number:g}"


def _error(sentence: str, part: str | None, row=None) -> Line:
    if part == "name":
        return Line("err", sentence, field="experiment_name", row=row, part=part)
    return Line("err", sentence, field="experiment", row=row, part=part)


def _judge_what_is_recorded(draft: ExperimentDraft) -> list[Line]:
    lines, seen = [], set()
    if not draft.variables:
        lines.append(_error("Nothing is recorded yet. Add a variable.", "variables"))
    for at, one in enumerate(draft.variables):
        name, expr = str(one["name"] or "").strip(), str(one["expr"] or "").strip()
        if not name:
            lines.append(_error("Give this variable a name.", "variable", at))
        elif not _A_NAME.fullmatch(name):
            lines.append(_error(f"{name} cannot be a name: a name is a letter, then letters, digits and _.", "variable", at))
        elif name in seen:
            lines.append(_error(f"{name} is recorded above already. Give this one another name.", "variable", at))
        seen.add(name)
        if not expr:
            lines.append(_error(f"Say what {name or 'it'} is: one of the model's variables, or an expression of them.",
                                "expr", at))
        else:
            why = set_models.cannot_record(expr, draft.model, draft.of.compiled)
            if why:
                lines.append(_error(why, "expr", at))
        why = (f"Choose what {name or 'it'} is shown in: a scale of the model, or no unit." if one["scale"] == "" else
               set_models.cannot_show(name or "it", one["scale"], draft.model, draft.of.compiled, draft.of.ranged))
        if why:
            lines.append(_error(why, "scale", at))
        if one["noise"] is not None and not (_number(one["noise"]) and one["noise"] >= 0):
            lines.append(_error("The noise is a standard deviation: 0 or more.", "noise", at))
    return lines


def _judge_usual(draft: ExperimentDraft) -> list[Line]:
    lines, interval = [], draft.interval if _above(draft.interval) else None
    alone = draft.spontaneous
    if not isinstance(alone["count"], int) or alone["count"] < 0:
        lines.append(_error("Type how many recordings of a cell you make without a drive, 0 for none.", "count",
                            "spontaneous"))
    elif not alone["count"] and not draft.drives:
        lines.append(_error("Your usual set has no recording yet: type how many are spontaneous, or add a drive.", "usual"))
    elif alone["count"] > MOST:
        lines.append(_error(f"A set has {MOST:,} recordings at the most.", "count", "spontaneous"))
    counts = [_count(one["count"]) for one in (alone, *draft.drives)]
    if max(counts) <= MOST < sum(counts):
        lines.append(_error(f"A set has {MOST:,} recordings at the most, and your usual set has {sum(counts):,}.", "usual"))
    if _count(alone["count"]):
        lines += _judge_length(alone["length"], interval, "spontaneous")
    units = dict(draft.of.drives)
    first = next((one["entry"] for one in draft.drives if one["entry"] in units), None)
    for at, one in enumerate(draft.drives):
        entry = one["entry"]
        if entry not in units:
            lines.append(_error(f"{draft.model} has no drive {entry}." if entry else "Choose which drive this is.", "entry",
                                at))
        else:
            mixed = drives.one_unit(draft.of.compiled, (first, entry))
            if mixed:
                lines.append(_error(mixed, "entry", at))
        if not _above(one["freq"]):
            lines.append(_error("Type the drive's frequency, above 0 Hz.", "freq", at))
        elif interval and not one["freq"] < _written(0.5 / interval):
            lines.append(_error(_too_fast(interval), "freq", at))
        if not _above(one["amp"]):
            lines.append(_error("Type the drive's amplitude, above 0.", "amp", at))
        if not _count(one["count"]):
            lines.append(_error("Type how many recordings you make with this drive, 1 or more.", "count", at))
        elif one["count"] > MOST:
            lines.append(_error(f"A set has {MOST:,} recordings at the most.", "count", at))
        lines += _judge_length(one["length"], interval, at)
    return lines


def _too_fast(interval: float) -> str:
    return (f"Frames {frame_steps.in_ms(interval)} apart show frequencies under {0.5 / interval:g} Hz, half their rate: type "
            f"one that is under {0.5 / interval:g} Hz, or a shorter frame interval.")


def _too_long(length: float, interval: float) -> str:
    """Why no training takes recordings of ``length`` seconds at frames ``interval`` apart: the simulator, asked here,
    counts a recording's fine steps, and refuses one of too many. It takes one step a frame at the model's longest time
    scale alone, and two or more at every shorter one, so a recording of too many at two leaves a training none to draw. ""
    for one it takes."""
    from core.SBI import clock
    from core.Solvers import fused
    frames = length / interval
    if math.isfinite(frames):
        try:
            fused.refuse_past_the_guard(clock.frame_clock(interval, 1.0, max(round(frames), 1), interval, 0,
                                                          stride=FEWEST_STEPS))
            return ""
        except Refusal:
            pass
    most = fused.MAX_FINE_STEPS // FEWEST_STEPS
    return (f"At {frame_steps.in_ms(interval)} a frame, a training simulates recordings of {most:,} frames at the most, "
            f"{_down(most * interval)} s, and this is {length:g} s. Type a shorter one, or a longer frame interval.")


def _down(number: float) -> str:
    """``number``, above 0, in three figures and no larger than it is."""
    figure = 10.0 ** (math.floor(math.log10(number)) - 2) if number > 0 else 0.0
    return f"{math.floor(number / figure) * figure:g}" if figure else "0"


def _judge_length(length, interval, row) -> list[Line]:
    if not _above(length):
        return [_error("Type how long each recording is, in seconds.", "length", row)]
    if not interval:
        return []
    long = _too_long(length, interval)
    if long:
        return [_error(long, "length", row)]
    if round(length / interval) < SHORTEST_FRAMES:
        return [_error(f"A training reads recordings of {SHORTEST_FRAMES} frames or more, {_shortest(interval):g} s at "
                       f"{frame_steps.in_ms(interval)} a frame, and this is {length:g} s.", "length", row)]
    return []


def _judge_range(filled: ExperimentDraft, key: str) -> str:
    """What is wrong with the range ``key`` itself, whatever the usual set is; "" when nothing is."""
    lo, hi = filled.ranges[key]
    interval = filled.interval if _above(filled.interval) else None
    if not (_number(lo) and _number(hi)):
        return f"Type both ends of the range of {_called(key, filled).removeprefix('the ')}."
    if key in _COUNTS:
        least = _COUNTS[key]
        if not (isinstance(lo, int) and isinstance(hi, int)) or lo < least:
            return f"A count goes from {least} up: this one starts at {_said(lo)}."
        if hi > MOST:
            return f"A set has {MOST:,} of them at the most."
    elif _SCALES[key] == "log" and lo <= 0:
        return f"The lower end must be above 0, and it is {_said(lo)}."
    if lo > hi:
        return f"The range must go up, and it is {_said(lo)} to {_said(hi)}."
    if key == "recordings" and hi < 1:
        return "A set has one recording at the least."
    if key == "length" and interval:
        long = _too_long(hi, interval)
        if long:
            return long
        if math.ceil(lo / interval * (1 - experiments.FRAME_TOLERANCE)) < SHORTEST_FRAMES:
            return (f"A training reads recordings of {SHORTEST_FRAMES} frames or more: at {frame_steps.in_ms(interval)} a frame "
                    f"the lower end is {_shortest(interval):g} s at the least.")
    if key == "freq" and interval and not hi < _written(0.5 / interval):
        return _too_fast(interval)
    return ""


def _outside(filled: ExperimentDraft, key: str) -> str:
    """What of the usual set lies outside the range ``key``, a sound one, in words; "" when nothing does. What is blank
    or wrong in the usual set is said in its own row, and nothing of it here."""
    lo, hi = filled.ranges[key]
    count, driven = _count(filled.spontaneous["count"]), filled.drives
    if key in ("freq", "amp"):
        unit = "Hz" if key == "freq" else filled.of.drives.get(driven[0]["entry"], "") if driven else ""
        held = [(one[key], f"a drive of {_said(one[key])} {unit}") for one in driven if _above(one[key])]
    elif key == "length":
        interval = filled.interval if _above(filled.interval) else 0.0
        held = [(one, f"recordings of {one:g} s") for one in _usual_lengths(filled)]
        lo, hi = lo - 0.5 * interval, hi + 0.5 * interval
    elif key == "phase":
        held = [(0.0, "drives of phase 0")] if driven else []
    elif key == "offset":
        held = [(0.0, f"drives with no {_constant_in(filled)}")] if driven else []
    elif key == "components":
        held = [(1, "drives of one tone")] if driven else []
    elif key == "repeats":
        held = [(_count(one["count"]), counted(one["count"], "recording") + " of a drive") for one in driven
                if _count(one["count"])]
    else:
        number = {"spontaneous": count, "conditions": len(driven),
                  "recordings": count + sum(_count(one["count"]) for one in driven)}[key]
        words = {"spontaneous": "spontaneous recording", "conditions": "drive", "recordings": "recording"}[key]
        held = [(number, counted(number, words) + (" in all" if key == "recordings" else ""))]
    left = next((words for value, words in held if not lo <= value <= hi), "")
    if not left:
        return ""
    ends = filled.ranges[key]
    unit = filled.of.drives.get(driven[0]["entry"], "") if driven and key in ("amp", "offset") else _UNITS.get(key, "")
    return (f"Your usual set has {left}, outside this range, {_said(ends[0])} to {_said(ends[1])}{f' {unit}' if unit else ''}. "
            f"Widen the range, or change your usual set.")


def _judge_entries(filled: ExperimentDraft) -> str:
    if not filled.ranges["entries"] and not filled.drives and filled.ranges["conditions"][1] == 0:
        return ""                                               # no drive is drawn, so none is named
    names, usual = filled.ranges["entries"], [one["entry"] for one in filled.drives if one["entry"] in filled.of.drives]
    unknown = [name for name in names if name not in filled.of.drives]
    if unknown:
        return f"{filled.model} has no drive {listed(unknown)}."
    if not names and not filled.of.drives:
        return f"{filled.model} has no drive any more: type 0 to 0 under Different drives."
    if not names:
        return "Tick the drives a set may have, one at the least."
    missing = [name for name in dict.fromkeys(usual) if name not in names]
    if missing:
        return f"Your usual set drives {listed(missing)}, which is not ticked here."
    if drives.one_unit(filled.of.compiled, usual):              # said in the usual set's own row
        return ""
    return drives.one_unit(filled.of.compiled, (*usual, *names))


def _judge_keep(draft: ExperimentDraft) -> list[Line]:
    lines = [_error(f"The share of the sets that record {str(one['name']).strip() or 'it'} is above 0 and 1 at the most.",
                    "keep", at) for at, one in enumerate(draft.variables)
             if not (_above(one["keep"]) and one["keep"] <= 1)]
    if draft.variables and not lines and all(one["keep"] < 1 for one in draft.variables):
        lines.append(_error("One variable at the least is recorded in every set: give it 1.", "keep", 0))
    return lines


def _judge_name(draft: ExperimentDraft, changed: bool) -> list[Line]:
    """What is wrong with the name a save would give the experiment, or with the file it would write over."""
    name = str(draft.name or "").strip()
    if same_one(draft):
        if not changed:
            return []
        why = _file_otherwise(draft)
        if not why and not draft.opened.own:
            why = (f"{draft.original}.json holds more than PRISM writes, or holds it in another order, so a person wrote or "
                   f"changed it, and PRISM does not write over a person's file. Save yours under another name.")
        return [_error(why, "name")] if why else []
    if not name:
        return [_error("The experiment has no name yet.", "name")]
    if name.lower() in check_sets.NAMES:
        return [_error(f"PRISM gives the name {name} to a set it checks a training on: give the experiment another name.",
                       "name")]
    if len(name) > _NAME_MOST:
        return [_error(f"The name may have {_NAME_MOST} characters at the most, and it has {len(name)}.", "name")]
    if not _can_name_a_file(name):
        return [_error(f"{name!r} cannot name an experiment: a name starts with a letter or a digit, holds letters, digits, "
                       f"points, - and _ alone, with no space, ends with no point, and is none of the names Windows keeps for "
                       f"its devices.", "name")]
    folder = config.experiments_folder(draft.model)
    taken = next((stem for stem in experiments_of(draft.model) if stem.casefold() == name.casefold()), None)
    if taken or (folder / f"{name}.json").exists():
        return [_error(f"{draft.model} has an experiment {taken or name} already. Give this one another name, or open that "
                       f"one.", "name")]
    return []


def copy_trouble(draft: ExperimentDraft, name: str) -> str:
    """Why ``draft`` cannot be saved as a copy named ``name``; "" when it can."""
    return next((line.sentence for line in _judge_name(replace(draft, name=name, original=None), True)), "")


def _can_name_a_file(name: str) -> bool:
    """Whether ``name`` can be an experiment's: one a plan can name too, so without a space, and none of the names
    Windows keeps, which the name of a model's ranges may not be either."""
    try:
        return bool(_NAME.fullmatch(name) and model_store.ranges_name(name))
    except Refusal:
        return False


def same_one(draft: ExperimentDraft) -> bool:
    """Whether a save of ``draft`` would write the experiment it was opened from, not a new one or a copy: one name in
    other capitals is one file on Windows. One opened to be a copy is one while its name is typed through that one's."""
    return (draft.original is not None and not draft.copied
            and str(draft.name or "").strip().casefold() == draft.original.casefold())


def _file_otherwise(draft: ExperimentDraft) -> str:
    """Why the file the draft was opened from is not the one a save can write over; "" when it is what it was."""
    path = config.experiments_folder(draft.model) / f"{draft.original}.json"
    try:
        how = "" if _digest(path.read_bytes()) == draft.opened.digest else "has changed"
    except FileNotFoundError:
        how = "is gone"
    except OSError:
        return f"{path.name} cannot be read now, so nothing is saved. Another program may hold it open."
    return f"{path.name} {how} since it was opened here, so nothing is saved. Go back and open it again." if how else ""


def _stays(draft: ExperimentDraft) -> tuple[str, bool]:
    """Why the experiment stays as it is, and whether it can be saved as a copy then; "" for one that may change."""
    if draft.not_held:
        return draft.not_held, False
    if not same_one(draft):
        return "", False
    if draft.used:
        return _used_words(draft), True
    if draft.original.lower() in check_sets.NAMES:
        return f"PRISM gives the name {draft.original} to a set it checks a training on, so this one stays as it is.", True
    return "", False


def _used_words(draft: ExperimentDraft) -> str:
    """That records hold the experiment, naming the newest; or, where every one of them is known by its ranges alone, that
    it is the ranges that are the same."""
    very = tuple(use for use in draft.used if not use.by_ranges)
    if very:
        return used_sentence(replace(draft, used=very))
    newest, *others = draft.used
    more = f" and {counted(len(others), 'other record')}" if others else ""
    return (f"The ranges are those of the {'average' if newest.average else 'kept training'} '{newest.label}'{more}. "
            f"{'None of those records says' if others else 'Its record does not say'} which experiment they came from, so this "
            f"one stays as it is.")


def _will_stay(draft: ExperimentDraft, made: Experiment) -> list[Line]:
    """That ``made``, a copy of the experiment ``draft`` was opened from, stays as it is from its save on, for its ranges are
    those of a record that says no more of its experiment; none where they are not."""
    held = [use for use in draft.used if use.by_ranges]
    if not held or not records.same_ranges(made, draft.opened.experiment):
        return []
    newest, *others = held
    more = f" and {counted(len(others), 'other record')}" if others else ""
    until = ("each of them is finished or deleted" if others else
             "that average is deleted" if newest.average else "that training is finished or deleted")
    return [Line("warn", f"The ranges are those of the {'average' if newest.average else 'kept training'} '{newest.label}'"
                         f"{more}, so once saved this one stays as it is, until {until}.")]


def has_changed(draft: ExperimentDraft) -> bool:
    """Whether ``draft`` holds something typed or chosen since it was opened, saved or begun. A drive just added, whose
    frequency and amplitude are blank, is nothing typed, nor is a number typed as it stood."""
    return draft.as_opened is None or _outline(draft) != _outline(draft.as_opened)


def _outline(draft: ExperimentDraft) -> tuple:
    held = copy.copy(draft)
    held.drives = [one for one in draft.drives if one["freq"] is not None or one["amp"] is not None]
    texts = [tuple(str(one[key] or "").strip() for key in ("name", "expr")) for one in held.variables]
    numbers = [(one["scale"], one["noise"] or 0.0, one["keep"]) for one in held.variables]
    return (str(held.name or "").strip(), str(held.about or "").strip(), held.interval, texts, numbers, held.spontaneous,
            held.drives, _filled(held).ranges)


# Where a problem the file's reader names stands on the form, by its place in the file.
_PLACES = ((re.compile(r"channels\[(\d+)\]\.(\w+)"), {"name": "variable", "expr": "expr", "scale": "scale",
                                                      "noise": "noise"}),
           (re.compile(r"conditions\[(\d+)\]\.components\[0\]\.(\w+)"), {"entry_point": "entry", "freq": "freq",
                                                                        "amp": "amp"}))


def _placed(problem, filled: ExperimentDraft) -> Line:
    """A problem the reader of the file has with the experiment made here, which nothing before it found, as an error of
    its row, without the place in the file it opens with."""
    where = problem.where or ""
    said = problem.message.removeprefix(f"{where}: ")
    said = said[:1].upper() + said[1:]
    for pattern, parts in _PLACES:
        found = pattern.match(where)
        if found and found[2] in parts:
            return _error(said, parts[found[2]], int(found[1]))
    key = where.removeprefix("family.").removeprefix("boxes.sin.").split(".")[0]
    return _error(said, {"entry_points": "entries"}.get(key, key) if key in (*filled.ranges, "entry_points") else "usual")


def _attention(filled: ExperimentDraft, stays: str = "") -> list[Line]:
    """What a person should know before a save, though nothing stops it; of one that ``stays`` as it is, whose noise
    nobody can type, without asking for it."""
    lines = []
    quiet = [str(one["name"]).strip() for one in filled.variables if not one["noise"]]
    if quiet:
        lines.append(Line("warn", f"No noise of the instrument is typed for {listed(quiet)}, so the training's recordings are "
                                  f"cleaner than yours." + ("" if stays else " Type its standard deviation, measured on "
                                                            "something that does not move.")))
    if filled.of.longest and _above(filled.interval):
        for said in (frame_steps.too_slow(filled.of.longest, filled.interval),
                     frame_steps.coarse_step(filled.interval, filled.of.longest)):
            if said:
                lines.append(Line("warn", said))
    return lines


def read_experiment_draft(draft: ExperimentDraft) -> Reading:
    """``draft`` read and judged, with the sets of recordings to show beside it. Nothing is written, and ``draft`` is
    not changed."""
    reading = _judge(draft)
    shown = reading.experiment if reading.experiment is not None else _to_show(draft, reading)
    if shown is None:
        return reading
    try:
        return replace(reading, drawn=sets_it_might_draw(shown, draft.seed),
                       checked=tuple((name, check_sets.made(name, shown)) for name in check_sets.NAMES))
    except (Refusal, ValueError) as error:                      # ranges no set of recordings lies in
        log.info("No set can be shown for the ranges of an experiment being typed: %s", error)
        return replace(reading, drawn=(), checked=())


def _to_show(draft: ExperimentDraft, reading: Reading) -> Experiment | None:
    """The experiment ``draft`` makes though something of it is wrong, for its sets to be shown: None unless its ranges
    themselves, its interval and what it records are sound, and for a usual set of more recordings than a set may have,
    each of which would be made here."""
    filled = reading.filled
    if (_judge_what_is_recorded(draft) or _judge_keep(draft) or not _above(draft.interval)
            or sum(_count(one["count"]) for one in (filled.spontaneous, *filled.drives)) > MOST
            or any(_judge_range(filled, key) for key in filled.ranges if key != "entries")
            or not filled.ranges.get("entries", True)):
        return None
    return _experiment(filled)


def _judge(draft: ExperimentDraft) -> Reading:
    """``read_experiment_draft`` without the sets it shows."""
    filled, (stays, can_copy), changed = _filled(draft), _stays(draft), has_changed(draft)
    unit = _unit_of(draft, (*(one["entry"] for one in draft.drives), *filled.ranges.get("entries", ())))
    notes = [Line("info", "A posterior trained for this experiment reads any set inside these ranges, and no other. Wider "
                          "ranges make a training more general and a little less sharp.")]
    if stays:                                                   # what it holds is its file's, and nothing is judged of it
        held = draft.opened.experiment
        return Reading(_ordered([*_attention(filled, stays), *notes]), filled, experiment=held, unit=unit, stays=stays,
                       can_copy=can_copy)
    lines = _judge_name(draft, changed)
    if not Path(config.model_file(draft.model)).is_file():
        lines.append(_error(f"The model {draft.model} is no longer in PRISM, so nothing can be saved: import it again, under "
                            f"Your own models. What is typed here stays.", "name"))
    if not _above(draft.interval):
        lines.append(_error("Type the time between two frames, above 0 ms.", "interval"))
    lines += [*_judge_what_is_recorded(draft), *_judge_usual(draft)]
    for key in (key for key in filled.ranges if key in draft.typed):
        said = _judge_entries(filled) if key == "entries" else _judge_range(filled, key) or _outside(filled, key)
        if said:
            lines.append(_error(said, key))
    lines += _judge_keep(draft)
    content = [line for line in lines if line.part != "name"]
    experiment = None if content else _experiment(filled)
    if experiment is None and not content:
        lines.append(_error("Something typed here is no number.", "usual"))
    elif experiment is not None:
        try:
            # the name is the file's and no part of its text
            text = experiments.experiment_text(experiment)
            notes.append(Line("ok", "Your usual set lies inside the ranges."))
            if draft.used and not same_one(draft) and text == experiments.experiment_text(draft.opened.experiment):
                lines.append(_error(f"Nothing in this copy differs from {draft.original} yet, so once saved it would stay as "
                                    f"it is too. Change something in it first.", None))
            elif not same_one(draft):
                lines += _will_stay(draft, experiment)
        except experiments.ExperimentRefusal as refused:
            lines += [_placed(problem, filled) for problem in refused.problems]
            experiment = None
    lines += _attention(filled)
    if experiment is not None and not any(line.kind == "err" for line in lines):
        notes.append(_what_is_written(draft, changed))
    return Reading(_ordered([*lines, *notes]), filled, experiment=experiment, unit=unit)


def _ordered(lines: list[Line]) -> tuple[Line, ...]:
    """The lines as they stand: the errors, then what asks for attention, then the rest, each in its order."""
    return tuple(line for kind in ("err", "warn", "info", "ok") for line in lines if line.kind == kind)


def _what_is_written(draft: ExperimentDraft, changed: bool) -> Line:
    name = str(draft.name).strip()
    if same_one(draft):
        return Line("ok", f"A save writes experiments/{draft.original}.json again." if changed else _NOTHING, of_save=True)
    copied = "" if draft.original is None else f", a copy of {draft.original}. {draft.original} stays as it is"
    return Line("ok", f"A save writes experiments/{name}.json{copied}.", of_save=True)


# ── the sets beside the ranges ───────────────────────────────────────────────────────────────────────────────────────
def sets_it_might_draw(experiment: Experiment, seed: int) -> tuple[Experiment, ...]:
    """``SETS_SHOWN`` sets of recordings drawn from the ranges of ``experiment`` as a training draws its own, by the
    training's own code (core/SBI/design_draws.py), at ``seed``: each an experiment that records what the set does. A
    ValueError for ranges no set lies in."""
    import torch
    from core.SBI import design_draws
    family, interval = experiment.family, experiment.frame_interval
    designs = design_draws.draw_designs(family, SETS_SHOWN, torch.Generator().manual_seed(int(seed)),
                                        design_draws.length_grid(family.length, interval))
    sets = []
    for row in range(SETS_SHOWN):
        conditions, recordings = {}, []
        for slot in range(designs.present.shape[1]):
            if not bool(designs.present[row, slot]):
                continue
            at = int(designs.condition[row, slot])
            if at >= 0 and at not in conditions:
                conditions[at] = Condition(f"drive_{at + 1}", tuple(
                    ComponentSpec(one.kind, one.entry, dict(one.settings), int(one.sign))
                    for one in designs.components(row, slot)))
            recordings.append(Recording(conditions[at].name if at >= 0 else None,
                                        int(designs.frames[row, slot]) * interval))
        kept = [name for name, held in zip(designs.variables, designs.kept[row].tolist()) if held]
        sets.append(replace(experiment, conditions=tuple(conditions.values()), recordings=tuple(recordings),
                            channels=tuple(one for one in experiment.channels if one.name in kept)))
    return tuple(sets)


def _short(number: float) -> str:
    """A number of a set in two figures, and one of three or more digits whole."""
    return f"{number:,.0f}" if abs(number) >= 100 else f"{number:.2g}"


def _under(components, unit: str, entries: bool) -> str:
    """What drives a recording, in words: "at 41 Hz, 8.1e-13 N", "at 41 and 118 Hz together"."""
    others = [one for one in components if one.kind != "sin"]
    if others:
        kinds = listed(dict.fromkeys(_KINDS.get(one.kind, one.kind) for one in others))
        return f"under {kinds}" + (" and tones" if len(others) < len(components) else "")
    tones = listed(_short(one.settings["freq"]) for one in sorted(components, key=lambda one: one.settings["freq"]))
    on = f" on {listed(dict.fromkeys(one.entry_point for one in components))}" if entries else ""
    if len(components) > 1:
        return f"at {tones} Hz together{on}"
    return f"at {tones} Hz, {_short(components[0].settings['amp'])} {unit}".rstrip() + on


def drawn_words(one: Experiment, unit: str, variables: int = 1) -> str:
    """The set ``one`` of an experiment of ``variables`` variables, in words: its spontaneous recordings, what drives
    the others, their length, and what it records where another set may record something else. Its drives' amplitudes
    are in ``unit``."""
    lengths = [held.length for held in one.recordings]
    alone, total = sum(held.condition is None for held in one.recordings), len(lengths)
    counts = [sum(held.condition == condition.name for held in one.recordings) for condition in one.conditions]
    several = len(one.family.entry_points) > 1
    said = f"{alone} spontaneous" if alone else ""
    if len(counts) == 1:
        under = _under(one.conditions[0].components, unit, several)
        said = f"{said}, then {counts[0]} {under}" if alone else f"{counts[0]} driven {under}"
    elif counts:
        each = f"{min(counts)}" if min(counts) == max(counts) else f"{min(counts)} to {max(counts)}"
        said += f"{', then ' if alone else ''}{len(counts)} drives of {each} recording{'' if each == '1' else 's'} each, " \
                f"{total} in all"
    usual = _short(sum(lengths) / total)
    long = f"{usual} s" if total == 1 else f"{usual} s each" + (
        "" if max(lengths) - min(lengths) < 0.01 * max(lengths) else " on average")
    names = [channel.name for channel in one.channels]
    recorded = "" if variables < 2 else f" Records {listed(names)}{' alone' if len(names) == 1 else ''}."
    return f"{said}. {long}.{recorded}"


def checked_words(name: str, one: Experiment) -> tuple[str, str]:
    """What the set ``name``, one of ``check_sets.NAMES``, made for an experiment is, in words: which of the three it
    is, by the name the checks have for it, and what ``one`` holds. Where the ranges hold no two spontaneous recordings, the
    set of that name is the nearest to them, and that is said."""
    alone, total = sum(held.condition is None for held in one.recordings), len(one.recordings)
    lengths = [held.length for held in one.recordings]
    long = f"{min(lengths):g} s" if min(lengths) == max(lengths) else f"{min(lengths):g} to {max(lengths):g} s"
    called = {"bench": "Your usual set", "largest": "The largest set"}.get(name, "Two spontaneous recordings")
    nearest = "" if name in ("bench", "largest") or alone == total == 2 else "the nearest to them: "
    if alone == total:
        return called, f"{nearest}{total} of {long}"
    if name == "largest" or len(one.conditions) > 3:
        return called, f"{counted(total, 'recording')}, {counted(len(one.conditions), 'drive')}"
    said = [f"{alone} spontaneous"] if alone else []
    for condition in one.conditions:
        tones = [part.settings["freq"] for part in condition.components if part.kind == "sin"]
        under = (f"at {listed(f'{tone:g}' for tone in tones)} Hz" if len(tones) == len(condition.components) else
                 _under(condition.components, "", False))
        said.append(f"{sum(held.condition == condition.name for held in one.recordings)} {under}")
    return called, nearest + ", ".join(said)


# ── the save ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def units_changed(draft: ExperimentDraft, now: OfModel) -> str:
    """That a drive or a scale ``draft`` uses is given, in its model as it is ``now``, in another unit than when its numbers
    were typed, and which: a number saved then would mean another one. "" where none is, and for a draft of which a save
    writes nothing."""
    if same_one(draft) and not has_changed(draft):
        return ""
    ranges = _filled(draft).ranges
    driven = {one["entry"] for one in draft.drives} | set(ranges.get("entries", ()))
    shown = {one["scale"] for one in draft.variables}
    changed = [f"{name} from {was or 'no unit'} to {held[name] or 'no unit'}"
               for units, held, uses in ((draft.of.drives, now.drives, driven), (draft.of.scales, now.scales, shown))
               for name, was in units.items()
               if name in uses and name in held and not model_store.one_unit(was, held[name])]
    return (f"The units of {draft.model} have changed since this was typed: {listed(changed)}. Nothing was saved, and your "
            f"numbers stand as you typed them. Look at them in the units they are in now, then save again.") if changed else ""


def save_experiment_draft(draft: ExperimentDraft) -> str:
    """Save ``draft`` as one file of its model's folder of experiments, and return its name. It is read as it stands
    now, its model's files and its records with it, since a training may have ended while the draft was open, and
    refused as a ``Refusal``: for the first error, under the name or the experiment, for an experiment that stays as it is,
    and where the model gives what was typed in other units now (``units_changed``). Nothing is written where nothing was
    typed, and nothing is changed by a save that is refused or fails."""
    now = of_model(draft.model)
    units = units_changed(draft, now)
    if units:
        raise Refusal(units, field="experiment")
    draft = replace(draft, of=now)
    if draft.original is not None:
        draft.used = tuple(records.records_of_experiment(draft.model, draft.opened.experiment))
    changed, reading = has_changed(draft), _judge(draft)
    if same_one(draft) and not changed:
        return draft.original
    if reading.stays:
        raise Refusal(f"{reading.stays}{' Save a copy to change it.' if reading.can_copy else ''}", field="experiment")
    stops = next((line for line in reading.lines if line.kind == "err"), None)
    if stops is not None:
        raise Refusal(stops.sentence, field=stops.field)
    name = draft.original if same_one(draft) else reading.experiment.name
    path = Path(config.experiments_folder(draft.model)) / f"{name}.json"
    model_store.write_all([(path, experiments.experiment_text(replace(reading.experiment, name=name)))],
                          config.model_folder(draft.model))
    return name
