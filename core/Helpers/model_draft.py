"""A model as the builder's page holds it while it is typed: opened from its files, read, judged, and saved.

    draft = open_draft(name)          a model's own files, as the page's fields; Draft() for a new model
    reading = read_draft(draft)       what the equations hold, what is wrong, and what a save would write
    save_draft(draft)                 the save, refused for whatever the reading calls an error

THE DRAFT holds a model as a person types it, half typed or wrong: texts as they stand, a number None while its field is
blank, a parameter that left the equations with the numbers it had. No window is needed to read or to save one, and a
reading changes nothing of the draft it is handed, so a page may hand a copy to a thread of its own.

THE NUMBERS are in the model's units, a length, a time and a force and whatever else its units file names. A scale keeps
the unit the model file gives it while its numbers are the ones that file gives, and takes the model's units otherwise. An
experiment's are bare numbers too, an amplitude in its drive's unit and a noise or an offset in its scale's: where other
units would make them say something else, they are held in place as a bounds file's are, and no copy takes them.

THE SCALES OF THE RANGES AND THE MODEL FILE'S are two sets. The bounds file and the cell give the scales whose limits the
page shows. The model file keeps the entry of every scale the equations declare, one these ranges do not give among them,
and gives none beside another that is worked out from it (``_scales_of``).

WHAT A SAVE MAY DO. It makes a new model, writes one that was opened, or, under a changed name, makes a copy, with the
experiments the copy can record and the cell of its ranges, as it is where a person wrote it. Of a model that a record
in Records was made with it writes one thing, a bounds file of a new name: every other file of such a model stays byte
for byte. It is refused once the model's file, or that of the ranges shown, is not the one that was opened, and for a file
that holds what the page has no field for, which a save would drop. Where nothing was typed since a model was opened or
saved, a file of its own that PRISM may not write over is no error: there is nothing to write.

NOTHING IS LOST UNSAID. A reading names each number a save would leave out of a file, each file that no longer fits the
equations, and each range that is still the one PRISM proposed.

The equations are a person's text. They reach the model's reader (``core.Models.user_model``) and nothing else.
"""
from __future__ import annotations

import copy
import hashlib
import keyword
import logging
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

from core import config, drives, experiments, plans
from core.artifacts import used as records
from core.Helpers import file_manager, input_files, model_import, model_store, units as unit_rules
from core.Helpers.model_import import counted, listed
from core.Models import user_model
from core.Models.user_model import ModelParseError
from core.SBI import frame_steps, set_models
from core.refusals import Refusal

log = logging.getLogger(__name__)

#: The constants an expression may name without typing them, each with its value and its unit.
KNOWN_CONSTANTS = {"k_B": {"value": 1.380649e-23, "unit": "J/K"}}
#: The units a new model starts with: a length, a time and a force.
FIRST_UNITS = ("nm", "ms", "pN")
#: What a drive's own scale is called until another name is typed.
FIRST_DRIVE_SCALE = "f_scale"
#: The unit an input of a drive's scale has until another is given.
FIRST_INPUT_UNIT = unit_rules.KELVIN
#: The trial every model is run for before it is saved: its steps, and the seed of its starts and of its noise.
TRIAL_STEPS, TRIAL_SEED = 100, 0

# What a new scale's value is proposed as: for the two every model has, a length and a time a small model runs at with
# every parameter at its proposal; for a temperature, one a cell can have; and 1 of the unit of any other.
_FIRST_SCALES = {"x_scale": (10.0, "nm"), "t_scale": (10.0, "ms")}
_FIRST_TEMPERATURE = 300.0
# The scales every model has, with what each is.
_OWN_SCALES = {"x_scale": "the model's length scale", "t_scale": "the model's time scale"}
# What each of a model's three units is one of, with the unit whose kind it is.
_KINDS = (("length", "m"), ("time", "s"), ("force", "N"))
_LIMITS = ("lo", "hi")
_NUMBERS = ("value", "lo", "hi")
# Why a number shown is not one a person gave: PRISM's own proposal, the middle of a range whose file gives no value, and
# the model file's own range, where the bounds file gives none.
_NEW, _MIDDLE, _OWN = "new", "middle", "own"


@dataclass(frozen=True)
class Opened:
    """The files a draft was opened from, as they were read: the model file's ``doc`` and the ``digest`` of its bytes;
    the name of the bounds file, ``ranges``, the names it gives limits for, ``names``, those of them that are a drive's
    scale and stand in place of what it is worked out from, ``itself``, why it could not be read, ``trouble``, and the
    digest of its bytes, ``ranges_digest``, "" for no such file; and the units file's ``words``, none where there is no
    such file."""
    doc: dict
    digest: str
    ranges: str
    names: tuple = ()
    itself: tuple = ()
    trouble: str = ""
    words: tuple = ()
    ranges_digest: str = ""


@dataclass
class Draft:
    """A model as a page holds it. ``variables``, ``intermediates`` and ``entry_points`` are rows in the shapes the model
    file has, a row's texts as typed; ``constants`` are those typed by hand, each with its value and unit; ``params``
    and ``scales`` give each name its value and its two limits, None for a blank, and a parameter its ``box``, how the
    training reads it. ``units`` are the model's length, time and force, "" for one it has not; ``more_units`` whatever
    else its units file names. ``ranges`` is the name its bounds file and its cell are saved under, and ``drives`` the
    limits of the drives that bounds file gives.

    ``original`` is the model it was opened from, None for a new one, and ``opened`` its files; ``used`` are the records
    made with that model, the newest first; and ``not_shown`` the parts of its file that no field here can hold.
    ``proposed`` tells the numbers PRISM gave: each by ("params" or "scales", its name), with why, the numbers and their
    unit. ``typed`` are the numbers a person typed, each by ("params" or "scales", its name, "value", "lo" or "hi")
    (``note_typed``): whether a number is theirs is never told from the number. ``as_opened`` is the draft as it stood
    when it was opened, saved or begun (``begun``), which ``has_changed`` tells what was typed since by."""
    name: str = ""
    variables: list = field(default_factory=list)
    intermediates: list = field(default_factory=list)
    entry_points: list = field(default_factory=list)
    constants: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    scales: dict = field(default_factory=dict)
    units: tuple = FIRST_UNITS
    more_units: tuple = ()
    ranges: str = "default"
    drives: dict = field(default_factory=dict)
    original: str | None = None
    opened: Opened | None = field(default=None, compare=False)
    used: tuple = field(default=(), compare=False)
    not_shown: tuple = field(default=(), compare=False)
    proposed: dict = field(default_factory=dict, compare=False)
    typed: set = field(default_factory=set, compare=False)
    as_opened: "Draft | None" = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Line:
    """One thing said before a save: ``kind`` "err", which keeps the model from being saved, "warn" or "ok"; the
    ``sentence``; and for an error the ``field`` it is under, a refusal's, and the ``row`` it stands with: the place of a
    variable, a named expression or a drive, the name of a constant, a parameter or a scale, None for no one row. ``part``
    is which of its row's fields it is about where ``field`` does not tell: "name" or "noise" of a variable whose equation
    is not at fault, "value", "lo" or "hi" of a scale. ``of_save`` marks one that says what a save does, which a page where
    nothing can be saved leaves out."""
    kind: str
    sentence: str
    field: str | None = None
    row: int | str | None = None
    part: str = ""
    of_save: bool = False


@dataclass(frozen=True)
class Reading:
    """What a draft holds, as it was read. ``reads`` tells whether the equations do; where they do, ``parameters`` and
    ``scales`` are the names found, in order, and ``scale_units`` each scale's unit. ``lines`` are what is said before a
    save, the errors first; ``doc`` is the model as the store takes it, None while there is an error. ``filled`` is the
    draft with a proposal for each number nobody gave yet. ``asked`` are, for each drive, the names its scale's
    expression reads that are neither parameters, nor scales every model has, nor known constants: each a scale of its
    own or a constant to be typed; ``constants`` those typed by hand. ``units_held`` says why the units stay as they
    are, "" when they may change."""
    reads: bool
    lines: tuple[Line, ...]
    filled: Draft
    parameters: tuple[str, ...] = ()
    scales: tuple[str, ...] = ()
    scale_units: dict = field(default_factory=dict)
    doc: dict | None = None
    asked: tuple[tuple[str, ...], ...] = ()
    constants: tuple[str, ...] = ()
    units_held: str = ""


# ── opening a model ──────────────────────────────────────────────────────────────────────────────────────────────────
def open_draft(name: str, ranges: str | None = None) -> Draft:
    """The model ``name`` with the ranges of its bounds file ``ranges``, by its name without the ending: the one named
    ``default`` for None, else the first by name. It reads alone.

    A parameter and a scale have the model file's value and the bounds file's limits. Where the model file gives no
    value, the middle of the range is proposed; where the bounds file gives a parameter none, the model file's own
    range; a scale it does not give has the model file's value and no limits. A bounds file that does not read leaves the
    model file's ranges, and a model with no such file has them too. A name that is no bounds file's is refused under the
    ranges, and a model file that does not read as the store refuses it."""
    path = config.model_file(name)
    digest, doc = _digest(path), model_store.load_user_model(path)
    return _opened(name, doc, digest, ranges)


def _opened(name: str, doc: dict, digest: str, ranges: str | None) -> Draft:
    """``open_draft`` of the model ``name`` whose file, of the digest ``digest``, holds ``doc``."""
    stems = ranges_of(name)
    if ranges is None:
        ranges = next((stem for stem in stems if stem.lower() == "default"), stems[0] if stems else "default")
    elif ranges not in stems:
        raise Refusal(f"{doc['name']} has no bounds file named {ranges!r}.", field="ranges")
    limits, scales, drives, trouble = file_of_ranges(name, ranges) if ranges in stems else (None, None, {}, "")
    words = file_manager.parse_units_file(config.units_file(name)) if config.units_file(name).is_file() else ()
    itself = tuple(entry["scale"] for entry in doc.get("entry_points", ())
                   if "derived" in entry and entry["scale"] in (scales if scales is not None else doc["rescale"]))
    opened = Opened(doc, digest, ranges, (*(limits or ()), *(scales or ())), itself, trouble, words,
                    _digest_of_ranges(name, ranges))
    units, more = _by_kind(words) if words else (
        (doc["rescale"]["x_scale"]["unit"], doc["rescale"]["t_scale"]["unit"], ""), ())
    draft = Draft(name=doc["name"], variables=copy.deepcopy(doc["variables"]),
                  intermediates=copy.deepcopy(doc.get("intermediates", [])),
                  entry_points=copy.deepcopy(doc.get("entry_points", [])),
                  constants=copy.deepcopy(doc.get("constants", {})), units=units, more_units=more, ranges=ranges,
                  drives=drives, original=doc["name"], opened=opened, used=records.records_of_model(name))
    _open_params(draft, limits)
    _open_scales(draft, scales)
    held = _texts(draft)
    draft.not_shown = tuple(said for part, said in (
        ("variables", "equations"), ("intermediates", "named expressions"), ("entry_points", "drives"),
        ("constants", "constants")) if (doc.get(part) or None) != (held.get(part) or None))
    return begun(draft)


def begun(draft: Draft) -> Draft:
    """``draft``, noting that what it holds now is what it began with: nothing is typed in it yet."""
    draft.as_opened = replace(copy.deepcopy(draft), as_opened=None)
    return draft


def has_changed(draft: Draft) -> bool:
    """Whether ``draft`` holds something typed or chosen since it was opened, saved or begun. A blank row that was added
    is nothing typed, nor is a number PRISM proposed, nor one typed as it stood."""
    was = draft.as_opened
    if was is None or _outline(draft) != _outline(was):
        return True
    for part in ("params", "scales"):
        mine, theirs = getattr(draft, part), getattr(was, part)
        if any(mine[name] != held for name, held in theirs.items() if name in mine):
            return True
    return any(name not in getattr(was, part) for part, name, _key in draft.typed - was.typed)


def _outline(draft: Draft) -> tuple:
    """What ``draft`` holds beside its numbers, for ``has_changed``: the names, the units, and the texts of its rows. A drive
    with no name, no expression and the scale every new row has is none."""
    texts = _texts(draft)
    texts["entry_points"] = [entry for entry in texts.get("entry_points", ()) if str(entry.get("name") or "").strip()
                             or str(entry.get("scale") or "").strip() not in ("", FIRST_DRIVE_SCALE)
                             or entry.get("derived", {}).get("expr")]
    return (str(draft.name or "").strip().upper(), str(draft.ranges or "").strip(),
            tuple(str(unit or "").strip() for unit in (*draft.units, *draft.more_units)), texts, draft.constants)


def ranges_of(name: str) -> list[str]:
    """The bounds files of the model ``name``, each by its name without the ending, in order; one name once."""
    return list(dict.fromkeys(file.stem for file in input_files.listed(config.bounds_folder(name))))


def with_ranges(draft: Draft, ranges: str) -> Draft:
    """``draft`` with the ranges, the drives and the name of another bounds file of its model: the limits of each name
    the file gives, and none for a scale it does not; the equations and the usual values as they stand on the page, but
    for one that was the middle of the range before. A new draft; ``draft`` is not changed. The model file is the one first
    opened, whatever it holds by now, for a save is held to that one. The file's numbers are in the units of the model's
    files, so it is refused, under the ranges, where the draft has others."""
    made, changed = copy.deepcopy(draft), has_changed(draft)
    fresh = _opened(draft.original, draft.opened.doc, draft.opened.digest, ranges)
    if _units_changed(draft):
        here = " ".join(word for word in (str(unit or "").strip() for unit in (*draft.units, *draft.more_units)) if word)
        raise Refusal(f"The bounds file {ranges} gives its numbers in {' '.join(_units_were(draft))}, and the units here "
                      f"are {here}. Put the units back, choose the ranges, then change the units.", field="ranges")
    for name, (before, now) in _scales_otherwise(draft, _texts(draft)).items():
        if name in fresh.opened.names:
            is_now = f"is now in {now}" if now else "has no unit now"
            raise Refusal(f"The bounds file {ranges} gives {name} in {before}, and {name} {is_now}. Put that unit back, "
                          f"choose the ranges, then change it.", field="ranges")
    for part in ("params", "scales"):
        mine, theirs = getattr(made, part), getattr(fresh, part)
        for name, held in theirs.items():
            before = mine.get(name) or dict.fromkeys(_NUMBERS)
            stands = before["value"] is not None and not _still_proposed(made, part, [name], _MIDDLE)
            mine[name] = {**held, **before, **{key: held[key] for key in _LIMITS},
                          "value": before["value"] if stands else held["value"]}
            made.typed -= {(part, name, key) for key in (_LIMITS if stands else _NUMBERS)}
            made.proposed.pop((part, name), None)
            if (part, name) in fresh.proposed:
                made.proposed[part, name] = fresh.proposed[part, name]
    made.opened, made.ranges, made.drives = fresh.opened, fresh.ranges, fresh.drives
    if not changed:                                             # other ranges chosen, and still nothing typed
        return begun(made)
    made.as_opened = fresh.as_opened
    return made


def go_on_with(draft: Draft, name: str) -> Draft:
    """The model ``name`` that ``draft`` was just saved as, opened as its files hold it now, for a second save to change.
    What the files hold no place for stays as the draft had it: the numbers of what left the equations, a value the model
    file could not take, which of the numbers PRISM proposed, and which a person typed."""
    ranges = next((held for held in ranges_of(name) if held.casefold() == str(draft.ranges).casefold()), None)
    fresh = open_draft(name, ranges)
    fresh.typed = set(draft.typed)
    for part in ("params", "scales"):
        mine, theirs = getattr(draft, part), getattr(fresh, part)
        for one, held in mine.items():
            unread = one not in theirs
            if unread:
                theirs[one] = dict(held)
            elif held["value"] is not None and (theirs[one]["value"] is None
                                                or fresh.proposed.get((part, one), ("",))[0] == _MIDDLE):
                theirs[one]["value"] = held["value"]
            why, numbers = draft.proposed.get((part, one), ("", {}))
            if (unread or why == _NEW) and why and all(theirs[one][key] == numbers[key] for key in _NUMBERS):
                fresh.proposed[part, one] = (why, dict(numbers))
    return begun(fresh)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest_of_ranges(name: str, ranges: str) -> str:
    """The digest of the bounds file ``ranges`` of the model ``name``; "" when there is none, or no telling which."""
    try:
        path = input_files.named(config.bounds_folder(name), ranges, "bounds")
        return _digest(path) if path else ""
    except (Refusal, OSError):
        return ""


def file_of_ranges(name: str, ranges: str) -> tuple:
    """The limits the bounds file ``ranges`` of the model ``name`` gives: those of its parameters and of its scales, each
    name with two, None and None for one whose limits do not read; its drives' two; and why it does not read, when it
    does not, with None for the first two."""
    try:
        path = input_files.named(config.bounds_folder(name), ranges, "bounds")
        parts = file_manager.parse_bounds_file(str(path), strict=False)[:3]
        params, scales, drives = ({one: input_files.two_limits(limits) for one, (_none, limits) in part.items()}
                                  for part in parts)
        if any(None in limits for limits in drives.values()):
            raise ValueError("a drive's limits in it are not two numbers")
    except (ValueError, OSError) as error:
        return None, None, {}, in_page_words(" ".join(str(error).split())).rstrip(".")
    return params, scales, drives, ""


def _by_kind(words: tuple) -> tuple[tuple, tuple]:
    """The words of a units file as (its length, its time, its force), "" for one it does not name, and the others."""
    kinds, rest = dict.fromkeys(kind for kind, _unit in _KINDS), []
    for word in words:
        kind = next((kind for kind, unit in _KINDS if _is_a(word, unit)), None)
        if kind is None or kinds[kind]:
            rest.append(word)
        else:
            kinds[kind] = word
    return tuple(word or "" for word in kinds.values()), tuple(rest)


def _open_params(draft: Draft, limits: dict | None) -> None:
    """Give ``draft`` each parameter its files name, with the limits of its bounds file, ``limits``, None for none."""
    own = draft.opened.doc["params"]
    for name in dict.fromkeys((*own, *(limits or ()))):
        held = own.get(name)
        lo, hi = (limits or {}).get(name, (None, None))
        if held is None:
            draft.params[name] = {"value": _middle(lo, hi), "lo": lo, "hi": hi, "box": "linear"}
            _propose(draft, "params", name, _MIDDLE)
            continue
        draft.params[name] = {**{key: held[key] for key in _NUMBERS}, "box": held["box"]}
        if limits is not None and name in limits:
            draft.params[name].update(lo=lo, hi=hi)
        elif limits is not None:
            _propose(draft, "params", name, _OWN)


def _open_scales(draft: Draft, limits: dict | None) -> None:
    """Give ``draft`` each scale its model needs of its bounds file, with the limits that file gives, ``limits``, in the
    model's units; none for one it does not give, the model file's own for None. One of a model with no such file that
    the model file gives nothing for is left to be proposed."""
    opened = draft.opened
    for name in model_store.needed_scales(opened.doc, opened.itself):
        held = opened.doc["rescale"].get(name)
        value, lo, hi = (None, None, None) if held is None else _in_the_words(held, _words(draft))
        if limits is None:
            if held is not None:
                draft.scales[name] = {"value": value, "lo": lo, "hi": hi}
        elif name not in limits:
            draft.scales[name] = {"value": value, "lo": None, "hi": None}
        else:
            lo, hi = limits[name]
            draft.scales[name] = {"value": _middle(lo, hi) if value is None else value, "lo": lo, "hi": hi}
            if value is None:
                _propose(draft, "scales", name, _MIDDLE)


def _middle(lo, hi) -> float | None:
    return None if lo is None or hi is None else (lo + hi) / 2


def _in_the_words(held: dict, words: tuple) -> tuple:
    """A scale's value and two limits in the units ``words``; as the model file gives them where those cannot hold it,
    which a reading says."""
    try:
        return model_store.in_words(held, words)
    except ValueError:
        return tuple(held[key] for key in _NUMBERS)


# ── what PRISM proposes ──────────────────────────────────────────────────────────────────────────────────────────────
def note_typed(draft: Draft, part: str, name: str, *keys: str) -> None:
    """Note that a person typed the numbers ``keys`` ("value", "lo", "hi") that ``name`` of ``part`` ("params" or "scales")
    has now, whatever numbers they are. The range PRISM proposed moves with a typed value, until a limit is typed too."""
    draft.typed |= {(part, name, key) for key in keys}
    why, numbers = draft.proposed.get((part, name), ("", {}))
    held = getattr(draft, part)[name]
    if "value" in keys and why == _NEW and held["value"] is not None and not _was_typed(draft, part, name, _LIMITS):
        held.update(zip(_LIMITS, _proposed_range(part, held["value"])))
        _propose(draft, part, name, _NEW, numbers["unit"])


def _was_typed(draft: Draft, part: str, name: str, keys) -> bool:
    """Whether a person typed one of the numbers ``keys`` of ``name``."""
    return any((part, name, key) in draft.typed for key in keys)


def _proposed_range(part: str, value: float) -> tuple:
    """The range proposed about ``value``: a parameter's as wide as its value on either side and 1 at the least, a
    scale's from half to twice it. To 12 digits, as a person would write it: 0.8 less 1 is -0.2, and not the
    -0.19999999999999996 the arithmetic leaves."""
    if part == "params":
        limits = model_store.nd_bounds(value)
    else:
        held = model_store.proposed_scale(value, "")
        limits = held["lo"], held["hi"]
    return tuple(float(f"{limit:.12g}") for limit in limits)


def _propose(draft: Draft, part: str, name: str, why: str, unit: str = "") -> None:
    """Note that the numbers ``name`` has are proposed, for ``why``, in ``unit``."""
    held = getattr(draft, part)[name]
    draft.proposed[part, name] = (why, {**{key: held[key] for key in _NUMBERS}, "unit": unit})


def _untouched(draft: Draft, name: str, unit: str) -> bool:
    """Whether the scale ``name`` holds what PRISM proposed for it in another unit than ``unit``, and nobody typed a number
    of it since."""
    why, numbers = draft.proposed.get(("scales", name), ("", {}))
    return why == _NEW and numbers["unit"] != unit and not _was_typed(draft, "scales", name, _NUMBERS)


def _fill(draft: Draft, parameters, scale_units: dict) -> None:
    """Give ``draft`` a proposal for each parameter and scale found that it holds no numbers of; and another for a scale
    that nobody gave a number since, once the model has other units."""
    for name in parameters:
        if name not in draft.params:
            lo, hi = _proposed_range("params", 1.0)
            draft.params[name] = {"value": 1.0, "lo": lo, "hi": hi, "box": "linear"}
            _propose(draft, "params", name, _NEW)
    for name, unit in scale_units.items():
        if name not in draft.scales or _untouched(draft, name, unit):
            value, given_in = _FIRST_SCALES.get(name, (_FIRST_TEMPERATURE if unit == unit_rules.KELVIN else 1.0, unit))
            value = _in_the_words(model_store.proposed_scale(value, given_in), _words(draft))[0]
            draft.scales[name] = dict(zip(_NUMBERS, (value, *_proposed_range("scales", value))))
            _propose(draft, "scales", name, _NEW, unit)


def _still_proposed(draft: Draft, part: str, names, why: str) -> list[str]:
    """Those of ``names`` whose numbers are still the ones proposed for ``why``, none of them typed: the value of one
    proposed as a middle, the range of any other."""
    keys = ("value",) if why == _MIDDLE else _LIMITS
    return [name for name in names if draft.proposed.get((part, name), ("",))[0] == why
            and not _was_typed(draft, part, name, keys) and all(
                getattr(draft, part)[name][key] == draft.proposed[part, name][1][key] for key in keys)]


# ── the texts ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _blank_row(row: dict, *keys: str) -> bool:
    """Whether a row of a variable or a named expression has nothing typed in it, as one just added has not."""
    return not any(str(row.get(key) or "").strip() for key in keys)


def _named(draft: Draft) -> set[str]:
    """The names the equations and the named expressions use that are the model's parameters."""
    texts = [str(row.get(key) or "") for row in draft.variables for key in ("drift", "D")]
    texts += [str(row.get("expr") or "") for row in draft.intermediates]
    taken = {str(row.get("name") or "").strip() for row in (*draft.variables, *draft.intermediates, *draft.entry_points)}
    return {name for text in texts for name in user_model.identifiers(text)} - taken - user_model.RESERVED_NAMES


def _read_by_scale(draft: Draft, entry: dict, named: set[str]) -> tuple[list, list]:
    """What the expression of a drive's scale reads beside the parameters ``named`` and the scales every model has, in the
    order it names them: its inputs, each a scale of its own, and its constants, those typed by hand and those known."""
    derived = entry.get("derived") or {}
    inputs, constants = [], []
    for name in dict.fromkeys(user_model.identifiers(str(derived.get("expr") or ""))):
        if name in named or name in _OWN_SCALES or name in user_model.RESERVED_NAMES:
            continue
        known = name in KNOWN_CONSTANTS and name not in derived.get("inputs", {})
        (constants if name in draft.constants or known else inputs).append(name)
    return inputs, constants


def _constant(draft: Draft, name: str) -> dict:
    return draft.constants.get(name) or KNOWN_CONSTANTS[name]


def _texts(draft: Draft) -> dict:
    """The equations, the named expressions, the drives and the constants of ``draft`` as a model file holds them: a row
    left blank is left out, a drive's inputs are what its expression reads, and the constants are those one reads."""
    named, constants, entries = _named(draft), {}, []
    for entry in draft.entry_points:
        made = {"name": str(entry.get("name") or "").strip()}
        if any(key in entry for key in ("unit", "scale", "derived")):        # one of them blank is still to be typed
            made.update({key: str(entry.get(key) or "").strip() for key in ("unit", "scale")})
        if "derived" in entry:
            given = entry["derived"].get("inputs", {})
            inputs, read = _read_by_scale(draft, entry, named)
            made["derived"] = {"expr": str(entry["derived"].get("expr") or ""),
                               "inputs": {name: given.get(name, FIRST_INPUT_UNIT) for name in inputs}}
            constants.update({name: dict(_constant(draft, name)) for name in read})
        entries.append(made)
    texts = {
        "variables": [{"name": str(row.get("name") or "").strip(), "drift": str(row.get("drift") or ""),
                       "D": str(row.get("D") or ""), "init": copy.deepcopy(row.get("init"))}
                      for row in draft.variables if not _blank_row(row, "name", "drift")],
        "intermediates": [{"name": str(row.get("name") or "").strip(), "expr": str(row.get("expr") or "")}
                          for row in draft.intermediates if not _blank_row(row, "name", "expr")],
        "entry_points": entries, "constants": constants}
    return {part: held for part, held in texts.items() if held or part == "variables"}


def _judge_texts(draft: Draft) -> list[Line]:
    """What keeps the texts of ``draft`` from being read, each said where it stands, as far as it can be told without
    reading them."""
    lines, named = [], _named(draft)
    rows = [(at, row) for at, row in enumerate(draft.variables) if not _blank_row(row, "name", "drift")]
    if not rows:
        lines.append(Line("err", "There is no equation yet. Name a variable and type its equation.", field="equation"))
    seen: set[str] = set()
    for at, row in rows:
        name = str(row.get("name") or "").strip()
        if not name:
            lines.append(Line("err", f"The variable of equation {at + 1} has no name.", field="equation"))
        elif not str(row.get("drift") or "").strip():
            lines.append(Line("err", f"{name} has no equation yet.", field="equation"))
        elif name in seen:
            lines.append(Line("err", f"There is a variable {name} above already.", field="equation", row=at,
                              part="name"))
        else:
            why = _name_trouble(name)
            said = [(why, "name")] if why else [(_text_trouble(f"The {what} of {name}", row.get(key)), which) for
                                                key, what, which in (("drift", "equation", ""), ("D", "noise", "noise"))]
            lines += [Line("err", sentence, field="equation", row=at, part=part) for sentence, part in said if sentence]
            start = _start_trouble(name, row.get("init"))
            if start:
                lines.append(Line("err", start, field="init", row=at))
        seen.add(name)
    lines += _judge_scales_named(draft)
    for at, row in enumerate(draft.intermediates):
        if _blank_row(row, "name", "expr"):
            continue
        if _blank_row(row, "name"):
            lines.append(Line("err", f"The named expression in row {at + 1} has no name.", field="expression"))
        elif _blank_row(row, "expr"):
            lines.append(Line("err", f"{row['name'].strip()} stands for nothing yet.", field="expression"))
        else:
            why = _name_trouble(row["name"].strip()) or _text_trouble(f"The named expression {row['name'].strip()}",
                                                                      row["expr"])
            if why:
                lines.append(Line("err", why, field="expression", row=at))
    in_equations = {name for _at, row in rows for name in user_model.identifiers(str(row.get("drift") or ""))}
    for at, entry in enumerate(draft.entry_points):
        why = _drive_trouble(entry, in_equations)
        if why:
            lines.append(Line("err", why, field="drive", row=None if _blank_row(entry, "name") else at))
    for name in dict.fromkeys(name for entry in draft.entry_points for name in _read_by_scale(draft, entry, named)[1]):
        held = _constant(draft, name)
        why = (f"The constant {name} has no value." if held.get("value") is None else
               _unit_trouble(f"The constant {name}", held.get("unit")))
        if why:
            lines.append(Line("err", why, field="constant", row=name))
    return lines


# Characters that look like one an equation can hold, as a paper or a page has them, each with the one to type.
_LOOK_LIKE = {**dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2212", "-"), **dict.fromkeys("\u00d7\u00b7\u22c5\u2217", "*"),
              **dict.fromkeys("\u00f7\u2215", "/"), **dict.fromkeys("[{", "("), **dict.fromkeys("]}", ")"), "\u00b2": "^2",
              "\u00b3": "^3"}


def _kept_word(name: str) -> str:
    """That ``name`` is a word no name can be, "" when it is none."""
    return (f"{name} is a word Python keeps for itself, so it cannot be a name here. Give it another name, such as "
            f"{name.lower()}_1." if keyword.iskeyword(name) else "")


def _name_trouble(name: str) -> str:
    """Why a variable, a named expression or a drive cannot be called ``name`` though the reader of the equations takes it:
    an experiment could not record it. "" when it can."""
    if name in _OWN_SCALES:
        return f"{name} is {_OWN_SCALES[name]}, so nothing else can have its name. Give this another name."
    return _kept_word(name)


def _text_trouble(what: str, text) -> str:
    """Why the text of an equation or an expression, ``what``, cannot be read, where its reader would not say: a character
    it cannot hold, a word that cannot be a name, or a function PRISM does not have. "" for one left to the reader."""
    text = str(text or "")
    odd = next((one for one in text if not user_model.may_hold(one)), "")
    if odd:
        instead = f"Type {_LOOK_LIKE[odd]} in its place." if odd in _LOOK_LIKE else (
            "Only names, numbers and + - * / ^ ( ) can stand there.")
        return f"{what} holds {odd}, which cannot be read. {instead}"
    names = user_model.identifiers(text)
    kept = next(filter(None, map(_kept_word, names)), "")
    if kept:
        return kept
    called = next((name for name in names if name not in user_model.FUNCTION_NAMES
                   and re.search(rf"(?<!\w){name}\s*\(", text)), "")
    if called:
        return (f"{called} is no function PRISM has. It has {listed(sorted(set(user_model.FUNCTION_NAMES) - {'Abs'}))}. To "
                f"multiply by what the brackets hold, type * before them.")
    return ""


def _judge_scales_named(draft: Draft) -> list[Line]:
    """Each text of the equations that names a scale, which none can: one of the two every model has, or one a drive is
    divided by. It would be a parameter and a scale under one name, and no bounds file could hold both."""
    lines, what = [], {name: f"{name} is {words}" for name, words in _OWN_SCALES.items()}
    for entry in draft.entry_points:
        scale = str(entry.get("scale") or "").strip()
        if scale:
            what.setdefault(scale, f"{scale} is what {str(entry.get('name') or '').strip() or 'a drive'} is divided by")
    for name, said in what.items():
        if name not in (*_names(draft, "variables"), *_names(draft, "intermediates")):
            lines += [replace(line, sentence=f"{said}, and an equation, which has no units, names no scale. Give this "
                                             f"another name.") for line in _reading(draft, name)]
    return lines


def _start_trouble(name: str, start) -> str:
    """Why ``start`` is no start for the variable ``name``; "" when it is one."""
    if not model_store.is_random_start(start):
        return "" if _finite(start) else f"The start of {name} is no number."
    lo, hi, whole = start.get("lo"), start.get("hi"), start.get("draw") == "whole"
    if not (_finite(lo) and _finite(hi)):
        return f"The start of {name} is drawn from a range, and needs both its ends."
    lowest, highest = model_store.WHOLE_START_LIMITS
    if whole and not (float(lo).is_integer() and float(hi).is_integer()):
        return f"The start of {name} is a whole number, so the ends of its range are whole numbers too."
    if whole and not (lowest <= lo and hi <= highest):
        return f"The start of {name} can be drawn from {lowest:,} to {highest:,} and no further."
    if lo > hi or (lo == hi and not whole):
        return f"The range the start of {name} is drawn from must go up: it is {_said(lo)} to {_said(hi)}."
    return ""


def _drive_trouble(entry: dict, in_equations: set[str]) -> str:
    """Why a drive cannot be read, "" when it can as far as its own row tells."""
    name = str(entry.get("name") or "").strip()
    if not name:
        return "A drive has no name. Give it the name the equations call it by."
    if _name_trouble(name):
        return _name_trouble(name)
    if name not in in_equations:
        return f"No equation names {name}, so its drive would do nothing. Write {name} in an equation, or take the " \
               f"drive away."
    if "scale" not in entry:
        return ""
    if _blank_row(entry, "scale"):
        return f"The scale {name} is divided by has no name."
    if "derived" in entry and _blank_row(entry["derived"], "expr"):
        return f"The scale {name} is divided by has no expression yet."
    why = _kept_word(str(entry["scale"]).strip()) or _text_trouble(f"The scale {name} is divided by",
                                                                  (entry.get("derived") or {}).get("expr"))
    if why:
        return why
    units = [(name, entry.get("unit")), *((entry.get("derived") or {}).get("inputs") or {}).items()]
    return next((why for why in (_unit_trouble(what, unit) for what, unit in units) if why), "")


def _unit_trouble(what: str, unit) -> str:
    """Why ``unit`` is no unit to give ``what`` in, "" when it is one."""
    if not str(unit or "").strip():
        return f"{what} has no unit."
    try:
        if not _may_be_a_unit(unit):
            raise ValueError
        unit_rules.dimension(unit)
    except ValueError:
        return f"{what} is given in {unit}, which is no unit."
    return ""


# Where the reader of the equations names a part of the model in what it refuses, and the field that part stands under.
_PLACES = ((re.compile(r"^(?:d(\w+)/dt|D of (\w+))"), "variables"), (re.compile(r"ntermediates? '(\w+)'"), "intermediates"),
           (re.compile(r"ntry point '(\w+)'"), "entry_points"), (re.compile(r"constant '(\w+)'"), "constants"))


def _cannot_be_used(found: re.Match) -> str:
    names = re.findall(r"'([^']*)'", found.group(1))
    return (f"{listed(f'{_THEIRS}{name}{_THEIRS}' for name in names)} cannot be used here. Give "
            f"{'it' if len(names) == 1 else 'each'} another name.")


# What stands on both sides of a person's own name or text in a sentence while its other words are put in the page's: a
# parameter may be called drift. In quotes it is told by them.
_THEIRS = "\x00"
_NOT_WORDS = re.compile(r"(\x00[^\x00]*\x00|(?<!\w)'[^']*'(?!\w))")

# The readers speak of the parts as the files do; a page calls each by the name it has there, and names no key of a file,
# no dimension and nothing of Python's. First whole sayings, those of the readers of the files before those of the reader
# of the equations; then the words for the parts, which are never a person's own.
_SAYINGS = tuple((re.compile(pattern, re.DOTALL), words) for pattern, words in (
    (r" at '([^']*)' under '(?:parameters|scales|drives)'", " at \x00\\1\x00"),
    (r" at '([^']*)': it is given under both 'parameters' and 'scales'", ": \x00\\1\x00 is given twice, as a parameter and "
                                                                         "as a scale"),
    (r"(cannot be read)\b.*?(?:'(?:parameters|scales|drives|written_by_prism)'|a bounds file holds).*$",
     r"\1: it does not hold ranges the way a bounds file does."),
    (r"(units file '[^']*' cannot be read)\b.*?(?:'units'|'written_by_prism').*$",
     r"\1: it does not list units the way a units file does."),
    (r"'[\w-]+' codec can't decode.*$", "it is not text that can be read."),
    (r"this is not JSON \(.*?\)(?=\.|$)", "this is not JSON"), (r"\[Errno \d+\] ([^:]+)(?:: .*)?$", r"\1."),
    (r"unknown (?:symbol|name)\(s\) \[([^\]]*)\].*$", _cannot_be_used),
    (r"unsupported construct '(?:zoo|nan|-?oo|I)'\.$", "it has no value: it divides by 0, or asks a root or a function "
                                                       "for one it does not have."),
    (r"unsupported construct '(.*)'\.$", "\x00\\1\x00 is more than an equation can hold."),
    (r": '(.*)' has the dimension .*, but the entry point's unit, (.*), has the dimension .*$",
     ": \x00\\1\x00 does not come out in \\2, the unit the drive is given in."),
    (r"^(Derived scale of entry point '[^']*'): .*\bdimensions?\b.*$",
     r"\1: its units do not work out. What is added must be in like units, and a power and a function take plain "
     r"numbers."),
    (r"^(.+?): could not parse '.*$", r"\1: this cannot be read. Look for a bracket that is not closed, a sign with "
                                      r"nothing after it, or two names with no sign between them."),
    (r"^d(\w+)/dt:", "The equation of \x00\\1\x00:"), (r"^D of (\w+):", "The noise of \x00\\1\x00:"),
    (r"\bd(\w+)/dt\b", "the equation of \x00\\1\x00"), (r"\bD of (\w+)\b", "the noise of \x00\\1\x00")))
_PARTS = tuple((re.compile(pattern), words) for pattern, words in (
    (r"Derived scale of entry point", "The scale of the drive"), (r"derived scale of entry point", "scale of the drive"),
    (r"\ba derived scale\b", "a drive's scale"), (r"\bderived scales?\b", "scale of a drive"),
    (r"^Intermediate", "Named expression"), (r"\ban intermediate\b", "a named expression"),
    (r"\b(another|the|variables,) intermediate", r"\1 named expression"), (r"^Entry point", "The drive"),
    (r"\ban entry point\b", "a drive"), (r"entry point", "drive"), (r"\ba drift\b", "an equation"),
    (r"\b(no|the|The) drift(s?)\b", r"\1 equation\2"),
    (r"state variable", "variable")))


def in_page_words(said: str) -> str:
    """What a reader of the equations or of a file says, in the page's words; what is a person's own in it stays."""
    for pattern, words in _SAYINGS:
        said = pattern.sub(words, said)
    pieces = _NOT_WORDS.split(said)
    for at in range(0, len(pieces), 2):                         # what stands between two of a person's own
        for pattern, words in _PARTS:
            if at and pattern.pattern.startswith("^"):          # only the sentence's start is one
                continue
            pieces[at] = pattern.sub(words, pieces[at])
    return "".join(pieces).replace(_THEIRS, "")


def _placed(refused: ModelParseError, draft: Draft) -> Line:
    """What the reader of the equations refused, in the page's words, with the row it stands under."""
    message = str(refused)
    said = in_page_words(message)
    part, name = next(((part, next(filter(None, found.groups()))) for pattern, part in _PLACES
                       if (found := pattern.search(message))), ("", ""))
    if not part:                                                # a name used twice, or one that cannot be a name
        found = re.search(r"'([^']*)'", message)
        name = found.group(1) if found else ""
        part = next((part for part in ("intermediates", "entry_points", "variables") if name in _names(draft, part)), "")
        if name and not part:                                    # a name a parameter cannot have, in the text it is in
            return next((replace(line, sentence=said) for line in _reading(draft, name)),
                        Line("err", said, field="equation"))
    if part == "constants":
        return Line("err", said, field="constant", row=name)
    row = _names(draft, part).index(name) if part and name in _names(draft, part) else None
    if part == "intermediates":
        return Line("err", said, field="expression", row=row)
    if part == "entry_points":
        return Line("err", said, field="drive", row=row)
    return Line("err", said, field="equation", row=row, part=(
        "noise" if message.startswith("D of ") else "name" if "variable name" in message else ""))


def _reading(draft: Draft, name: str):
    """A line, saying nothing yet, for each text of ``draft`` that reads ``name``, in the order the page has them."""
    for part, key, field_name, which in (("variables", "drift", "equation", ""), ("variables", "D", "equation", "noise"),
                                         ("intermediates", "expr", "expression", "")):
        for at, row in enumerate(getattr(draft, part)):
            if name in user_model.identifiers(str(row.get(key) or "")):
                yield Line("err", "", field=field_name, row=at, part=which)


def _names(draft: Draft, part: str) -> list[str]:
    return [str(row.get("name") or "").strip() for row in getattr(draft, part)]


# ── the units and the numbers ────────────────────────────────────────────────────────────────────────────────────────
def _may_be_a_unit(text) -> bool:
    """Whether ``text``, which a person may have typed, can be handed to the reader of units. That one, too, works a power of
    whole numbers out to its last digit, so a text with one that is too large never reaches it, and is no unit."""
    try:
        user_model.refuse_powers_too_large(str(text or "").replace("^", "**"), "The unit")
    except ModelParseError:
        return False
    return True


def _is_a(word: str, unit: str) -> bool:
    """Whether ``word`` is a unit of the kind of ``unit``."""
    if not _may_be_a_unit(word):
        return False
    try:
        return unit_rules.dimension(word) == unit_rules.dimension(unit)
    except ValueError:
        return False


def _words(draft: Draft) -> tuple:
    """The words of the draft's units file: as the file it was opened from has them while they are the same words. A text
    that can be no unit is left out: ``_judge_units`` says so."""
    words = tuple(str(word).strip() for word in (*draft.units, *draft.more_units)
                  if str(word).strip() and _may_be_a_unit(word))
    opened = draft.opened.words if draft.opened else ()
    return opened if sorted(words) == sorted(opened) else words


def _units_were(draft: Draft) -> tuple:
    """The units the numbers of the opened model's files are in: those its units file names, and for a model with none those
    its model file gives the two scales every model has."""
    opened = draft.opened
    return opened.words or tuple(opened.doc["rescale"][scale]["unit"] for scale in _OWN_SCALES)


def _units_changed(draft: Draft) -> str:
    """What the units on the page change of those an opened model's numbers are in, in words; "" for nothing. A model with no
    units file has a length and a time alone, and a unit of force chosen beside them changes neither."""
    words = _words(draft) if draft.opened.words else tuple(str(word or "").strip() for word in draft.units[:2]
                                                           if _may_be_a_unit(word))
    return model_store.units_change(_units_were(draft), words)


def _judge_units(draft: Draft) -> list[Line]:
    """Why the draft's units are not a length, a time and, where it has one, a force."""
    for word, (kind, unit) in zip(draft.units, _KINDS):
        word = str(word or "").strip()
        if not word and kind != "force":
            return [Line("err", f"The model has no unit of {kind}. Choose one, such as {'nm' if kind == 'length' else 'ms'}.",
                         field="units")]
        if word and not _is_a(word, unit):
            return [Line("err", f"{word} is no unit of {kind}.", field="units")]
    if draft.opened and _units_changed(draft):
        stay = f"The units stay {' '.join(_units_were(draft))}:"
        if draft.drives:
            return [Line("err", f"{stay} the limits these ranges give the drives, {listed(draft.drives)}, carry no unit, so "
                                f"they cannot be converted.", field="units")]
        others = _files_in_the_units(draft) if _same_model(draft) else ()
        if others:
            return [Line("err", f"{stay} {listed(others)} {'holds' if len(others) == 1 else 'hold'} numbers in them. Save "
                                f"the model under another name to give it others.", field="units")]
    return []


def _shown_unit(unit: str, words: tuple) -> str:
    """The unit a value in ``unit`` is in, in a model of the units ``words``; ``unit`` where they cannot hold it or it is
    none."""
    try:
        return unit_rules.cell_unit(unit, words) if unit and _may_be_a_unit(unit) else unit
    except ValueError:
        return unit


def _judge_drive_units(draft: Draft, texts: dict) -> list[Line]:
    """Why a drive cannot be used in the draft's units: it is given in a unit they cannot express, or its scale reads a
    number they give in another unit; and so for a constant."""
    words, lines = _words(draft), []

    def held(unit, words=words) -> bool:
        try:
            unit_rules.cell_unit(unit, words)
        except ValueError:
            return False
        return True

    def why(unit) -> str:
        return ("the model has no unit of force. Choose one under Units." if held(unit, (*words, "N")) else
                "a length, a time and a force, the units a model has, cannot give it.")
    for at, entry in enumerate(texts.get("entry_points", ())):
        name, inputs = entry["name"], entry.get("derived", {}).get("inputs", {})
        unheld = next((one for one in ((name, entry.get("unit")), *inputs.items()) if one[1] and not held(one[1])), None)
        other = next((one for one in inputs.items() if held(one[1]) and not unit_rules.same_unit(
            one[1], unit_rules.cell_unit(one[1], words))), None)
        if unheld:
            lines.append(Line("err", f"{unheld[0]} is given in {unheld[1]}, and {why(unheld[1])}", field="drive", row=at))
        elif other and entry["scale"] not in _itself(draft):
            lines.append(Line("err", f"{other[0]} is read in {unit_rules.cell_unit(other[1], words)}, the model's own "
                                     f"unit for it, so it cannot be given in {other[1]}.", field="drive", row=at))
    for name, constant in texts.get("constants", {}).items():
        if not lines and not held(constant["unit"]):
            lines.append(Line("err", f"The constant {name} is in {constant['unit']}, and {why(constant['unit'])}",
                              field="units"))
    return lines


def _itself(draft: Draft) -> tuple:
    """The drives' scales that the ranges the draft was opened with give themselves, in place of what each is worked out
    from."""
    return draft.opened.itself if draft.opened else ()


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _said(number) -> str:
    return f"{number:g}"


def _judge_params(draft: Draft, names, *, ranges_alone: bool) -> list[Line]:
    """What is wrong with the numbers of the parameters ``names``, one line for each at most. With ``ranges_alone`` the
    usual values are the model file's and stay so, and one outside its new range is told and stops nothing."""
    lines = []
    for name in names:
        held = draft.params[name]
        value, lo, hi = (held[key] for key in _NUMBERS)
        if not _finite(value):
            lines.append(Line("err", f"{name} has no usual value.", field="param_value", row=name))
        elif not _finite(lo):
            lines.append(Line("err", f"The range of {name} has no lower limit.", field="param_min", row=name))
        elif not _finite(hi):
            lines.append(Line("err", f"The range of {name} has no upper limit.", field="param_max", row=name))
        elif not lo < hi:
            held_fixed = " To hold it fixed, write the number in the equation." if lo == hi else ""
            lines.append(Line("err", f"The range of {name} must go up: it is {_said(lo)} to {_said(hi)}.{held_fixed}",
                              field="param_min", row=name))
        elif held.get("box") == "log" and lo <= 0:
            lines.append(Line("err", f"{name} is read on a log scale, so its lower limit must be above 0: it is "
                                     f"{_said(lo)}.", field="param_min", row=name))
        elif not lo <= value <= hi:
            said = f"The usual value of {name}, {_said(value)}, is outside its range, {_said(lo)} to {_said(hi)}."
            lines.append(Line("warn", said) if ranges_alone else Line("err", said, field="param_value", row=name))
    return lines


def _judge_scales(draft: Draft, units: dict, *, ranges_alone: bool) -> list[Line]:
    """The same for the scales, ``units`` giving each its unit. One with no limits is left out of the ranges, which only the
    two every model has may not be; its usual value then goes with the range the model file gives it. Ranges alone hold no
    usual value, so there one that is blank is no error."""
    lines = []
    for name in units:
        held = draft.scales[name]
        value, lo, hi = (held[key] for key in _NUMBERS)
        why, part = "", "lo"
        blank = next((key for key in (_LIMITS if ranges_alone else _NUMBERS) if not _finite(held[key])), None)
        if lo is None and hi is None and name not in _OWN_SCALES:
            own, part = None if ranges_alone else _own_numbers(draft, name), "value"
            if own and not _finite(value):
                why = f"{name} has no usual value."
            elif own and not own[1] <= value <= own[2]:
                why = (f"The usual value of {name}, {_said(value)}, is outside the range the model file gives it, "
                       f"{_said(own[1])} to {_said(own[2])}.")
        elif all(number is None for number in (value, lo, hi)):
            why, part = f"{name} needs a usual value and a range.", "value"
        elif blank:
            why, part = f"{name} needs {'' if ranges_alone else 'a usual value and '}both ends of its range.", blank
        elif lo <= 0:
            why = f"The lower limit of {name} must be above 0: it is {_said(lo)}."
        elif not lo < hi:
            why = f"The range of {name} must go up: it is {_said(lo)} to {_said(hi)}."
        elif value is not None and not lo <= value <= hi:
            why, part = (f"The usual value of {name}, {_said(value)}, is outside its range, {_said(lo)} to {_said(hi)}.",
                         "value")
            if ranges_alone:
                lines.append(Line("warn", why))
                continue
        if why:
            lines.append(Line("err", why, field="scale", row=name, part=part))
    return lines


def in_seconds(value: float, unit: str) -> float:
    return float(config.unit_registry().Quantity(float(value), unit).to("s").magnitude)


def _given(draft: Draft, names) -> list[str]:
    """Those of the scales ``names`` that the ranges shown give, a limit at the least."""
    return [name for name in names if any(draft.scales[name][key] is not None for key in _LIMITS)]


def _own_scales(draft: Draft) -> dict:
    """The scales the model file of an opened draft gives, each with its numbers and its unit; none for a new model."""
    return draft.opened.doc["rescale"] if draft.opened else {}


def _own_numbers(draft: Draft, name: str) -> tuple | None:
    """What the model file gives the scale ``name``, its value and its two limits in the draft's units; None for
    nothing."""
    held = _own_scales(draft).get(name)
    return None if held is None else _in_the_words(held, _words(draft))


def _scales_of(draft: Draft, texts: dict, units: dict) -> tuple[dict, dict, list[tuple[str, str]]]:
    """The scales a save gives the model file; those it gives the bounds file and the cell, which are the ones whose limits
    the page shows; and of these the ones the model file cannot hold, each with the scale it holds in place of it.

    The model file keeps its own entry of each scale that the equations still declare and the ranges shown do not give,
    with the usual value typed since: so ranges that lack a scale take nothing out of it. It never has a drive's scale
    beside what that is worked out from, unless another drive reads it (``_not_both``). So what it has comes first: a
    scale the ranges give and it has not goes with the ranges alone where it has something that one is worked out from,
    though another drive reads that too, and where the two cannot stand together; any other is taken in. Two of its own
    that changed equations no longer let stand together lose one, a scale the ranges give where they give one of them. A
    scale whose numbers did not change keeps the unit the file gives it."""
    own, words, entries = _own_scales(draft), _words(draft), texts.get("entry_points", ())
    declared = model_store.needed_scales(texts)
    worked_out = {entry["scale"] for entry in (draft.opened.doc.get("entry_points", ()) if draft.opened else ())
                  if "derived" in entry}
    for entry in entries:                                       # its own scale's name, worked out before too
        if "derived" in entry and entry["scale"] in worked_out:
            declared.setdefault(entry["scale"], entry["unit"])
    shown, kept = {}, {}
    for name in _given(draft, units):
        numbers = {key: draft.scales[name][key] for key in _NUMBERS}
        same = _own_numbers(draft, name) == tuple(numbers.values())
        shown[name] = dict(own[name]) if same else {**numbers, "unit": units[name]}
    for name, held in own.items():
        if name not in shown and name in declared and _is_a(held["unit"], declared[name]):
            value, lo, hi = _own_numbers(draft, name)
            typed = draft.scales[name]["value"] if name in units else value
            kept[name] = held if typed == value else {"value": typed, "lo": lo, "hi": hi,
                                                      "unit": _shown_unit(held["unit"], words)}
    made, alone = {name: held for name, held in {**kept, **shown}.items() if name in own}, []
    while two := _not_both(texts, made):
        gone, stays = two if two[1] not in shown or two[0] in shown else two[::-1]
        del made[gone]
        alone.append((gone, stays))
    for name in shown:
        if name in own:
            continue
        read = [one for entry in entries if entry.get("scale") == name for one in entry.get("derived", {}).get("inputs", ())]
        beside = next((one for one in read if one in made), None)
        two = None if beside else _not_both(texts, {**made, name: shown[name]})
        if beside or two:
            alone.append((name, beside or next(one for one in two if one != name)))
        else:
            made[name] = shown[name]
    return {name: made[name] for name in dict.fromkeys((*units, *declared)) if name in made}, shown, alone


def _not_both(texts: dict, scales) -> tuple[str, str] | None:
    """Two of ``scales`` that no model file gives together: a drive's scale, and what it is worked out from while no other
    drive reads that. None where all of them can stand in it."""
    needed = model_store.needed_scales(texts, scales)
    return next(((entry["scale"], name) for entry in texts.get("entry_points", ())
                 for name in entry.get("derived", {}).get("inputs", ())
                 if entry["scale"] in scales and name in scales and name not in needed), None)


def _document(draft: Draft, name: str, texts: dict, parameters, scales: dict) -> dict:
    """The model of a draft without an error as the store takes it, with the ``scales`` its file holds. It is the document
    the draft was opened from where nothing of it changed, so that its file is not written again for the order of its
    keys."""
    own = draft.opened.doc if draft.opened else {}
    made = {"schema_version": model_store.SCHEMA_VERSION, "name": name, **texts,
            "params": {one: {key: draft.params[one][key] for key in (*_NUMBERS, "box")} for one in parameters},
            "rescale": scales}
    return own if made == own else made


# ── the reading ──────────────────────────────────────────────────────────────────────────────────────────────────────
def read_draft(draft: Draft) -> Reading:
    """What ``draft`` holds and what is wrong with it. ``draft`` is not changed, and nothing is written."""
    return _judge(draft)[0]


def _judge(draft: Draft) -> tuple[Reading, dict]:
    """The reading of ``draft``, and how it is saved: what the store is told beside the document; or, for ranges that are
    added alone, the one file, (path, text), as ``alone``; or ``nothing``, for a model in which nothing was typed and whose
    ranges stand in a file that is not written over. Of a model whose file is gone, and which has another name now, no file is
    left to copy: it is read, and saved, as one typed anew, which is said."""
    if draft.original is not None and str(draft.name).strip() and not _same_model(draft) and not _there(draft.original):
        reading, how = _judge(replace(draft, original=None, opened=None, used=()))
        said = Line("warn", f"{draft.original} is no longer in PRISM, so this is saved as a new model: its experiments, cells "
                            f"and plans do not come with it.", of_save=True)
        return replace(reading, lines=_ordered([*reading.lines, said]), filled=replace(
            reading.filled, original=draft.original, opened=draft.opened, used=draft.used)), how
    draft = copy.deepcopy(draft)
    name, lines = _judge_name(draft)
    adds_ranges = _adds_ranges(draft)
    lines += _judge_texts(draft)
    texts, compiled = _texts(draft), None
    if not any(line.field in ("equation", "init", "expression", "drive", "constant") for line in lines):
        try:
            compiled = model_store.compile_model(texts)
        except ModelParseError as refused:
            lines.append(_placed(refused, draft))
    named = _named(draft)
    found = {"asked": tuple(_asked(draft, entry, named) for entry in draft.entry_points),
             "constants": tuple(one for one, held in texts.get("constants", {}).items()
                                if held != KNOWN_CONSTANTS.get(one)),
             "units_held": _units_held(draft)}
    if compiled is None:
        return Reading(False, _ordered(lines), draft, **found), {}

    words = _words(draft)
    units = {one: _shown_unit(unit, words) for one, unit in model_store.needed_scales(texts, _itself(draft)).items()}
    _fill(draft, compiled.param_names, units)
    found.update(parameters=tuple(compiled.param_names), scales=tuple(units), scale_units=units)
    in_words = _judge_units(draft)
    lines += in_words or _judge_drive_units(draft, texts)
    if _same_model(draft):
        lines += _judge_drives_of_files(draft, texts)
    lines += _judge_params(draft, compiled.param_names, ranges_alone=adds_ranges)
    lines += _judge_scales(draft, units, ranges_alone=adds_ranges)
    lines.append(Line("ok", f"The equations read: {counted(len(compiled.var_names), 'variable')}, "
                            f"{counted(len(compiled.param_names), 'parameter')} and "
                            f"{counted(len(compiled.entry_points), 'drive')}. A recording measures "
                            f"{compiled.var_names[0]}, unless the experiment says otherwise."))
    scales, given, alone = _scales_of(draft, texts, units)
    interval, whose = _longest_interval(draft)
    doc, how, saves, writes = None, {}, True, []
    if not any(line.kind == "err" for line in lines):
        doc = _document(draft, name, texts, compiled.param_names, scales)
        lines += _judge_trial(draft, compiled, doc, units, interval, whose)
        try:
            if adds_ranges:
                how, doc = {"alone": _ranges_alone(draft, compiled.param_names, units)}, draft.opened.doc
                writes = [how["alone"]]
            else:
                also, said = _experiments(draft, name, texts, compiled)
                cell, cell_said = _cell_to_copy(draft, name, texts, compiled, given)
                lines += [*said, *cell_said]
                how = {"ranges": draft.ranges, "units": words, "drives": draft.drives, "scales": given, "cell": cell}
                writes = [*model_store.writes_of_save(doc, **how)[1], *also]
                how["also"] = also
            if not any(line.kind == "err" for line in lines):
                lines.append(_what_is_written(draft, name, [path for path, _held in writes], how.get("cell")))
        except Refusal as refused:
            saves = refused.field != "ranges" or not _same_model(draft) or has_changed(draft)
            if saves:
                lines.append(Line("err", refused.message, field=refused.field or "model"))
            else:                                               # a file in the way of a save that has nothing to write
                how = {"nothing": True}
                lines.append(Line("ok", _NOTHING))
        except ValueError as error:                             # a rule of the store's own that nothing above foresaw
            lines.append(Line("err", str(error), field="model"))
    lines += _attention(draft, compiled.param_names, units, texts, scales, alone, interval, saves=saves)
    if not adds_ranges and name == draft.original:
        lines += _files_that_no_longer_fit(draft, name, texts, compiled, interval, [path for path, _held in writes])
    if any(line.kind == "err" for line in lines):
        doc = None
    return Reading(True, _ordered(lines), draft, doc=doc, **found), how


def _ordered(lines: list[Line]) -> tuple[Line, ...]:
    """The lines as they stand: the errors, then what asks for attention, then the rest, each in its order."""
    return tuple(line for kind in ("err", "warn", "ok") for line in lines if line.kind == kind)


def _asked(draft: Draft, entry: dict, named: set[str]) -> tuple[str, ...]:
    """What a drive's scale reads that a person says more of: whether it is a scale or a constant, and its unit."""
    inputs, constants = _read_by_scale(draft, entry, named)
    return tuple(name for name in dict.fromkeys(user_model.identifiers(str((entry.get("derived") or {}).get("expr") or "")))
                 if name in inputs or (name in constants and draft.constants.get(name, KNOWN_CONSTANTS.get(name))
                                       != KNOWN_CONSTANTS.get(name)))


def _same_model(draft: Draft) -> bool:
    """Whether a save of ``draft`` would be of the model it was opened from, not of a new one or a copy."""
    return draft.original is not None and str(draft.name).strip().upper() == draft.original


def _new_ranges(draft: Draft) -> bool:
    """Whether the name of ranges is one typed since the draft was opened, not the file's it was opened with."""
    return not (_same_model(draft) and draft.ranges.casefold() == draft.opened.ranges.casefold())


def _adds_ranges(draft: Draft) -> bool:
    """Whether a save of ``draft`` could add a bounds file alone: it is of a model that a record was made with, under a
    name of ranges that is not the one opened."""
    return bool(draft.used) and _same_model(draft) and _new_ranges(draft)


def used_sentence(draft: Draft) -> str:
    """That records were made with the model of ``draft``, naming the newest; "" when none was."""
    if not draft.used:
        return ""
    newest, *others = draft.used
    what = {"prior": "prior", "fit": "kept training"}.get(newest.kind, "average" if newest.average else "training")
    more = f" and {counted(len(others), 'other record')}" if others else ""
    return f"Used by the {what} '{newest.label}'{more}, so it stays as it is."


def _judge_name(draft: Draft) -> tuple[str, list[Line]]:
    """The name a save would give the model, in capitals, and what is wrong with it, with the file it was opened from,
    and with the name of its ranges."""
    name, lines = str(draft.name or "").strip().upper(), []
    if draft.not_shown:
        lines.append(Line("err", f"The file of {draft.original} holds something in its {listed(draft.not_shown)} that "
                                 f"this page has no field for, and a save would drop it. Change it in the file, or leave "
                                 f"the model as it is.", field="model"))
    elif draft.original and (why := _files_otherwise(draft)):
        lines.append(Line("err", why, field="model"))
    elif not name:
        lines.append(Line("err", "The model has no name yet.", field="model"))
    elif not _same_model(draft):
        try:
            model_store.new_model_name(name)
        except Refusal as refused:
            lines.append(Line("err", refused.message, field="model"))
    elif draft.used and _changed_beside_ranges(draft):
        lines.append(Line("err", f"{used_sentence(draft)} Only ranges can be added to it: save the other changes under "
                                 f"another name.", field="model"))
    elif draft.used and not _adds_ranges(draft):
        lines.append(Line("err", f"{used_sentence(draft)} Only ranges can be added to it: give these another name.",
                          field="ranges"))
    blank = not str(draft.ranges or "").strip()
    why = ranges_trouble(name, draft.ranges) if blank or (not lines and _new_ranges(draft)) else ""
    if why:
        lines.append(Line("err", why, field="ranges"))
    return name, lines


def ranges_trouble(model: str, ranges: str) -> str:
    """Why ``ranges`` cannot be the name of new ranges of ``model``: it is blank, it can name no file, or a bounds file or
    a cell has it already, in either format and any case; "" when it can."""
    if not str(ranges or "").strip():
        return "The ranges have no name yet."
    try:
        model_store.ranges_name(ranges)
    except Refusal as refused:
        return refused.message
    taken = next((path.name for folder in (config.bounds_folder(model), config.cells_folder(model))
                  for path in input_files.listed(folder) if path.stem.casefold() == ranges.casefold()), None)
    return f"{taken} is there already. Give these ranges another name." if taken else ""


def _there(model: str) -> bool:
    """Whether the file of ``model`` stands where a model's file does, one that another program holds too."""
    return Path(config.model_file(model)).exists()


def _files_otherwise(draft: Draft) -> str:
    """Why the files the draft was opened from, the model file and the bounds file of the ranges shown, are not what a save
    can go by: one has changed since, is gone, or cannot be read; "" when both are what they were."""
    name, opened = draft.original, draft.opened
    held = [(f"The file of {name}", lambda: config.model_file(name), opened.digest)]
    if opened.ranges_digest:
        held.append((f"The bounds file {opened.ranges} of {name}",
                     lambda: input_files.named(config.bounds_folder(name), opened.ranges, "bounds"), opened.ranges_digest))
    for what, where, digest in held:
        try:
            path = where()
            if path is None:
                raise FileNotFoundError
            how = "" if _digest(path) == digest else "has changed"
        except FileNotFoundError:
            if not _there(name):
                return (f"The file of {name} is gone since it was opened here, so nothing is saved. Import {name} again, "
                        f"under Your own models, or give this model another name to save it as a new one.")
            how = "is gone"
        except Refusal:                                         # a second file of the name came since
            how = "has changed"
        except OSError:
            return f"{what} cannot be read now, so nothing is saved. Another program may hold it open."
        if how:
            return (f"{what} {how} since it was opened here, so nothing is saved. Go back to your models and open it "
                    f"again.")
    return ""


def _changed_beside_ranges(draft: Draft) -> bool:
    """Whether something of an opened draft but its ranges is not what the model's file gives."""
    doc, texts = draft.opened.doc, _texts(draft)
    return any((doc.get(part) or None) != (texts.get(part) or None)
               for part in ("variables", "intermediates", "entry_points", "constants")) or any(
        (held["value"], held["box"]) != (draft.params[name]["value"], draft.params[name]["box"])
        for name, held in doc["params"].items() if name in draft.params) or bool(_units_changed(draft))


def _units_held(draft: Draft) -> str:
    """Why the units of ``draft`` stay as they are: how many other files hold numbers in them, or drives whose limits
    carry none; "" when they may change, or have changed already, which is then what is wrong, and for a model with no
    units file, which may have no unit of force yet that a drive of it needs."""
    if not draft.opened or not draft.opened.words or _units_changed(draft):
        return ""
    others = _files_in_the_units(draft) if _same_model(draft) else ()
    if others:
        return (f"{len(others)} {'file holds' if len(others) == 1 else 'files hold'} numbers in these units, so they "
                f"stay. Save the model under another name to give it others.")
    if draft.drives:
        return f"The limits of the drives, {listed(draft.drives)}, carry no unit, so the units stay."
    return ""


# What is said in place of what a save writes, where it writes nothing.
_NOTHING = "Nothing has changed, so a save writes no file."
# Why a trial cannot be run, by what Python raises.
_TRIAL_WORDS = ((OverflowError, ": a number in it goes past the largest number there is"),
                (ZeroDivisionError, ": something in it is divided by 0"),
                (ValueError, ": a function in it is asked for a number that it has no value for"))


def _longest_interval(draft: Draft) -> tuple[float, str]:
    """The longest frame interval, in seconds, among the experiments of the model a draft was opened from, the bench ones
    with them, and whose it is, as a sentence says it after the number: the frames a run of it can have that take the
    longest step, and that let its time scale be the longest. The one PRISM's first experiment has, and "", for a model with
    none."""
    read = _experiments_of(draft.original) if draft.original else []
    held = [experiment.frame_interval for _what, _path, experiment in read]
    return (max(held), ", the longest frame interval among this model's experiments,") if held else (
        experiments.FRAME_INTERVAL_S, "")


def _too_slow(draft: Draft, units: dict, interval: float) -> str:
    """That the upper limit of the time scale is past what a simulation settles for at frames ``interval`` seconds apart;
    "" when it is not, and where that limit is not known."""
    hi = draft.scales["t_scale"]["hi"] if "t_scale" in units else None
    if not _finite(hi) or hi <= 0 or not _is_a(units["t_scale"], "s"):
        return ""
    return frame_steps.too_slow(in_seconds(hi, units["t_scale"]), interval)


def _judge_trial(draft: Draft, compiled, doc: dict, units: dict, interval: float, whose: str) -> list[Line]:
    """The trial of the model: ``TRIAL_STEPS`` steps, undriven, at the usual values, of the longest step a run takes,
    one frame of ``interval`` seconds, ``whose`` as ``_longest_interval`` says it, over the upper limit of the time
    scale, in double precision on the processor, the
    starts and the noise from a fixed seed. Every state must be a number in single precision too, the precision of a
    simulation: a path past its largest number is finite here and infinite there."""
    import numpy as np
    import torch
    from core.Models import stepping
    from core.SBI.Priors.user_prior import drawn_inits
    values = [[draft.params[name]["value"] for name in compiled.param_names]]
    look = "Look at the equations, the usual values and the starts."
    try:
        starts = drawn_inits(SimpleNamespace(variables=doc["variables"]), 1, np.random.RandomState(TRIAL_SEED),
                             dtype=torch.float64)
        normals = torch.randn((TRIAL_STEPS, 1, len(compiled.var_names)), dtype=torch.float64,
                              generator=torch.Generator().manual_seed(TRIAL_SEED))
        step = interval / in_seconds(draft.scales["t_scale"]["hi"], units["t_scale"])
        path = stepping.integrate(compiled, starts, torch.tensor(values, dtype=torch.float64), TRIAL_STEPS, step,
                                  normals=normals, corrected=False)[0]
    except Exception as error:                                  # noqa: BLE001 -- any numeric failure is the model's
        why = next((words for kind, words in _TRIAL_WORDS if isinstance(error, kind)), "")
        if not why:
            log.warning("A trial of a model could not be run.", exc_info=error)
        return [Line("err", f"A trial of {TRIAL_STEPS} steps cannot be run{why}. {look}", field="equation")]
    ran_away = ~torch.isfinite(path.to(torch.float32))
    if bool(ran_away.any()):
        at = int(ran_away.any(dim=0).nonzero()[0])
        which = compiled.var_names[int(ran_away[:, at].nonzero()[0])]
        return [Line("err", f"A trial of {TRIAL_STEPS} steps does not stay finite: {which} is no number any more after step "
                            f"{at}. Its step is the longest a run takes, {frame_steps.in_ms(interval)}{whose} over the "
                            f"upper limit of t_scale, and a higher limit makes it finer: try that first. Then look at the "
                            f"equations, the usual values and the starts.", field="equation")]
    most = "" if _too_slow(draft, units, interval) else (
        f", and the upper limit of t_scale is under {frame_steps.longest_time_scale(interval):g} s, the most it can be")
    return [Line("ok", f"A trial of {TRIAL_STEPS} steps at the longest step a run takes stays finite{most}.")]


def _attention(draft: Draft, parameters, units: dict, texts: dict, scales: dict, alone: list, interval: float, *,
               saves: bool) -> list[Line]:
    """What a person should know before a save, though nothing stops it. ``scales`` are those a save gives the model
    file, and ``alone`` the ones it cannot, as ``_scales_of`` tells them; ``interval`` is the longest frame interval of
    the model's experiments. Without ``saves`` a save writes nothing, and nothing is said of what it would leave
    out."""
    lines, opened = [], draft.opened
    if not parameters:
        lines.append(Line("warn", "With no parameter there is nothing to infer, so step 1 does not list this model."))
    slow = _too_slow(draft, units, interval)
    if slow:
        lines.append(Line("warn", slow))
    lines += _what_stands_there(draft)
    new = [*_still_proposed(draft, "params", parameters, _NEW), *_still_proposed(draft, "scales", units, _NEW)]
    if new:
        have = "has the range" if len(new) == 1 else "have the ranges"
        lines.append(Line("warn", f"{listed(new)} still {have} PRISM proposed. A training searches the whole of a range: "
                                  f"make each the one you mean.", of_save=True))
    middle = [*_still_proposed(draft, "params", parameters, _MIDDLE), *_still_proposed(draft, "scales", units, _MIDDLE)]
    if middle:
        # No value of a used model's page is saved, nor of one that is only shown.
        how = "shown" if draft.not_shown or (draft.used and _same_model(draft)) else "proposed"
        lines.append(Line("warn", f"The model file gives no usual value for {listed(middle)}: the middle of the range is "
                                  f"{how}."))
    given = _given(draft, units)
    for one in units:
        if one not in (*given, *_OWN_SCALES, *_own_scales(draft)) and draft.scales[one]["value"] is not None:
            lines.append(Line("warn", f"{one} has a usual value and no range, so a save keeps neither. Give it both ends of a "
                                      f"range, or leave it.", of_save=True))
    for one, stays in alone if saves and not _adds_ranges(draft) else ():
        worked_out = any(entry.get("scale") == one for entry in texts.get("entry_points", ()))
        keeps = f"the model file keeps {stays}, which {'it is worked out from' if worked_out else 'is worked out from it'}"
        said = (f"The numbers of {one} go to the bounds file and the cell alone: {keeps}" if one in given else
                f"T{keeps[1:]}")
        leaves = f". It cannot give both here, so {one} leaves it" if one in _own_scales(draft) else ""
        lines.append(Line("warn", f"{said}{leaves}.", of_save=True))
    for entry in texts.get("entry_points", ()):
        inputs = entry.get("derived", {}).get("inputs")
        needs = [entry["scale"]] if entry.get("scale") in units else list(inputs or ())
        missing = [one for one in needs if one not in given]
        if missing:
            instead = (f" A bounds file written by hand may give a range of {entry['scale']} in place of {listed(inputs)}."
                       if inputs and entry.get("scale") and entry["scale"] not in units else "")
            lines.append(Line("warn", f"These ranges do not give {listed(missing)}, so a run with them cannot use the "
                                      f"drive {entry['name']}.{instead}"))
    if opened is None:
        return lines
    own = _still_proposed(draft, "params", parameters, _OWN)
    if own:
        lines.append(Line("warn", f"The bounds file {opened.ranges} gives no range for {listed(own)}: the model file's own "
                                  f"is shown."))
    if opened.trouble:
        lines.append(Line("warn", f"The bounds file {opened.ranges} cannot be used, so the ranges shown are the model "
                                  f"file's own. {opened.trouble}."))
    if not opened.words:
        lines.append(Line("warn", f"{draft.original} has no units file: its numbers are read in "
                                  f"{listed(_units_were(draft))}, as its model file gives them."))
    if draft.drives:
        kept = f"he limits {opened.ranges} gives its drives, {listed(draft.drives)}, are kept as they are."
        lines.append(Line("ok", f"T{kept}" if texts.get("entry_points") else f"The equations have no drive now. T{kept}"))
    if saves and not _adds_ranges(draft):
        ranged = [one for one in (() if _new_ranges(draft) else opened.names) if one not in (*parameters, *units)]
        left = [one for one in dict.fromkeys((*opened.doc["params"], *opened.doc["rescale"], *ranged))
                if one not in parameters and one not in scales and one not in given and one not in dict(alone)]
        beside = [one for one in ranged if one in scales]
        worked_out = [one for one in left if any(entry.get("scale") == one for entry in texts.get("entry_points", ()))]
        left = [one for one in left if one not in worked_out]
        if worked_out:
            lines.append(Line("warn", f"{listed(worked_out)} {'is' if len(worked_out) == 1 else 'are'} worked out now, so a "
                                      f"save leaves out the numbers the files of {draft.original} give "
                                      f"{'it' if len(worked_out) == 1 else 'them'}.", of_save=True))
        if left:
            lines.append(Line("warn", f"The files of {draft.original} give {listed(left)}, which nothing here uses: a "
                                      f"save leaves {'it' if len(left) == 1 else 'them'} out.", of_save=True))
        if beside:
            lines.append(Line("warn", f"The bounds file {opened.ranges} gives {listed(beside)} beside the scale worked out "
                                      f"from {'it' if len(beside) == 1 else 'them'}, so no run reads "
                                      f"{'it' if len(beside) == 1 else 'them'} there: a save leaves "
                                      f"{'it' if len(beside) == 1 else 'them'} out of these ranges.", of_save=True))
    return lines


def _what_stands_there(draft: Draft) -> list[Line]:
    """That the folder of a new model or of a copy holds files already, as one a model left behind does: they become the
    model's, and nothing of theirs is written over."""
    name = str(draft.name or "").strip().upper()
    if _same_model(draft) or not name:
        return []
    try:
        folder = config.model_folder(model_store.validate_name(name))
        there = [file.as_posix() for file in model_store.folder_files(folder)]
    except (ValueError, OSError):
        return []
    if not there or config.model_file(name).is_file():
        return []
    said = listed(there if len(there) < 5 else [*there[:3], counted(len(there) - 3, "more file")])
    return [Line("warn", f"The folder of {name} is there already, with {said}. What it holds becomes this model's.",
                 of_save=True)]


# ── the model's other files ──────────────────────────────────────────────────────────────────────────────────────────
# What follows for a file that no longer fits, and what to do.
_STAYS = "The file stays as it is, and a run with it is refused: change it in the model's folder, or delete it there."


def _files_that_no_longer_fit(draft: Draft, name: str, texts: dict, compiled, interval: float, writes: list) -> list[Line]:
    """Each other bounds file and each experiment of the model that does not fit the equations as they stand, or, for the
    first, the longest frame ``interval`` of the model's experiments, by name, with why; an experiment this save, which
    writes the files ``writes``, writes again is none of them. A bounds file it writes holds the scales of this page and no
    more, so a scale that is ranged in one of the others alone is the model's."""
    lines = []
    folder, words = config.model_folder(name), _words(draft)
    for file in model_store.other_files(name, draft.ranges):
        if file.startswith("bounds/"):
            why = _why(lambda: model_store.bounds_trouble({**texts, "name": name}, folder / file, words, interval))
            if why:
                lines.append(Line("warn", f"The bounds file {Path(file).stem} no longer fits. {why} {_STAYS}"))
    rewritten = _own_default(draft)
    anew = {path.with_suffix("") for path in writes}
    ranged = set_models.scales_ranged(path for path in set_models.bounds_files(name) if path.with_suffix("") not in anew)
    for what, path, experiment in _experiments_of(name):
        why = _why(lambda: set_models.cannot_use(experiment, name, compiled, ranged))
        if why and path != rewritten:
            lines.append(Line("warn", f"The {what} {path.stem} no longer fits. {why} {_STAYS}"))
    return lines


def _why(judge) -> str:
    """What ``judge`` says is wrong, or what it raises, in the page's words."""
    try:
        said = judge()
    except ValueError as error:
        said = str(error)
    return in_page_words(said)


def experiment_files(folder: Path) -> list[Path]:
    """The experiments at the top of ``folder``, by name."""
    return sorted(path for path in folder.glob("*.json") if path.is_file()) if folder.is_dir() else []


def _experiments_of(name: str) -> list[tuple[str, Path, experiments.Experiment]]:
    """Each experiment of the model ``name`` that reads, its bench ones last, as (what it is called, its file, itself)."""
    found = []
    for what, place in (("experiment", config.experiments_folder(name)),
                        ("bench experiment", config.bench_experiments_folder(name))):
        for path in experiment_files(place):
            try:
                found.append((what, path, experiments.read_experiment(path, model=name)))
            except Refusal:                                     # nor did it before anything was typed here
                pass
    return found


def _driven_by(experiment) -> set[str]:
    """The drives ``experiment`` gives amplitudes for: those of its own conditions, and those a training draws."""
    drawn = experiment.family.entry_points if experiment.family.kinds else ()
    return {*drawn, *(one.entry_point for condition in experiment.conditions for one in condition.components)}


def _given_otherwise(draft: Draft, texts: dict) -> dict[str, tuple[str, str]]:
    """The drives that the model file of an opened draft and ``texts`` give in different units: each by its name, with the
    unit it was given in and the one it is given in now. Two spellings of one unit are no difference."""
    before = {entry["name"]: drives.given_in(entry) for entry in draft.opened.doc.get("entry_points", ())}
    now = {entry["name"]: drives.given_in(entry) for entry in texts.get("entry_points", ())}
    return {name: (before[name], unit) for name, unit in now.items()
            if name in before and not model_store.one_unit(before[name], unit)}


def _judge_drives_of_files(draft: Draft, texts: dict) -> list[Line]:
    """Why a drive of the model that was opened cannot be given in another unit: files this save does not write hold bare
    numbers in the one it had. Its experiments give its amplitudes in it; and where its scale has another unit then, an
    experiment has a noise or an offset of what it records in that scale, or a bounds file or a cell gives the scale."""
    lines, changed, scales = [], _given_otherwise(draft, texts), _scales_otherwise(draft, texts)
    held = _experiments_of(draft.original) if changed or scales else []
    given_in = {entry["scale"]: drives.given_in(entry) for entry in draft.opened.doc.get("entry_points", ())
                if "scale" in entry}
    for at, entry in enumerate(texts.get("entry_points", ())):
        name, scale = entry["name"], entry.get("scale")
        driving = [(what, path.stem) for what, path, experiment in held
                   if name in changed and name in _driven_by(experiment)]
        if driving:
            before, now = changed[name]
            lines.append(Line("err", f"{name} was given in {before} and is now given in {now}, and {_called(driving)} "
                                     f"{'gives' if len(driving) == 1 else 'give'} its amplitude in {before}. Give it in "
                                     f"{before} again, or save the model under another name.", field="drive", row=at))
        measured = [(what, path.stem) for what, path, experiment in held
                    if scale in scales and _measured_in_units(experiment, (scale,)) and (what, path.stem) not in driving]
        measured += _files_that_give(draft, scale) if scale in scales else []
        if measured:
            before, now = scales[scale]
            back = f"Give {name} in {given_in[scale]} again" if scale in given_in else f"Divide {name} by another scale"
            lines.append(Line("err", f"{scale} was in {before} and is now in {now}, and {_called(measured)} "
                                     f"{'has' if len(measured) == 1 else 'have'} numbers in {before}. {back}, or save the "
                                     f"model under another name.", field="drive", row=at))
    return lines


def _called(files: list[tuple[str, str]]) -> str:
    """``files``, each (what it is, its name), in words: those of one kind together."""
    kinds = dict.fromkeys(what for what, _name in files)
    names = {kind: [name for what, name in files if what == kind] for kind in kinds}
    return listed(f"the {kind}{'s' if len(names[kind]) > 1 else ''} {listed(names[kind])}" for kind in kinds)


def _files_that_give(draft: Draft, scale: str) -> list[tuple[str, str]]:
    """The other bounds files and cells of the opened model that give ``scale`` a number, each (what it is, its name)."""
    folder, found = config.model_folder(draft.original), []
    for file in model_store.other_files(draft.original, draft.ranges):
        what, read, at = (("bounds file", lambda path: file_manager.parse_bounds_file(str(path), strict=False), 1)
                          if file.startswith("bounds/") else ("cell", file_manager.parse_values_file, 2))
        try:
            if scale in read(folder / file)[at]:
                found.append((what, Path(file).stem))
        except (ValueError, OSError):                           # nor does any run read it
            pass
    return found


def _scales_otherwise(draft: Draft, texts: dict) -> dict[str, tuple[str, str]]:
    """The scales that the model file of an opened draft and ``texts`` declare in different units: each by its name, with the
    unit the files' numbers of it are in and the one they would be read in now. Both are told in the units of the files:
    what another unit under the model's name changes is ``_units_changed``'s."""
    words = _units_were(draft)
    before, now = units_of_scales(draft.opened.doc, words), units_of_scales(texts, words)
    return {name: (before[name], unit) for name, unit in now.items()
            if name in before and not (_may_be_a_unit(unit) and model_store.one_unit(before[name], unit))}


def units_of_scales(texts: dict, words: tuple) -> dict[str, str]:
    """The unit each scale of the model of ``texts`` is in, in a model of the units ``words``, a scale that is worked out
    among them."""
    declared = {entry["scale"]: entry["unit"] for entry in texts.get("entry_points", ()) if "scale" in entry}
    return {name: _shown_unit(unit, words) for name, unit in {**declared, **model_store.needed_scales(texts)}.items()}


def _measured_in_units(experiment, scales) -> list[tuple[str, str, str]]:
    """The noises and offsets of ``experiment`` that are numbers in the unit of one of ``scales``, each as (which of the two,
    what is recorded, the scale). One of 0 is 0 in any unit, and one of what has no scale is a number without one."""
    return [(which, channel.expr, channel.scale) for channel in experiment.channels if channel.scale in scales
            for which, number in (("noise", channel.noise), ("offset", channel.offset))
            if not isinstance(number, str) and number != 0]


def _files_in_the_units(draft: Draft) -> list[str]:
    """The files of the opened model that hold numbers in its units and that this save does not write, each by its path in
    the model's folder: every other bounds file and cell, each experiment with a noise or an offset, and each plan that
    names units, which a run by it would read the bounds file in."""
    name, folder = draft.original, config.model_folder(draft.original)
    scales = units_of_scales(draft.opened.doc, _units_were(draft))
    return [*model_store.other_files(name, draft.ranges),
            *(path.relative_to(folder).as_posix() for _what, path, experiment in _experiments_of(name)
              if _measured_in_units(experiment, scales)),
            *(path.relative_to(folder).as_posix() for path in _plans_of(name) if _names_units(path))]


def _plans_of(name: str) -> list[Path]:
    """The run plans of the model ``name``, by name."""
    folder = config.plans_folder(name)
    return sorted(folder.glob("*.txt")) if folder.is_dir() else []


def _names_units(path: Path) -> bool:
    """Whether the run plan ``path`` gives the units a run by it reads the model's files in."""
    try:
        return any(name == "units" for _heading, name in plans.read_plan(path).values)
    except Refusal:                                             # no run goes by it
        return False


def _in_other_units(draft: Draft, texts: dict, experiment) -> str:
    """Why a copy cannot take ``experiment``, which it could record: a bare number of it would mean something else there;
    "" when none would."""
    for name, (before, now) in _given_otherwise(draft, texts).items():
        if name in _driven_by(experiment):
            return f"It gives {name}'s amplitude in {before}, and {name} is now given in {now}."
    were, are = units_of_scales(draft.opened.doc, _units_were(draft)), units_of_scales(texts, _words(draft))
    for which, what, scale in _measured_in_units(experiment, were):
        if scale in are and not model_store.one_unit(were[scale], are[scale]):
            return f"It gives the {which} of {what} in {were[scale]}, and {scale} is now in {are[scale]}."
    return ""


def _own_default(draft: Draft) -> Path | None:
    """The default experiment of the model a draft was opened from, while it is PRISM's own text; None else."""
    path = config.experiments_folder(draft.original) / "default.json"
    first = draft.opened.doc["variables"][0]["name"]
    try:
        text = path.read_text(encoding="utf-8")
        return path if text == _default_text(draft.original, first) else None
    except (OSError, ValueError):
        return None


def _default_text(name: str, variable: str) -> str:
    return experiments.experiment_text(experiments.default_experiment(name, variable))


def _experiments(draft: Draft, name: str, texts: dict, compiled) -> tuple[list, list[Line]]:
    """The experiments a save writes, each (path, text), and what it does not take, said. A copy takes each experiment
    of the original that it can record and whose numbers mean there what they did, under its own name. PRISM's own default
    is written again for a first variable that has another name, and written for a model that would have no experiment,
    without which no training can be set up for it. A file that is there in a folder no model stands in is refused, under
    the model."""
    place, first, writes, lines, stands = config.experiments_folder(name), compiled.var_names[0], {}, [], False
    if draft.original:
        own = _own_default(draft)
        for path in experiment_files(config.experiments_folder(draft.original)):
            if path == own:
                if not _same_model(draft) or first != draft.opened.doc["variables"][0]["name"]:
                    writes[place / path.name] = _default_text(name, first)
                stands = True
            elif _same_model(draft):
                stands = True
            else:
                try:
                    held = experiments.read_experiment(path, model=draft.original)
                    why = (_why(lambda: set_models.cannot_use(held, name, compiled))
                           or _in_other_units(draft, texts, held))
                except Refusal:
                    why = "It does not read as an experiment."
                if why:
                    lines.append(Line("warn", f"The experiment {path.stem} is not copied. {why}", of_save=True))
                else:
                    writes[place / path.name] = experiments.experiment_text(replace(held, model=name))
                    stands = True
    if not stands:
        writes[place / "default.json"] = _default_text(name, first)
    if not _same_model(draft):
        there = next((path.name for path in writes if path.exists()), None)
        if there:
            raise Refusal(f"The folder of {name}, which holds no model, holds an experiment {there}, and it is not written "
                          f"over. Move it away first, or give the model another name.", field="model")
    return list(writes.items()), lines


def _cell_to_copy(draft: Draft, name: str, texts: dict, compiled, given) -> tuple[Path | None, list[Line]]:
    """The original's cell of the name of the ranges, where a copy takes it as it is: one that a person wrote or changed,
    that starts each variable of the copy in its order, gives each parameter a value, is in
    the copy's units, and can be read together with the copy's bounds file, which gives the scales ``given``. None where
    the copy's is made from the usual values, with that said for a person's that does not fit. A number the page has
    otherwise is told: the copy's cell is not made from it."""
    if draft.original is None or _same_model(draft):
        return None, []
    there = [path for path in input_files.listed(config.cells_folder(draft.original))
             if path.stem.casefold() == draft.ranges.casefold()]
    if not there or input_files.is_prisms_own(there[0]):
        return None, []
    try:
        starts = file_manager.parse_values_file(there[0])[0]
        why = model_import.cell_trouble(there[0], name, compiled)
    except (ValueError, OSError):
        starts, why = {}, "It cannot be read."
    if not why and list(starts) != [f"{one}_init" for one in compiled.var_names]:
        why = f"It does not give the starts of {listed(compiled.var_names)}, in that order."
    if not why and _units_changed(draft):
        why = f"Its numbers are in {' '.join(_units_were(draft))}, and the copy's are in {' '.join(_words(draft))}."
    why = why or _cell_beside_ranges(draft, texts, compiled, given, there[0])
    if why:
        return None, [Line("warn", f"The cell {there[0].stem} does not fit the copy, whose own is made from the usual values. "
                                   f"{why}", of_save=True)]
    other = _otherwise_in_the_cell(draft, compiled, given, there[0])
    if not other:
        return there[0], []
    said = listed(other if len(other) < 6 else [*other[:4], counted(len(other) - 4, "more number")])
    return there[0], [Line("warn", f"The copy takes the cell {there[0].stem} as it is, and it holds other numbers than this "
                                   f"page: {said}.", of_save=True)]


def _otherwise_in_the_cell(draft: Draft, compiled, given, cell: Path) -> list[str]:
    """Each usual value that the cell file ``cell`` gives otherwise than the page, with both numbers. Its starts are left
    out: no run reads them."""
    _starts, params, scales, _drives = file_manager.parse_values_file(cell)
    return [f"{one} {_said(held)}, not {_said(typed)}" for one, held, typed in (
        *((one, params[one], draft.params[one]["value"]) for one in compiled.param_names),
        *((one, scales[one], draft.scales[one]["value"]) for one in given)) if held != typed]


def _cell_beside_ranges(draft: Draft, texts: dict, compiled, given, cell: Path) -> str:
    """Why the cell file ``cell`` of the original cannot be read together with the bounds file of a copy, which gives the
    scales ``given``; "" when it can. It is what a run asks (``SimConfig.inject_ground_truth``): a value for each parameter
    and scale, inside its limits, and one for each drive. A scale's value has to be in the unit it had."""
    _starts, params, scales, driven = file_manager.parse_values_file(cell)
    missing = [one for one in given if one not in scales] or [one for one in draft.drives if one not in driven]
    if missing:
        return f"It gives no value for {listed(missing)}, which these ranges give."
    other = _scales_otherwise(draft, texts)
    known = units_of_scales(draft.opened.doc, _units_were(draft))
    for one in given:
        if one in other:
            return f"It gives {one} in {other[one][0]}, and {one} is now in {other[one][1]}."
        if one not in known:
            return f"It gives {one}, which {draft.original} does not have, so its unit is not known."
    for one, value, held in (*((one, params[one], draft.params[one]) for one in compiled.param_names),
                             *((one, scales[one], draft.scales[one]) for one in given)):
        if not held["lo"] <= value <= held["hi"]:
            return f"It gives {one} as {_said(value)}, outside its range here, {_said(held['lo'])} to {_said(held['hi'])}."
    return ""


# ── the save ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def _what_is_written(draft: Draft, name: str, paths: list[Path], cell: Path | None = None) -> Line:
    """What a save writes, by name, several experiments counted, and for a copy the ``cell`` it takes as it is and what
    stays with the original."""
    folder = config.model_folder(name)
    files = [path.relative_to(folder).as_posix() for path in paths]
    kept = [file for file in files if not file.startswith("experiments/")]
    recorded = [file for file in files if file.startswith("experiments/")]
    if not files:
        return Line("ok", _NOTHING)
    said = listed(sorted(kept) + (recorded if len(recorded) < 3 else [counted(len(recorded), "experiment")]))
    if _adds_ranges(draft):
        return Line("ok", f"A save writes one file, {said}. Every other file of {name} stays as it is.")
    if draft.original is None or _same_model(draft):
        return Line("ok", f"A save writes {said}.")
    others = model_store.other_files(draft.original, draft.ranges)
    bounds, cells = ([file for file in others if file.startswith(kind)] for kind in ("bounds/", "cells/"))
    stay = [counted(len(files), what) for what, files in (
        ("other bounds file", bounds), ("other cell", cells), ("plan", _plans_of(draft.original)),
        ("bench experiment", experiment_files(config.bench_experiments_folder(draft.original)))) if files]
    takes = f" It takes the cell {cell.stem} as it is." if cell else ""
    return Line("ok", f"A save makes {name}, a copy of {draft.original}, and writes {said}.{takes} {draft.original} stays as "
                      f"it is" + (f", and keeps {listed(stay)} to itself." if stay else "."))


def _ranges_alone(draft: Draft, parameters, units: dict) -> tuple[Path, str]:
    """The one bounds file a save adds to a model that was used, (path, text); refused under the ranges when its name can
    name no file."""
    path = config.bounds_folder(draft.original) / f"{model_store.ranges_name(draft.ranges)}.json"
    limits = {name: tuple(draft.params[name][key] for key in _LIMITS) for name in parameters}
    scales = {name: tuple(draft.scales[name][key] for key in _LIMITS) for name in _given(draft, units)}
    return path, input_files.bounds_text(limits, scales, draft.drives)


def save_draft(draft: Draft) -> str:
    """Save ``draft`` as ``saved`` does, and return the model's name."""
    return saved(draft)[0]


def saved(draft: Draft) -> tuple[str, bool]:
    """Save ``draft``, and return the model's name and whether a file was written, which none is where nothing has
    changed. It is read as it stands now, and refused, as a ``Refusal`` under the field of the first error, when there
    is one; and again whether a record was made with the model it would write over, since a training may have ended
    while the draft was open. Nothing is changed by a save that is refused or fails."""
    if draft.original is not None:
        draft = replace(draft, used=records.records_of_model(draft.original))
    reading, how = _judge(draft)
    stops = next((line for line in reading.lines if line.kind == "err"), None)
    if stops is not None:
        raise Refusal(stops.sentence, field=stops.field)
    wrote = all(line.sentence != _NOTHING for line in reading.lines)
    if "nothing" in how:
        return draft.original, wrote
    if "alone" in how:
        model_store.write_all([how["alone"]], config.model_folder(draft.original))
        return draft.original, wrote
    model_store.save_user_model(reading.doc, **how)
    return reading.doc["name"], wrote
