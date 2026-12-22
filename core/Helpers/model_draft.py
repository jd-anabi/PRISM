"""A model as the builder's page holds it while it is typed: opened from its files, read, judged, and saved.

    draft = open_draft(name)          a model's own files, as the page's fields; Draft() for a new model
    reading = read_draft(draft)       what the equations hold, what is wrong, and what a save would write
    save_draft(draft)                 the save, refused for whatever the reading calls an error

THE DRAFT holds a model as a person types it, half typed or wrong: texts as they stand, a number None while its field is
blank, a parameter that left the equations with the numbers it had. No window is needed to read or to save one, and a
reading changes nothing of the draft it is handed, so a page may hand a copy to a thread of its own.

THE NUMBERS are in the model's units, a length, a time and a force and whatever else its units file names. A scale keeps
the unit the model file gives it while its numbers are the ones that file gives, and takes the model's units otherwise.

WHAT A SAVE MAY DO. It makes a new model, writes one that was opened, or, under a changed name, makes a copy, with the
experiments the copy can record. Of a model that a record in Records was made with it writes one thing, a bounds file of
a new name: every other file of such a model stays byte for byte. It is refused once the model's file is not the one
that was opened, and for a file that holds what the page has no field for, which a save would drop.

NOTHING IS LOST UNSAID. A reading names each number a save would leave out of a file, each file that no longer fits the
equations, and each range that is still the one PRISM proposed.

The equations are a person's text. They reach the model's reader (``core.Models.user_model``) and nothing else.
"""
from __future__ import annotations

import copy
import hashlib
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

from core import config, experiments
from core.artifacts import used as records
from core.Helpers import file_manager, input_files, model_import, model_store, units as unit_rules
from core.Helpers.model_import import counted, listed
from core.Models import user_model
from core.Models.user_model import ModelParseError
from core.refusals import Refusal

#: The constants an expression may name without typing them, each with its value and its unit.
KNOWN_CONSTANTS = {"k_B": {"value": 1.380649e-23, "unit": "J/K"}}
#: The units a new model starts with: a length, a time and a force.
FIRST_UNITS = ("nm", "ms", "pN")
#: The unit an input of a drive's scale has until another is given.
FIRST_INPUT_UNIT = unit_rules.KELVIN
#: The trial every model is run for before it is saved: its steps, and the seed of its starts and of its noise.
TRIAL_STEPS, TRIAL_SEED = 100, 0

# What a new scale's value is proposed as: for the two every model has, a length and a time a small model runs at with
# every parameter at its proposal; for a temperature, one a cell can have; and 1 of the unit of any other.
_FIRST_SCALES = {"x_scale": (10.0, "nm"), "t_scale": (10.0, "ms")}
_FIRST_TEMPERATURE = 300.0
# The scales every model has, whose names an equation may take for a parameter.
_OWN_SCALES = ("x_scale", "t_scale")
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
    scale and stand in place of what it is worked out from, ``itself``, and why it could not be read, ``trouble``; and
    the units file's ``words``, none where there is no such file."""
    doc: dict
    digest: str
    ranges: str
    names: tuple = ()
    itself: tuple = ()
    trouble: str = ""
    words: tuple = ()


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
    ``proposed`` tells the numbers nobody gave: each by ("params" or "scales", its name), with why, and the numbers."""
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


@dataclass(frozen=True)
class Line:
    """One thing said before a save: ``kind`` "err", which keeps the model from being saved, "warn" or "ok"; the
    ``sentence``; and for an error the ``field`` it is under, a refusal's, and the ``row`` it stands with: the place of a
    variable, a named expression or a drive, the name of a constant, a parameter or a scale, None for no one row. ``part``
    is which of its row's fields it is about where ``field`` does not tell: "name" or "noise" of a variable whose equation
    is not at fault, "value", "lo" or "hi" of a scale."""
    kind: str
    sentence: str
    field: str | None = None
    row: int | str | None = None
    part: str = ""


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
    range; a scale it does not give is blank. A bounds file that does not read leaves the model file's ranges, and a
    model with no such file has them too. A name that is no bounds file's is refused under the ranges, and a model file
    that does not read as the store refuses it."""
    path = config.model_file(name)
    digest, doc = _digest(path), model_store.load_user_model(path)
    stems = ranges_of(name)
    if ranges is None:
        ranges = next((stem for stem in stems if stem.lower() == "default"), stems[0] if stems else "default")
    elif ranges not in stems:
        raise Refusal(f"{doc['name']} has no bounds file named {ranges!r}.", field="ranges")
    limits, scales, drives, trouble = _file_of_ranges(name, ranges) if ranges in stems else (None, None, {}, "")
    words = file_manager.parse_units_file(config.units_file(name)) if config.units_file(name).is_file() else ()
    itself = tuple(entry["scale"] for entry in doc.get("entry_points", ())
                   if "derived" in entry and entry["scale"] in (scales if scales is not None else doc["rescale"]))
    opened = Opened(doc, digest, ranges, (*(limits or ()), *(scales or ())), itself, trouble, words)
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
    return draft


def ranges_of(name: str) -> list[str]:
    """The bounds files of the model ``name``, each by its name without the ending, in order; one name once."""
    return list(dict.fromkeys(file.stem for file in input_files.listed(config.bounds_folder(name))))


def with_ranges(draft: Draft, ranges: str) -> Draft:
    """``draft`` with the ranges, the drives and the name of another bounds file of its model: the limits of each name
    the file gives, and blanks for a scale it does not; the equations and the usual values as they stand on the page. A
    new draft; ``draft`` is not changed."""
    fresh, made = open_draft(draft.original, ranges), copy.deepcopy(draft)
    for part in ("params", "scales"):
        mine, theirs = getattr(made, part), getattr(fresh, part)
        for name, held in theirs.items():
            before = mine.get(name) or dict.fromkeys(_NUMBERS)
            blank = all(held[key] is None for key in _NUMBERS)
            value = held["value"] if blank or before["value"] is None else before["value"]
            mine[name] = {**held, **before, **{key: held[key] for key in _LIMITS}, "value": value}
            made.proposed.pop((part, name), None)
            if (part, name) in fresh.proposed:
                made.proposed[part, name] = fresh.proposed[part, name]
    # The model file is the one first opened, whatever it holds by now: a save is held to that one.
    made.opened = replace(fresh.opened, doc=draft.opened.doc, digest=draft.opened.digest)
    made.ranges, made.drives = fresh.ranges, fresh.drives
    return made


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_of_ranges(name: str, ranges: str) -> tuple:
    """The limits the bounds file ``ranges`` of the model ``name`` gives: those of its parameters and of its scales, each
    name with two, None and None for one whose limits do not read; its drives' two; and why it does not read, when it
    does not, with None for the first two."""
    try:
        path = input_files.named(config.bounds_folder(name), ranges, "ranges")
        parts = file_manager.parse_bounds_file(str(path), strict=False)[:3]
        params, scales, drives = ({one: input_files.two_limits(limits) for one, (_none, limits) in part.items()}
                                  for part in parts)
        if any(None in limits for limits in drives.values()):
            raise ValueError("a drive's limits in it are not two numbers")
    except (ValueError, OSError) as error:
        return None, None, {}, " ".join(str(error).split()).rstrip(".")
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
    model's units; blank for one it does not give, the model file's own for None. One of a model with no such file that
    the model file gives nothing for is left to be proposed."""
    opened = draft.opened
    for name in model_store.needed_scales(opened.doc, opened.itself):
        held = opened.doc["rescale"].get(name)
        value, lo, hi = (None, None, None) if held is None else _in_the_words(held, _words(draft))
        if limits is None:
            if held is not None:
                draft.scales[name] = {"value": value, "lo": lo, "hi": hi}
        elif name not in limits:
            draft.scales[name] = dict.fromkeys(_NUMBERS)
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
def follow_the_value(draft: Draft, part: str, name: str) -> None:
    """The range PRISM proposed for ``name`` of ``part`` ("params" or "scales"), moved to the value it has now; one that a
    person gave, or changed, stays."""
    why, numbers = draft.proposed.get((part, name), ("", {}))
    held = getattr(draft, part)[name]
    if why == _NEW and held["value"] is not None and all(held[key] == numbers[key] for key in _LIMITS):
        held.update(zip(_LIMITS, _proposed_range(part, held["value"])))
        _propose(draft, part, name, _NEW, numbers["unit"])


def _proposed_range(part: str, value: float) -> tuple:
    """The range proposed about ``value``: a parameter's as wide as its value on either side and 1 at the least, a
    scale's from half to twice it."""
    if part == "params":
        return model_store.nd_bounds(value)
    held = model_store.proposed_scale(value, "")
    return held["lo"], held["hi"]


def _propose(draft: Draft, part: str, name: str, why: str, unit: str = "") -> None:
    held = getattr(draft, part)[name]
    draft.proposed[part, name] = (why, {**{key: held[key] for key in _NUMBERS}, "unit": unit})


def _untouched(draft: Draft, name: str, unit: str) -> bool:
    """Whether the scale ``name`` holds what was proposed for it in another unit than ``unit``, value and range."""
    why, numbers = draft.proposed.get(("scales", name), ("", {}))
    return why == _NEW and numbers["unit"] != unit and all(draft.scales[name][key] == numbers[key] for key in _NUMBERS)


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
    """Those of ``names`` whose numbers are still the ones proposed for ``why``: the value of one proposed as a middle,
    the range of any other."""
    keys = ("value",) if why == _MIDDLE else _LIMITS
    return [name for name in names if draft.proposed.get((part, name), ("",))[0] == why and all(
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
        made.update({key: str(entry[key] or "").strip() for key in ("unit", "scale") if key in entry})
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
            why = _start_trouble(name, row.get("init"))
            if why:
                lines.append(Line("err", why, field="init", row=at))
        seen.add(name)
    for at, row in enumerate(draft.intermediates):
        if _blank_row(row, "name", "expr"):
            continue
        if _blank_row(row, "name"):
            lines.append(Line("err", f"The named expression in row {at + 1} has no name.", field="expression"))
        elif _blank_row(row, "expr"):
            lines.append(Line("err", f"{row['name'].strip()} stands for nothing yet.", field="expression"))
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
    if name not in in_equations:
        return f"No equation names {name}, so its drive would do nothing. Write {name} in an equation, or take the " \
               f"drive away."
    if "scale" not in entry:
        return ""
    if _blank_row(entry, "scale"):
        return f"The scale {name} is divided by has no name."
    if "derived" in entry and _blank_row(entry["derived"], "expr"):
        return f"The scale {name} is divided by has no expression yet."
    units = [(name, entry.get("unit")), *((entry.get("derived") or {}).get("inputs") or {}).items()]
    return next((why for why in (_unit_trouble(what, unit) for what, unit in units) if why), "")


def _unit_trouble(what: str, unit) -> str:
    """Why ``unit`` is no unit to give ``what`` in, "" when it is one."""
    if not str(unit or "").strip():
        return f"{what} has no unit."
    try:
        unit_rules.dimension(unit)
    except ValueError:
        return f"{what} is given in {unit}, which is no unit."
    return ""


# Where the reader of the equations names a part of the model in what it refuses, and the field that part stands under.
_PLACES = ((re.compile(r"^(?:d(\w+)/dt|D of (\w+))"), "variables"), (re.compile(r"ntermediates? '(\w+)'"), "intermediates"),
           (re.compile(r"ntry point '(\w+)'"), "entry_points"), (re.compile(r"constant '(\w+)'"), "constants"))
# The reader speaks of the parts as the model file does; a page calls each by the name it has there.
_WORDS = tuple((re.compile(pattern, re.DOTALL), words) for pattern, words in (
    (r"^(.+?): could not parse '.*$", r"\1: this cannot be read. Look for a bracket that is not closed, a sign with "
                                      r"nothing after it, or two names with no sign between them."),
    (r"^d(\w+)/dt:", r"The equation of \1:"), (r"^D of (\w+):", r"The noise of \1:"),
    (r"\bd(\w+)/dt\b", r"the equation of \1"), (r"\bD of (\w+)\b", r"the noise of \1"),
    (r"Derived scale of entry point", "The scale of the drive"), (r"derived scale of entry point", "scale of the drive"),
    (r"\ba derived scale\b", "a drive's scale"), (r"\bderived scales?\b", "scale of a drive"),
    (r"Intermediate", "Named expression"), (r"\ban intermediate\b", "a named expression"),
    (r"intermediate", "named expression"), (r"^Entry point", "The drive"), (r"\ban entry point\b", "a drive"),
    (r"entry point", "drive"), (r"\bdrift", "equation"), (r"state variable", "variable")))


def _placed(refused: ModelParseError, draft: Draft) -> Line:
    """What the reader of the equations refused, in the page's words, with the row it stands under."""
    message = str(refused)
    said = message
    for pattern, words in _WORDS:
        said = pattern.sub(words, said)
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
def _is_a(word: str, unit: str) -> bool:
    """Whether ``word`` is a unit of the kind of ``unit``."""
    try:
        return unit_rules.dimension(word) == unit_rules.dimension(unit)
    except ValueError:
        return False


def _words(draft: Draft) -> tuple:
    """The words of the draft's units file: as the file it was opened from has them while they are the same words."""
    words = tuple(str(word).strip() for word in (*draft.units, *draft.more_units) if str(word).strip())
    opened = draft.opened.words if draft.opened else ()
    return opened if sorted(words) == sorted(opened) else words


def _judge_units(draft: Draft) -> list[Line]:
    """Why the draft's units are not a length, a time and, where it has one, a force."""
    for word, (kind, unit) in zip(draft.units, _KINDS):
        word = str(word or "").strip()
        if not word and kind != "force":
            return [Line("err", f"The model has no unit of {kind}. Choose one, such as {'nm' if kind == 'length' else 'ms'}.",
                         field="units")]
        if word and not _is_a(word, unit):
            return [Line("err", f"{word} is no unit of {kind}.", field="units")]
    if draft.opened and draft.drives and model_store.units_change(draft.opened.words, _words(draft)):
        return [Line("err", f"The units stay {' '.join(draft.opened.words)}: the limits these ranges give the drives, "
                            f"{listed(draft.drives)}, carry no unit, so they cannot be converted.", field="units")]
    return []


def _shown_unit(unit: str, words: tuple) -> str:
    """The unit a value in ``unit`` is in, in a model of the units ``words``; ``unit`` where they cannot hold it."""
    try:
        return unit_rules.cell_unit(unit, words)
    except ValueError:
        return unit


def _judge_drive_units(draft: Draft, texts: dict) -> list[Line]:
    """Why a drive cannot be used in the draft's units: it is given in a unit they cannot express, or its scale reads a
    number they give in another unit; and so for a constant."""
    words, lines = _words(draft), []
    no_force = not str(draft.units[2] or "").strip()

    def held(unit) -> bool:
        try:
            unit_rules.cell_unit(unit, words)
        except ValueError:
            return False
        return True

    why = ("the model has no unit of force. Choose one under Units." if no_force else
           "a model's units are a length, a time and a force.")
    for at, entry in enumerate(texts.get("entry_points", ())):
        name, inputs = entry["name"], entry.get("derived", {}).get("inputs", {})
        unheld = next((one for one in ((name, entry.get("unit")), *inputs.items()) if one[1] and not held(one[1])), None)
        other = next((one for one in inputs.items() if held(one[1]) and not unit_rules.same_unit(
            one[1], unit_rules.cell_unit(one[1], words))), None)
        if unheld:
            lines.append(Line("err", f"{unheld[0]} is given in {unheld[1]}, and {why}", field="drive", row=at))
        elif other and entry["scale"] not in _itself(draft):
            lines.append(Line("err", f"{other[0]} is read in {unit_rules.cell_unit(other[1], words)}, the model's own "
                                     f"unit for it, so it cannot be given in {other[1]}.", field="drive", row=at))
    for name, constant in texts.get("constants", {}).items():
        if not lines and not held(constant["unit"]):
            lines.append(Line("err", f"The constant {name} is in {constant['unit']}, and {why}", field="units"))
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
            lines.append(Line("err", f"The range of {name} must go up: it is {_said(lo)} to {_said(hi)}.",
                              field="param_min", row=name))
        elif held.get("box") == "log" and lo <= 0:
            lines.append(Line("err", f"{name} is read on a log scale, so its lower limit must be above 0: it is "
                                     f"{_said(lo)}.", field="param_min", row=name))
        elif not lo <= value <= hi:
            said = f"The usual value of {name}, {_said(value)}, is outside its range, {_said(lo)} to {_said(hi)}."
            lines.append(Line("warn", said) if ranges_alone else Line("err", said, field="param_value", row=name))
    return lines


def _judge_scales(draft: Draft, units: dict, *, ranges_alone: bool) -> list[Line]:
    """The same for the scales, ``units`` giving each its unit. One with nothing given is left out of the ranges, which
    only the two every model has may not be. Ranges alone hold no usual value, so there one that is blank is no error."""
    lines = []
    for name in units:
        held = draft.scales[name]
        value, lo, hi = (held[key] for key in _NUMBERS)
        why, part = "", "lo"
        blank = next((key for key in (_LIMITS if ranges_alone else _NUMBERS) if not _finite(held[key])), None)
        if all(number is None for number in (value, lo, hi)):
            why, part = f"{name} needs a usual value and a range." if name in _OWN_SCALES else "", "value"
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
        elif name == "t_scale" and _is_a(units[name], "s"):
            why, part = model_store.t_scale_top_problem(_in_seconds(hi, units[name])) or "", "hi"
        if why:
            lines.append(Line("err", why, field="scale", row=name, part=part))
    return lines


def _in_seconds(value: float, unit: str) -> float:
    return float(config.unit_registry().Quantity(float(value), unit).to("s").magnitude)


def _given(draft: Draft, names) -> list[str]:
    """Those of the scales ``names`` that have numbers."""
    return [name for name in names if any(draft.scales[name][key] is not None for key in _NUMBERS)]


def _document(draft: Draft, name: str, texts: dict, parameters, units: dict) -> dict:
    """The model of a draft without an error as the store takes it. It is the document the draft was opened from where
    nothing of it changed, so that its file is not written again for the order of its keys; and a scale whose numbers
    did not change keeps the unit the file gives it."""
    own, words = draft.opened.doc if draft.opened else {}, _words(draft)
    scales = {}
    for scale in _given(draft, units):
        numbers, before = {key: draft.scales[scale][key] for key in _NUMBERS}, own.get("rescale", {}).get(scale)
        same = before is not None and _in_the_words(before, words) == tuple(numbers.values())
        scales[scale] = dict(before) if same else {**numbers, "unit": units[scale]}
    made = {"schema_version": model_store.SCHEMA_VERSION, "name": name, **texts,
            "params": {one: {key: draft.params[one][key] for key in (*_NUMBERS, "box")} for one in parameters},
            "rescale": scales}
    return own if made == own else made


# ── the reading ──────────────────────────────────────────────────────────────────────────────────────────────────────
def read_draft(draft: Draft) -> Reading:
    """What ``draft`` holds and what is wrong with it. ``draft`` is not changed, and nothing is written."""
    return _judge(draft)[0]


def _judge(draft: Draft) -> tuple[Reading, list]:
    """The reading of ``draft``, and the files a save would write beside those the store writes, each (path, text)."""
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
        return Reading(False, _ordered(lines), draft, **found), []

    words = _words(draft)
    units = {one: _shown_unit(unit, words) for one, unit in model_store.needed_scales(texts, _itself(draft)).items()}
    _fill(draft, compiled.param_names, units)
    found.update(parameters=tuple(compiled.param_names), scales=tuple(units), scale_units=units)
    in_words = _judge_units(draft)
    lines += in_words or _judge_drive_units(draft, texts)
    lines += _judge_params(draft, compiled.param_names, ranges_alone=adds_ranges)
    lines += _judge_scales(draft, units, ranges_alone=adds_ranges)
    lines.append(Line("ok", f"The equations read: {counted(len(compiled.var_names), 'variable')}, "
                            f"{counted(len(compiled.param_names), 'parameter')} and "
                            f"{counted(len(compiled.entry_points), 'drive')}. A recording measures "
                            f"{compiled.var_names[0]}."))
    doc, also = None, []
    if not any(line.kind == "err" for line in lines):
        doc = _document(draft, name, texts, compiled.param_names, units)
        lines += _judge_trial(draft, compiled, doc, units)
        try:
            if adds_ranges:
                writes, doc = [_ranges_alone(draft, compiled.param_names, units)], draft.opened.doc
            else:
                also, said = _experiments(draft, name, compiled)
                lines += said
                writes = model_store.writes_of_save(doc, ranges=draft.ranges, units=words, drives=draft.drives)[1]
            lines.append(_what_is_written(draft, name, [path for path, _text in (*writes, *also)]))
            also = also if not adds_ranges else writes
        except Refusal as refused:
            lines.append(Line("err", refused.message, field=refused.field or "model"))
        except ValueError as error:                             # a rule of the store's own that nothing above foresaw
            lines.append(Line("err", str(error), field="model"))
    lines += _attention(draft, compiled.param_names, units, texts, name)
    if not adds_ranges and name == draft.original:
        lines += _files_that_no_longer_fit(draft, name, texts, compiled)
    if any(line.kind == "err" for line in lines):
        doc = None
    return Reading(True, _ordered(lines), draft, doc=doc, **found), also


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
                                 f"this page has no field for, and a save would drop it.", field="model"))
    elif draft.original and _file_now(draft) != draft.opened.digest:
        how = "has changed" if _file_now(draft) else "is gone"
        lines.append(Line("err", f"The file of {draft.original} {how} since it was opened here, so nothing is saved. Go "
                                 f"back to your models and open it again.", field="model"))
    elif not name:
        lines.append(Line("err", "The model has no name yet.", field="model"))
    elif not _same_model(draft):
        try:
            model_store.new_model_name(name)
        except Refusal as refused:
            lines.append(Line("err", refused.message, field="model"))
    elif draft.used and not _adds_ranges(draft):
        lines.append(Line("err", f"{used_sentence(draft)} Save it under another name, or give it ranges of a new name.",
                          field="model"))
    elif draft.used and _changed_beside_ranges(draft):
        lines.append(Line("err", f"{used_sentence(draft)} Only ranges can be added to it: save the other changes under "
                                 f"another name.", field="model"))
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


def _file_now(draft: Draft) -> str:
    """The digest of the model file the draft was opened from, as it is now; "" when it is gone."""
    try:
        return _digest(config.model_file(draft.original))
    except OSError:
        return ""


def _changed_beside_ranges(draft: Draft) -> bool:
    """Whether something of an opened draft but its ranges is not what the model's file gives."""
    doc, texts = draft.opened.doc, _texts(draft)
    return any((doc.get(part) or None) != (texts.get(part) or None)
               for part in ("variables", "intermediates", "entry_points", "constants")) or any(
        (held["value"], held["box"]) != (draft.params[name]["value"], draft.params[name]["box"])
        for name, held in doc["params"].items() if name in draft.params) or bool(
        model_store.units_change(draft.opened.words, _words(draft)))


def _units_held(draft: Draft) -> str:
    """Why the units of ``draft`` stay as they are: how many other files hold numbers in them, or drives whose limits
    carry none; "" when they may change, or have changed already, which is then what is wrong."""
    if not draft.opened or model_store.units_change(draft.opened.words, _words(draft)):
        return ""
    others = model_store.other_files(draft.original, draft.ranges) if _same_model(draft) else ()
    if others:
        return (f"{len(others)} {'file holds' if len(others) == 1 else 'files hold'} numbers in these units, so they "
                f"stay. Save the model under another name to give it others.")
    if draft.drives:
        return f"The limits of the drives, {listed(draft.drives)}, carry no unit, so the units stay."
    return ""


def _judge_trial(draft: Draft, compiled, doc: dict, units: dict) -> list[Line]:
    """The trial of the model: ``TRIAL_STEPS`` steps, undriven, at the usual values, of the finest step its time scale
    reaches, in double precision on the processor, the starts and the noise from a fixed seed. Every state must be a
    number in single precision too, the precision of a simulation: a path past its largest number is finite here and
    infinite there."""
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
        step = config.DT_EXP_S / _in_seconds(draft.scales["t_scale"]["hi"], units["t_scale"])
        path = stepping.integrate(compiled, starts, torch.tensor(values, dtype=torch.float64), TRIAL_STEPS, step,
                                  normals=normals, corrected=False)[0]
    except Exception as error:                                  # noqa: BLE001 -- any numeric failure is the model's
        return [Line("err", f"A trial of {TRIAL_STEPS} steps cannot be run: {str(error).rstrip('.')}. {look}",
                     field="equation")]
    ran_away = ~torch.isfinite(path.to(torch.float32))
    if bool(ran_away.any()):
        at = int(ran_away.any(dim=0).nonzero()[0])
        which = compiled.var_names[int(ran_away[:, at].nonzero()[0])]
        return [Line("err", f"A trial of {TRIAL_STEPS} steps at the finest step does not stay finite: {which} is no "
                            f"number any more after step {at}. {look}", field="equation")]
    return [Line("ok", f"A trial of {TRIAL_STEPS} steps at the finest step stays finite, and the upper limit of t_scale is "
                       f"under {_said(model_store.T_SCALE_TOP_S)} s, the most a run can take.")]


def _attention(draft: Draft, parameters, units: dict, texts: dict, name: str) -> list[Line]:
    """What a person should know before a save, though nothing stops it."""
    lines, opened = [], draft.opened
    new = [*_still_proposed(draft, "params", parameters, _NEW), *_still_proposed(draft, "scales", units, _NEW)]
    if new:
        have = "has the range" if len(new) == 1 else "have the ranges"
        lines.append(Line("warn", f"{listed(new)} still {have} PRISM proposed. A training searches the whole of a range: "
                                  f"make each the one you mean."))
    middle = [*_still_proposed(draft, "params", parameters, _MIDDLE), *_still_proposed(draft, "scales", units, _MIDDLE)]
    if middle:
        lines.append(Line("warn", f"The model file gives no usual value for {listed(middle)}: the middle of the range is "
                                  f"proposed."))
    given = _given(draft, units)
    for entry in texts.get("entry_points", ()):
        inputs = entry.get("derived", {}).get("inputs")
        needs = [entry["scale"]] if entry.get("scale") in units else list(inputs or ())
        missing = [one for one in needs if one not in given]
        if missing:
            lines.append(Line("warn", f"These ranges do not give {listed(missing)}, so a run with them cannot use the "
                                      f"drive {entry['name']}."))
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
                                  f"{listed(word for word in draft.units if word)}, as its model file gives them."))
    if draft.drives:
        lines.append(Line("ok", f"The limits {opened.ranges} gives its drives, {listed(draft.drives)}, are kept as they "
                                f"are."))
    if not _adds_ranges(draft):
        kept = {*parameters, *given}
        held = {*opened.doc["params"], *opened.doc["rescale"], *(() if _new_ranges(draft) else opened.names)}
        left = [one for one in dict.fromkeys((*opened.doc["params"], *opened.doc["rescale"], *opened.names))
                if one in held and one not in kept]
        if left:
            lines.append(Line("warn", f"The files of {draft.original} give {listed(left)}, which nothing here uses: a "
                                      f"save leaves {'it' if len(left) == 1 else 'them'} out."))
    return lines


# ── the model's other files ──────────────────────────────────────────────────────────────────────────────────────────
def _files_that_no_longer_fit(draft: Draft, name: str, texts: dict, compiled) -> list[Line]:
    """Each other bounds file and each experiment of the model that does not fit the equations as they stand, by name,
    with why; an experiment this save writes again is none of them."""
    lines = []
    folder, words = config.model_folder(name), _words(draft)
    for file in model_store.other_files(name, draft.ranges):
        if file.startswith("bounds/"):
            why = _why(lambda: model_store.bounds_trouble({**texts, "name": name}, folder / file, words))
            if why:
                lines.append(Line("warn", f"The bounds file {Path(file).stem} no longer fits. {why}"))
    rewritten = _own_default(draft)
    for what, place in (("experiment", config.experiments_folder(name)),
                        ("bench experiment", config.bench_experiments_folder(name))):
        for path in _experiment_files(place):
            try:
                experiment = experiments.read_experiment(path, model=name)
            except Refusal:                                     # it did not read before either
                continue
            why = _why(lambda: model_import.experiment_trouble(experiment, name, compiled))
            if why and path != rewritten:
                lines.append(Line("warn", f"The {what} {path.stem} no longer fits. {why}"))
    return lines


def _why(judge) -> str:
    """What ``judge`` says is wrong, or what it raises, in the page's words."""
    try:
        said = judge()
    except ValueError as error:
        said = str(error)
    for pattern, words in _WORDS:
        said = pattern.sub(words, said)
    return said


def _experiment_files(folder: Path) -> list[Path]:
    """The experiments at the top of ``folder``, by name."""
    return sorted(path for path in folder.glob("*.json") if path.is_file()) if folder.is_dir() else []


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


def _experiments(draft: Draft, name: str, compiled) -> tuple[list, list[Line]]:
    """The experiments a save writes, each (path, text), and what it does not take, said. A copy takes each experiment
    of the original that it can record, under its own name. PRISM's own default is written again for a first variable
    that has another name, and written for a model that would have no experiment, without which no training can be set up
    for it. A file that is there in a folder no model stands in is refused, under the model."""
    place, first, writes, lines, stands = config.experiments_folder(name), compiled.var_names[0], {}, [], False
    if draft.original:
        own = _own_default(draft)
        for path in _experiment_files(config.experiments_folder(draft.original)):
            if path == own:
                if not _same_model(draft) or first != draft.opened.doc["variables"][0]["name"]:
                    writes[place / path.name] = _default_text(name, first)
                stands = True
            elif _same_model(draft):
                stands = True
            else:
                try:
                    held = experiments.read_experiment(path, model=draft.original)
                    why = _why(lambda: model_import.experiment_trouble(held, name, compiled))
                except Refusal:
                    why = "It does not read as an experiment."
                if why:
                    lines.append(Line("warn", f"The experiment {path.stem} is not copied. {why}"))
                else:
                    writes[place / path.name] = experiments.experiment_text(replace(held, model=name))
                    stands = True
    if not stands:
        writes[place / "default.json"] = _default_text(name, first)
    if not _same_model(draft):
        there = next((path.name for path in writes if path.exists()), None)
        if there:
            raise Refusal(f"The folder of {name}, which holds no model, holds an experiment {there}, and it is not written "
                          f"over. Move it away first, or choose another name.", field="model")
    return list(writes.items()), lines


# ── the save ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def _what_is_written(draft: Draft, name: str, paths: list[Path]) -> Line:
    """What a save writes, by name, several experiments counted, and for a copy what stays with the original."""
    folder = config.model_folder(name)
    files = [path.relative_to(folder).as_posix() for path in paths]
    kept = [file for file in files if not file.startswith("experiments/")]
    recorded = [file for file in files if file.startswith("experiments/")]
    if not files:
        return Line("ok", "Nothing has changed, so a save writes no file.")
    said = listed(sorted(kept) + (recorded if len(recorded) < 3 else [counted(len(recorded), "experiment")]))
    if _adds_ranges(draft):
        return Line("ok", f"A save writes one file, {said}. Every other file of {name} stays as it is.")
    if draft.original is None or _same_model(draft):
        return Line("ok", f"A save writes {said}.")
    others = [file for file in model_store.other_files(draft.original, draft.ranges) if file.startswith("bounds/")]
    plans = config.plans_folder(draft.original)
    stay = [counted(len(files), what) for what, files in (
        ("other bounds file", others), ("plan", list(plans.glob("*.txt")) if plans.is_dir() else []),
        ("bench experiment", _experiment_files(config.bench_experiments_folder(draft.original)))) if files]
    return Line("ok", f"A save makes {name}, a copy of {draft.original}, and writes {said}. {draft.original} stays as it "
                      f"is" + (f", and keeps {listed(stay)} to itself." if stay else "."))


def _ranges_alone(draft: Draft, parameters, units: dict) -> tuple[Path, str]:
    """The one bounds file a save adds to a model that was used, (path, text); refused under the ranges when its name can
    name no file."""
    path = config.bounds_folder(draft.original) / f"{model_store.ranges_name(draft.ranges)}.json"
    limits = {name: tuple(draft.params[name][key] for key in _LIMITS) for name in parameters}
    scales = {name: tuple(draft.scales[name][key] for key in _LIMITS) for name in _given(draft, units)}
    return path, input_files.bounds_text(limits, scales, draft.drives)


def save_draft(draft: Draft) -> str:
    """Save ``draft``, and return the model's name. It is read as it stands now, and refused, as a ``Refusal`` under the
    field of the first error, when there is one; and again whether a record was made with the model it would write over,
    since a training may have ended while the draft was open. Nothing is changed by a save that is refused or fails."""
    if draft.original is not None:
        draft = replace(draft, used=records.records_of_model(draft.original))
    reading, also = _judge(draft)
    stops = next((line for line in reading.lines if line.kind == "err"), None)
    if stops is not None:
        raise Refusal(stops.sentence, field=stops.field)
    if _adds_ranges(draft):
        (path, text), = also
        file_manager.atomic_write_text(path, text)
        return draft.original
    model_store.save_user_model(reading.doc, ranges=draft.ranges, units=_words(draft), drives=draft.drives, also=also)
    return reading.doc["name"]
