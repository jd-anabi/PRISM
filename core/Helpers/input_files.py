"""Bounds, cells and units files as JSON: how they are read and written, and which of them PRISM may write over.

Each of the three kinds is read in two formats, told by the file's ending: text, whose readers are in ``file_manager``,
and JSON, whose readers are here, and which give the same values. PRISM writes JSON; a person may type either.

    {"parameters": {"k": [0.01, 5.0]}, "scales": {"x_scale": [10.0, 100.0]}, "drives": {}}                  bounds
    {"initial": {"x_init": 0.0}, "parameters": {"k": 0.8}, "scales": {"x_scale": 62.14}, "drives": {}}      a cell
    {"units": ["nm", "ms", "pN", "kHz"]}                                                                    units

``drives`` may be left out. The order of the entries is kept, since a simulation takes its parameters by their column.

WHY STRICT. Python's own reader takes a name given twice (it keeps the last), NaN, and true where a number belongs,
each without a word, and any of them would change what is trained. Each is refused with the file and the place, as a line
of a text bounds file that cannot be read is.

ONE NAME, ONE FILE. ``wide.txt`` beside ``wide.json`` leaves nobody knowing which is meant, so a name that stands in
both formats is refused wherever it is read, naming both (``refuse_two_formats``, ``named``).

WHOSE FILE IT IS. Each file PRISM writes ends with ``written_by_prism``, a digest of the rest of it. A reader ignores
it. ``may_write`` reads it: a file without it, or that it no longer fits, was typed or changed by hand, and PRISM writes
over such a file only when it holds the very values to be written.

STANDARD LIBRARY ONLY, but for the text readers, imported where they are used: ``file_manager`` imports this module.
"""
import hashlib
import json
import math
import re
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from core.refusals import Refusal

#: The key of the digest PRISM writes into its own files.
STAMP = "written_by_prism"
#: The endings of the two formats, the one PRISM writes first.
_JSON, _TEXT = ".json", ".txt"
#: A name as the text readers know one, and a unit: one word, with no power, which the text reader cuts off.
_NAME = re.compile(r"\w+")
_UNIT = re.compile(r"[^\s^]+")
#: The most of a value a refusal shows.
_SAID_AT_MOST = 60
#: What is wrong with a parameter's limits, by its name.
NOT_NUMBERS_TEXT = "The limits of {} must both be numbers."
CROSSED_TEXT = "The lower limit of {}, {:g}, must be less than its upper limit, {:g}."


@dataclass(frozen=True)
class _Kind:
    """One kind of file: the key it is refused under, which is also its name in a sentence; its parts, in the order its
    text reader gives them; and what it holds, in words. Every part but ``drives`` must be there."""
    field: str
    parts: tuple[str, ...]
    holds: str


_BOUNDS = _Kind("bounds", ("parameters", "scales", "drives"),
                "a bounds file holds 'parameters' and 'scales', and may hold 'drives'")
_CELL = _Kind("cell", ("initial", "parameters", "scales", "drives"),
              "a cell file holds 'initial', 'parameters' and 'scales', and may hold 'drives'")
_UNITS = _Kind("units", ("units",), "a units file holds 'units' alone")


# ── the text PRISM writes ────────────────────────────────────────────────────────────────────────────────────────────
def bounds_text(parameters: Mapping, scales: Mapping, drives: Mapping) -> str:
    """The text of a bounds file, to be written as UTF-8: each part a mapping of a name to its two limits, in its order.
    What ``read_json_bounds`` would refuse is refused here, under the bounds."""
    return _text(_BOUNDS, {part: {name: _plain(limits) for name, limits in held.items()}
                           for part, held in zip(_BOUNDS.parts, (parameters, scales, drives))})


def cell_text(initial: Mapping, parameters: Mapping, scales: Mapping, drives: Mapping) -> str:
    """The text of a cell file, to be written as UTF-8: each part a mapping of a name to its number, in its order. What
    ``read_json_values`` would refuse is refused here, under the cell."""
    return _text(_CELL, {part: {name: _plain(value) for name, value in held.items()}
                         for part, held in zip(_CELL.parts, (initial, parameters, scales, drives))})


def units_text(tokens) -> str:
    """The text of a units file, to be written as UTF-8, its units in the order given. What ``read_json_units`` would
    refuse is refused here, under the units, one text in place of the list among it: its letters are not its units."""
    return _text(_UNITS, {"units": tokens if tokens is None or isinstance(tokens, str) else list(tokens)})


def _plain(value):
    """A number as the float JSON writes in full, and a list of them as such a list. Whatever is no number a float holds
    (None, a truth value, a text, a whole number past any float) as it is, for the reader's rule to refuse."""
    if isinstance(value, (list, tuple)):
        return [_plain(one) for one in value]
    if isinstance(value, (bool, str)):
        return value
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return value


def _text(kind: _Kind, document: dict) -> str:
    """``document`` with its digest, as text laid out to be read and edited: a line for each entry, a parameter's limits
    on one line. Held to the reader's own rules first, so that nothing is written that could not be read back."""
    _values(kind, _Object(document), f"This {kind.field} file cannot be written")
    said = []
    for part, held in {**document, STAMP: _digest(document)}.items():
        body = json.dumps(held, ensure_ascii=False)
        if isinstance(held, dict) and held:
            entries = (f"    {json.dumps(name, ensure_ascii=False)}: {json.dumps(value)}"
                       for name, value in held.items())
            body = "{\n" + ",\n".join(entries) + "\n  }"
        said.append(f'  "{part}": {body}')
    return "{\n" + ",\n".join(said) + "\n}\n"


def _digest(document: Mapping) -> str:
    """The sha256 of ``document`` without its own digest, as JSON with no white space. Its keys are not sorted: the
    order of the parameters decides each one's column, so a file whose entries were put in another order by hand is
    another file."""
    rest = {key: value for key, value in document.items() if key != STAMP}
    return hashlib.sha256(json.dumps(rest, separators=(",", ":")).encode("ascii")).hexdigest()


# ── the reading ──────────────────────────────────────────────────────────────────────────────────────────────────────
def read_json_bounds(path, *, strict: bool = True, data: "bytes | None" = None) -> tuple:
    """The JSON bounds file ``path`` as ``file_manager.parse_bounds_file`` gives a text one: the parameters, the scales
    and the drives, each ``{name: (None, (lo, hi))}`` in the file's order, and no units, which this format has no place
    for. A ``Refusal`` under the bounds names the file and the place at fault.

    ``strict=False`` reads the file as it stands, for a page that shows a broken file so that it can be mended: a name
    at fault keeps its place with no limits, ``(None, ())``, as a line of a text file whose limits are not two does, so
    that the page has a blank row to show and nothing is built without that name. All else is refused as it always is:
    a part misspelt or missing, a name under two parts, text that is not JSON."""
    return (*_values(_BOUNDS, _document(_BOUNDS, path, data), _unread(_BOUNDS, path), strict=strict), ())


def read_json_values(path, *, data: "bytes | None" = None) -> tuple:
    """The JSON cell file ``path`` as ``file_manager.parse_values_file`` gives a text one: the initial conditions, the
    parameters, the scales and the drives, each ``{name: number}`` in the file's order. A ``Refusal`` under the cell
    names the file and the place at fault."""
    return _values(_CELL, _document(_CELL, path, data), _unread(_CELL, path))


def read_json_units(path, *, data: "bytes | None" = None) -> tuple:
    """The units of the JSON units file ``path``, in its order. A ``Refusal`` under the units names the file and what is
    at fault."""
    return _values(_UNITS, _document(_UNITS, path, data), _unread(_UNITS, path))


class _Object(dict):
    """A JSON object, remembering each key it was given more than once."""
    twice: tuple = ()

    @classmethod
    def of(cls, pairs):
        made, seen = cls(pairs), [key for key, _value in pairs]
        made.twice = tuple(key for key in made if seen.count(key) > 1) if len(made) < len(seen) else ()
        return made


def _unread(kind: _Kind, path) -> str:
    """How a refusal of the file ``path`` opens."""
    return f"The {kind.field} file {Path(path).name!r} cannot be read"


def _refused(kind: _Kind, opening: str, place: str, why: str) -> Refusal:
    """The refusal that opens with ``opening``, names the place at fault ("" for the file whole) and says why."""
    return Refusal(f"{opening}{f' at {place}' if place else ''}: {why}.", field=kind.field)


def _said(value) -> str:
    """A value as a file gives it, cut short: true, "0.8", NaN, [5]; one no file can give, a writer's, by its words."""
    said = json.dumps(value, ensure_ascii=False, default=str)
    return said if len(said) <= _SAID_AT_MOST else said[:_SAID_AT_MOST - 3] + "..."


def _document(kind: _Kind, path, data: "bytes | None" = None):
    """What the JSON file ``path`` holds, its objects as ``_Object``: ``data``, where its bytes were read already. The
    byte-order mark Notepad can write at a file's start is read past, as it is in the text formats."""
    if data is None:
        from .file_manager import read_bytes
        data = read_bytes(path)
    opening = _unread(kind, path)
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise _refused(kind, opening, "", "it is not UTF-8 text; save it as UTF-8") from None
    try:
        return json.loads(text, object_pairs_hook=_Object.of)
    except json.JSONDecodeError as error:
        raise _refused(kind, opening, *_not_json(text, error)) from None
    except ValueError:                           # the one other: a whole number of more digits than Python reads
        raise _refused(kind, opening, "", "a number in it has more digits than can be read") from None
    except RecursionError:
        raise _refused(kind, opening, "", "its parts stand too deep inside one another") from None


def _not_json(text: str, error: json.JSONDecodeError) -> tuple[str, str]:
    """The place where ``text`` stops being JSON, and why. A comma left after the last entry is named at its own place:
    Python's reader stops at the bracket after it, which may stand lines below."""
    at, why = error.pos, f"this is not JSON ({error.msg})"
    before = text[:at].rstrip()
    if before.endswith(",") and text[at:at + 1] in ("}", "]"):
        at, why = len(before) - 1, "no comma may stand after the last entry"
    return f"line {text.count(chr(10), 0, at) + 1}, column {at - text.rfind(chr(10), 0, at)}", why


def _values(kind: _Kind, document, opening: str, *, strict: bool = True) -> tuple:
    """What ``document`` holds, by the rules of ``kind``: its units, or each of its parts as an ordered mapping. A
    refusal opens with ``opening``. With ``strict`` off, a bounds file's name at fault is kept with no limits."""
    if not isinstance(document, _Object):
        raise _refused(kind, opening, "", f"{kind.holds}, not {_said(document)}")
    if document.twice:
        raise _refused(kind, opening, repr(document.twice[0]), "it is given twice")
    for part in document:
        if part not in kind.parts and part != STAMP:
            raise _refused(kind, opening, repr(part), kind.holds)
    for part in kind.parts:
        if part not in document and part != "drives":
            raise _refused(kind, opening, "", f"{part!r} is missing; {kind.holds}")
    if kind is _UNITS:
        return _units(document["units"], opening)
    take = _limits if kind is _BOUNDS else _number
    read = {part: _entries(kind, part, document.get(part, _Object()), take, opening, strict) for part in kind.parts}
    for name in read["parameters"]:
        if name in read["scales"]:               # each part has its own reader downstream, so both would be used
            raise _refused(kind, opening, repr(name), "it is given under both 'parameters' and 'scales'")
    return tuple(read.values())


def _entries(kind: _Kind, part: str, held, take: Callable, opening: str, strict: bool) -> OrderedDict:
    """The entries of one part, in its order, each value read by ``take``, which raises a ValueError saying why it is
    not one: refused, naming the entry, or with ``strict`` off kept with no limits."""
    if not isinstance(held, dict):
        raise _refused(kind, opening, repr(part), f"names and their numbers belong here, not {_said(held)}")
    read = OrderedDict()
    for name, value in held.items():
        try:
            if name in getattr(held, "twice", ()):
                raise ValueError("it is given twice")
            if not _NAME.fullmatch(name):
                raise ValueError("a name is made of letters, digits and underscores")
            read[name] = take(value)
        except ValueError as why:
            if strict:
                raise _refused(kind, opening, f"{name!r} under {part!r}", str(why)) from None
            read[name] = None, ()
    return read


def _number(value) -> float:
    """``value`` as a float. True and false are no numbers here, though Python counts with them, nor is NaN or a number
    past the largest a float holds."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:                    # a whole number past any float
            number = math.inf
        if math.isfinite(number):
            return number
    raise ValueError(f"a number belongs here, not {_said(value)}")


def _limits(value) -> tuple:
    """A parameter's two limits as a text bounds file gives them, with None in the place of a value."""
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"two limits belong here, the lower and the upper, not {_said(value)}")
    return None, tuple(_number(limit) for limit in value)


def _units(held, opening: str) -> tuple[str, ...]:
    """The units of a list of them, each one word and each given once."""
    if not isinstance(held, list) or not held:
        raise _refused(_UNITS, opening, "'units'", f"a list of units belongs here, not {_said(held)}")
    for at, unit in enumerate(held):
        if not isinstance(unit, str) or not _UNIT.fullmatch(unit):
            raise _refused(_UNITS, opening, "'units'", f"each unit is one word in quotes, with no power, not "
                                                       f"{_said(unit)}")
        if unit in held[:at]:
            raise _refused(_UNITS, opening, repr(unit), "this unit is given twice")
    return tuple(held)


# ── the limits a bounds file gives ─────────────────────────────────────────────────────────────────────────────────
def limit_problems(limits) -> list:
    """What is wrong with ``limits``, each ``(name, lower, upper)`` in their order, a limit None where it reads as no
    number: one sentence for each parameter whose limits are not two numbers, the lower below the upper. The one rule
    for the limits a bounds file gives and those typed by hand."""
    out = []
    for name, lo, hi in limits:
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (lo, hi)):
            out.append(NOT_NUMBERS_TEXT.format(name))
        elif not lo < hi:
            out.append(CROSSED_TEXT.format(name, lo, hi))
    return out


def two_limits(bounds) -> tuple:
    """A parameter's limits as a file gives them, as two values; (None, None) for limits it does not give as two."""
    return tuple(bounds) if isinstance(bounds, (tuple, list)) and len(bounds) == 2 else (None, None)


# ── one name, one file ───────────────────────────────────────────────────────────────────────────────────────────────
def is_json(path) -> bool:
    """Whether ``path`` is read as JSON, by its ending; every other file is read as text."""
    return Path(path).suffix.lower() == _JSON


def _twin(path: Path) -> "Path | None":
    """The file of the same name in the other format; None for a file of neither ending."""
    other = {_JSON: _TEXT, _TEXT: _JSON}.get(path.suffix.lower())
    return None if other is None else path.with_suffix(other)


def _both(folder: Path, stem: str, field: str) -> Refusal:
    """The refusal of a name that stands in both formats."""
    return Refusal(f"Two {field} files stand under one name, '{stem}{_JSON}' and '{stem}{_TEXT}', in {folder}: remove "
                   f"or rename one of them, so that the name means one file.", field=field)


def refuse_two_formats(path, field: str) -> None:
    """A ``Refusal`` under ``field`` naming both files, when ``path`` and the file of its name in the other format are
    both there."""
    path = Path(path)
    twin = _twin(path)
    if twin is not None and twin.is_file() and path.is_file():
        raise _both(path.parent, path.stem, field)


def listed(folder) -> list[Path]:
    """The files at the top of ``folder`` in either format, by name; none for a folder that is not there."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted((path for path in folder.iterdir() if path.suffix.lower() in (_JSON, _TEXT) and path.is_file()),
                  key=lambda path: path.name)


def named(folder, stem: str, field: str) -> "Path | None":
    """The one file of ``folder`` named ``stem``, in either format; None when there is none; a ``Refusal`` under
    ``field`` when it stands in both."""
    folder = Path(folder)
    there = [path for path in (folder / f"{stem}{ending}" for ending in (_JSON, _TEXT)) if path.is_file()]
    if len(there) > 1:
        raise _both(folder, stem, field)
    return there[0] if there else None


# ── whose file it is ─────────────────────────────────────────────────────────────────────────────────────────────────
def may_write(path, text: str) -> "str | None":
    """Why PRISM does not write ``text`` (one of this module's texts) at ``path``, a ``.json`` file, in a sentence a
    page can show; None when it may: nothing is there, or a file PRISM wrote that nobody changed since, or one typed by
    hand that holds the same values. A text file of that name stands in the way whatever it holds, a person's or an earlier
    PRISM's. The sentence says what the file holds otherwise and ends with what to do: a bounds file and a cell go by the
    name of the ranges, and a units file has one name alone, so another cannot be chosen for it."""
    path = Path(path)
    kind, wanted = _of_text(text)
    advice = ": rename or remove it first." if kind is _UNITS else ". Give the ranges another name."
    twin = _twin(path)
    there = twin if twin is not None and twin.is_file() else path if path.exists() else None
    if there is None:
        return None
    held = None
    if there == path:
        try:
            held, own = _held(kind, path)
        except OSError:
            return f"{path.name} is there and cannot be read, so PRISM leaves it as it is{advice}"
        if own or held == wanted:
            return None
    otherwise = {_BOUNDS: "other ranges", _CELL: "other usual values", _UNITS: "other units"}[kind]
    if kind is _CELL and held is not None and _gives_all_of(held, wanted):
        otherwise = "other starts"
    whose = "a file you wrote or changed by hand" if there == path else "a text file"
    return f"{there.name} holds {otherwise} than this page, and PRISM does not write over {whose}{advice}"


def is_prisms_own(path) -> bool:
    """Whether the cell file ``path`` is one PRISM wrote that nobody changed since; False for one that is not there or
    cannot be read."""
    try:
        return is_json(path) and _held(_CELL, path)[1]
    except OSError:
        return False


def _held(kind: _Kind, path) -> tuple:
    """The values the JSON file ``path`` holds, None where it does not read as one of ``kind``, and whether PRISM wrote it
    and nobody changed it since."""
    try:
        document = _document(kind, path)
        held = _values(kind, document, "")       # strict: a name given twice hides behind a digest that fits
    except Refusal:                              # nothing PRISM wrote reads wrongly
        return None, False
    return held, document.get(STAMP) == _digest(document)


def already_holds(path, text: str) -> bool:
    """Whether the file of the name of ``path``, in either format, holds the values of ``text`` (one of this module's
    texts): the same names and numbers in the same order. A person's cell may give other numbers for its starts, which no run
    reads, and a scale or a drive that ``text`` has not; PRISM's own is written again, to say what the model does. False when
    there is none, when it stands in both formats, and when it cannot be read."""
    from core.Helpers import file_manager
    path = Path(path)
    kind, wanted = _of_text(text)
    parse = {_BOUNDS: file_manager.parse_bounds_file, _CELL: file_manager.parse_values_file,
             _UNITS: file_manager.parse_units_file}[kind]
    try:
        there = named(path.parent, path.stem, kind.field)
        if there is None:
            return False
        held = parse(there)
    except (ValueError, OSError):                # a Refusal and bytes that are no text are ValueErrors
        return False
    # The mappings are ordered, so they are equal only in the same order; a text bounds file's fourth part, the units
    # written beside its names, is read by nobody and has no place in the other format.
    if kind is _CELL and not is_prisms_own(there):
        return _gives_all_of(held, wanted)
    return (held[:3] if kind is _BOUNDS else held) == wanted


def _gives_all_of(held: tuple, wanted: tuple) -> bool:
    """Whether a cell of the values ``held`` gives every number of ``wanted`` but the starts', which need only be of the same
    variables."""
    beside = [{name: one[name] for name in other if name in one} for one, other in zip(held[2:], wanted[2:])]
    return list(held[0]) == list(wanted[0]) and held[1] == wanted[1] and beside == [dict(one) for one in wanted[2:]]


def _of_text(text: str) -> tuple:
    """The kind of file ``text`` (one of this module's texts) is, and the values it holds."""
    document = json.loads(text, object_pairs_hook=_Object.of)
    kind = _UNITS if "units" in document else _CELL if "initial" in document else _BOUNDS
    return kind, _values(kind, document, f"This {kind.field} file cannot be written")
