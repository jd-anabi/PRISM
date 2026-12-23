"""Persistence for user-defined models.

The source of truth is the model file ``Resources/Models/<name_lower>/<NAME>.json`` (schema below), in the model's own
folder. Saving ALSO writes the decoupled ``bounds/<ranges>.json`` + ``cells/<ranges>.json`` + ``units.json`` triple into
that folder, ``<ranges>`` a name the save is given, so the config path (``cli.make_sim_config``) reads a model's bounds
and cells from its folder: its units file is found by the folder's name.

WHAT A SAVE LEAVES ALONE (``save_user_model``). It writes over no file but its own: a bounds or a cell file typed or
changed by hand stands in its way and is named (``core.Helpers.input_files``). It never changes what another file's
numbers mean: they are in the units the units file names, so the units stay while the model holds a bounds or a cell
file the save does not write, or drives, whose limits carry no unit to convert them by. A file that holds what would be
written, as text or as JSON, is not written. And a save that fails half way puts back every file it wrote.

JSON schema (schema_version 5):
    {
      "schema_version": 5,
      "name": "MYMODEL",                       # uppercase; also the JSON filename stem
      "variables": [                            # declared order; variable 0 is the observable
        {"name": "x", "drift": "mu*x - x^3 + F", "D": "d0", "init": 0.1},
        # D: params/numbers = additive noise; referencing state vars = multiplicative (state-dependent).
        # init: a number, or a start drawn at random from a range: {"draw": "whole", "lo": 0, "hi": 9}, a whole
        # number from lo to hi inclusive, or {"draw": "uniform", "lo": -1.0, "hi": 1.0}. It is drawn anew for each
        # recording simulated, in a training, a check and a cell at a design alike; the prior's sweep draws once for
        # all its rounds, and its walk anew.
        ...
      ],
      # optional: named intermediates, each evaluated in order from the state, the parameters and those before it
      "intermediates": [{"name": "a", "expr": "exp(mu/2)"}, ...],
      # optional: the names through which a drive enters the drifts, one drive channel each. "unit" is the unit the
      # drive is given in and "scale" the box column it is divided by; "derived" stands in for that column when
      # the box does not declare it. With neither unit nor scale, the drive is on the default scale, x_scale /
      # t_scale, a length per time.
      "entry_points": [{"name": "F", "unit": "N", "scale": "f_scale",
                        "derived": {"expr": "n*k_B*T/x_scale", "inputs": {"T": "K"}}}, ...],
      # optional: named physical constants, which only a derived scale reads
      "constants": {"k_B": {"value": 1.380649e-23, "unit": "J/K"}},
      # value + its SBI inference box (lo < value < hi) + the box COORDINATE (see below).
      "params": {"mu": {"value": 1.0,  "lo": 0.0,  "hi": 2.0, "box": "linear"},
                 "d0": {"value": 0.05, "lo": 0.01, "hi": 0.1, "box": "log"}},
      # every scale with its value, its range (0 < lo <= value <= hi, lo < hi) and its unit, whatever the units file
      # says: x_scale and t_scale always; then any the model declares (``declared_scales``), or a derived scale's own
      # name, which a bounds file may range in place of what it is derived from, never beside it. One left out has no
      # value here, and the bounds file a save writes does not range it.
      "rescale": {"x_scale": {"value": 62.14, "lo": 10.0, "hi": 100.0, "unit": "nm"},
                  "t_scale": {"value": 3.73, "lo": 1.0, "hi": 40.0, "unit": "ms"},
                  "T": {"value": 300.0, "lo": 280.0, "hi": 310.0, "unit": "K"}}
    }

The ranges in it, the parameters' and the scales', are where a new bounds file starts; a training reads the bounds file
alone.

A version-4 or 5 file is read strictly (``_check_version_4``, ``_check_version_5``): a key it does not hold is refused,
named, so that a misspelt part is never read as one left out -- a model read without its entry points would fall back to
the drive per variable, held at zero. Only the shapes and the scales are checked there; the expressions, the names they
use and the other units are the compiler's (``compile_model``, ``core.Models.user_model.parse_user_model``).

Schema history. Every migration runs IN MEMORY on every load and save, so existing ``Resources/Models/*/*.json`` keep
working across every bump, and reading a file never rewrites it: an older file becomes version 5 only when it is
saved.

  v1  each param a bare scalar; ``nd_bounds`` auto-generated a placeholder box.
  v2  per-parameter ``(lo, hi)``, so that a model can have a tighter SBI box than the placeholder.
      The emitted ND Bounds carry the user's box verbatim.
  v3  per-parameter ``"box"``, one of ``BOX_KINDS``. A variable may declare a drive of its own,
      ``"forcing": null | {"kind": "sin|step|triangular|exponential", "params": {"amp": 1.0, ...},
      "sign": 1 | -1}``, added after that variable's drift.
  v4  named intermediates, entry points and constants; a variable holds exactly name, drift, D and init, and its init
      may be a range its start is drawn from at random.
  v5  a value, a range and a unit for every scale. Until then ``rescale`` held two bare numbers, x_scale in nm and
      t_scale in s, and the bounds file ranged each from half to twice its number.

A version-1 or 2 file is first normalised to version 3 (``_normalize``), and every version-1-to-3 file is checked
by the version-3 rules (``_check_schema``) and, when it declares a drive, compiled as it is written, so it is
refused wherever it was, in the same words. It is then migrated (``to_version_4``): each variable's drive becomes an
entry point on that variable, F_<variable>, on the default scale, written at the end of its drift as
``(<drift>) + F_<variable>``, and the drive's kind and settings go. A version-4 file, that one or one checked by the
version-4 rules, migrates to version 5 (``to_version_5``): each scale keeps its value, with the range and the unit it has
always had, a scale version 4 gives no value for stays absent, and a start or a parameter's number given as text becomes
the number.

**What ``"box"`` does, and the thing it deliberately does NOT do.** ``"log"`` places that parameter's
box bijection in log space -- it is the per-model source for ``reparam.nd_log_mask``'s ``log_params``,
the per-model counterpart of the global ``config.REPARAM_LOG_PARAMS``, and it is recorded
in the posterior manifest's transform block so evaluation reconstructs the exact training box. It changes
the COORDINATE the latent GMM is fitted in (and therefore the coordinate the flow trains in), which is
what linearizes a multiplicative degeneracy before rotating.

It does **not** change where prior mass sits: ``UserPrior._global_map``'s stability sweep samples
uniformly in the LINEAR box regardless (``SBI/Priors/user_prior.py``). So ``"log"`` is not the same
thing as the rescale/forcing blocks' ``"log-uni"`` marginal (``SBI/Priors/*_prior.py``), which really
does sample log-uniformly -- and the field is named ``box`` rather than ``prior`` precisely so the two
cannot be read as the same knob. Making the sweep geometric is a separate science decision.

A scale's limits must be strictly positive: a scale is drawn evenly on a log scale, and ``SimConfig.t_nd_max`` divides
by the t_scale LOWER bound.
"""
import contextlib
import copy
import fnmatch
import functools
import json
import logging
import math
import os
import re
from collections import OrderedDict
from collections.abc import Callable, Iterator
from pathlib import Path

import sympy

from core import config
from core.forcing import FORCE_KINDS, FORCING_PARAM_NAMES
from core.Helpers import file_manager, input_files, units as unit_rules
from core.Models.user_model import CompiledUserModel, parse_user_model
from core.refusals import Refusal

log = logging.getLogger(__name__)

SCHEMA_VERSION = 5
# The version every older file is normalised to and checked as before it migrates: the last one in which a variable
# declares a drive of its own.
_VERSION_3 = 3
# The version in which a scale is a bare number, in the unit below.
_VERSION_4 = 4
# The two scales every model has, each in the unit versions 1 to 4 give it in.
_OWN_SCALES = {"x_scale": "nm", "t_scale": "s"}
_SCALE_KEYS = ("value", "lo", "hi", "unit")
_PARAM_NUMBERS = ("value", "lo", "hi")
# The force a new units file names beside its scales' two units, so that a drive given as a force can be read in it.
_FORCE_UNIT = "pN"
# A version-4 file's keys, and a version-5 one's: the five every file holds, then the three parts a model may declare,
# in the file's order.
_VERSION_4_KEYS = ("schema_version", "name", "variables", "params", "rescale")
_VERSION_4_PARTS = ("intermediates", "entry_points", "constants")
_VARIABLE_KEYS = ("name", "drift", "D", "init")
# A version-4 variable's start drawn at random from a range: "whole", a whole number from lo to hi inclusive, or
# "uniform", a number between them, for a model on a continuous scale. core.SBI.Priors.user_prior.drawn_inits draws it.
_START_KEYS = ("draw", "lo", "hi")
_START_DRAWS = ("whole", "uniform")
# The whole numbers a whole start may be drawn from, on every computer alike: numpy's randint draws a C long, which is
# 32 bits wide on Windows, so a bound past these would pass the reader and fail at the first draw, in numpy's words.
WHOLE_START_LIMITS = (-2 ** 31, 2 ** 31 - 1)
_ENTRY_POINT_KEYS = ("name", "unit", "scale", "derived")
# An identifier in an expression's text: what a migrated entry point's name must not be.
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Per-parameter box COORDINATE. "linear" is the historical (and still default) behaviour; "log" makes
# that dimension's box bijection geometric. See the module docstring for what this does and does not
# mean -- in particular it is NOT the rescale/forcing blocks' "log-uni" marginal.
BOX_KINDS = ("linear", "log")
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,23}$")
# The name of a set of ranges, which names two files: none of the characters a file's name cannot hold on some
# computer, and no space or point at an end, which Windows drops.
_RANGES_NAME = re.compile(r"\w(?:[\w .-]*[\w-])?")
# The most characters of one: far within what every computer takes for a file's name, and short enough to be read in a
# list.
RANGES_NAME_MOST = 64
# The one name a model cannot have, for its model file would be units.json, its units file.
_UNITS_NAME = "UNITS"
# The endings of a model's bounds, cell and units files.
_INPUT_ENDINGS = (".json", ".txt")
# Windows reserved device names: creating Models/<name>/... would half-fail (mkdir 'nul' silently
# does nothing on Windows), leaving a registered-but-broken model.
_WINDOWS_RESERVED = frozenset({"CON", "PRN", "AUX", "NUL"}
                              | {f"COM{i}" for i in range(1, 10)}
                              | {f"LPT{i}" for i in range(1, 10)})


def validate_name(name: str) -> str:
    """Canonicalize + validate a model name; returns the UPPERCASE canonical form or raises ValueError."""
    name = str(name or "").strip()
    if not NAME_RE.match(name):
        raise ValueError(
            "Model name must start with a letter and use only letters/digits/_ (max 24 chars).")
    canonical = name.upper()
    if canonical in _WINDOWS_RESERVED:
        raise ValueError(f"'{canonical}' is a reserved Windows device name.")
    return canonical


def _refuse_the_units_name(canonical: str) -> None:
    """Refuse, under the model, the one name whose model file would be the units file."""
    if canonical == _UNITS_NAME:
        raise Refusal(f"A model cannot be named {canonical}: its model file would be units.json, which is the name of "
                      f"a model's units file. Choose another name.", field="model")


def new_model_name(name: str) -> str:
    """The name of a new model in its canonical form, capitals: ``validate_name``'s, refused under the model where that
    refuses it, for the name UNITS, and for the name of a model that is there, in any case. A folder left without a
    model file takes no name."""
    try:
        canonical = validate_name(name)
    except ValueError as e:
        raise Refusal(str(e), field="model") from None
    _refuse_the_units_name(canonical)
    if any(path.stem.upper() == canonical for path in list_user_models()):
        raise Refusal(f"A model named {canonical} is already there. Choose another name.", field="model")
    return canonical


def ranges_name(ranges) -> str:
    """``ranges``, refused under the ranges unless it can name a file on every computer."""
    name = str(ranges)
    if len(name) > RANGES_NAME_MOST:
        raise Refusal(f"The name of a model's ranges may have {RANGES_NAME_MOST} characters at most, and this one has "
                      f"{len(name)}.", field="ranges")
    if not _RANGES_NAME.fullmatch(name) or name.split(".")[0].strip().upper() in _WINDOWS_RESERVED:
        raise Refusal(f"{name!r} cannot name a model's ranges: a name starts with a letter or a digit, holds letters, "
                      f"digits, spaces, points, - and _ alone, ends with no space and no point, and is none of the "
                      f"names Windows keeps for its devices.", field="ranges")
    return name


def _as_spelt_there(name: str, ranges: str) -> str:
    """``ranges`` as a bounds or a cell file of the model ``name`` already spells it, where one does in other capitals:
    on Windows the two would be one file, and elsewhere two for one set of ranges."""
    there = [path.stem for folder in (config.bounds_folder(name), config.cells_folder(name)) if folder.is_dir()
             for path in sorted(folder.iterdir()) if path.suffix.lower() in _INPUT_ENDINGS and path.is_file()]
    if ranges in there:
        return ranges
    return next((stem for stem in there if stem.casefold() == ranges.casefold()), ranges)


def _finite(value, label: str) -> float:
    """float() with a finiteness gate: inf/nan values would be emitted as tokens the bounds/cell
    parsers cannot read, persisting a registered-but-unusable model."""
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{label} must be a finite number.")
    return v


def folders_of_models() -> list:
    """Each folder among the models, sorted, with the names of what stands in it, or, for one the system will not list, the
    error it gave; one gone since the folders were listed, or a file by then, is left out. Raises what the system says of
    the folder of every model's itself, which is not there before the first model."""
    found = []
    for folder in sorted(path for path in config.MODELS_PATH.iterdir() if _may_be_a_folder(path)):
        try:
            found.append((folder, [path.name for path in folder.iterdir()]))
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as error:
            found.append((folder, error))
    return found


def _may_be_a_folder(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:                                    # listed next, which says why it cannot be asked
        return True


def list_user_models() -> list:
    """Saved user-model JSON paths, sorted by name: in each model's folder, the JSON file named for that folder, the
    model's name in capitals (``config.model_file``); a JSON file named for another folder is no model file. Sorted by
    the file's name as the system compares names, as they were when every model file stood in one folder. Empty if the
    folder doesn't exist yet, and without the models of a folder the system will not list (``folders_of_models``)."""
    try:
        folders = folders_of_models()
    except OSError:
        return []
    found = [folder / name for folder, names in folders if not isinstance(names, OSError) for name in names
             if fnmatch.fnmatch(name, "*.json") and Path(name).stem.lower() == folder.name.lower()]
    return sorted(found, key=lambda path: Path(path.name))


def nd_bounds(v: float) -> tuple:
    """The placeholder inference box for a parameter whose bounds the user has not set: (v-pad, v+pad)
    with pad = max(|v|, 1). PUBLIC because a model being typed is proposed the same range
    (``model_draft.note_typed``): one rule, two callers."""
    pad = max(abs(v), 1.0)
    return (v - pad, v + pad)


# The drive settings of a version-1-to-3 file that must stay strictly positive. `freq` is a drive rate
# and `tau` an exponential time constant: at 0 the first is not a drive and the second divides by zero.
# `amp` is a magnitude whose sign is absorbed by `phase` (sin/triangular) or by `sign` (exponential),
# so it is refused below 0 rather than required positive -- amp = 0 is a legitimate "no drive".
_POSITIVE_FORCING = frozenset({"freq", "tau"})


def forcing_value_problem(var_name: str, pname: str, value: float) -> "str | None":
    """The sentence refusing a forcing value at or below 0 where ``_POSITIVE_FORCING`` needs it
    positive, or below 0 for the amplitude, or None when the value is acceptable. ``value`` must
    already be finite.

    The version-3 check (``_check_schema``) raises it, so that a version-1-to-3 file whose drive
    these rules refuse is refused at load and at save, in the words it always was, though the
    migration to version 4 drops the drive's settings. A sentence rather than a raise: PUBLIC, the
    one wording of the rule.

    The amplitude is a magnitude (the comment above ``_POSITIVE_FORCING``), so a negative one is
    refused; 0 stays legal: "no drive".
    """
    if pname in _POSITIVE_FORCING and value <= 0:
        why = ("A drive frequency of 0 is no drive at all -- set this variable's forcing to None "
               "instead." if pname == "freq" else
               "A time constant of 0 divides by zero inside the exponential drive.")
        return f"Variable '{var_name}': forcing {pname} must be > 0 (got {value:g}). {why}"
    if pname == "amp" and value < 0:
        return (f"Variable '{var_name}': forcing amp must be >= 0 (got {value:g}). An amplitude is a "
                f"magnitude: a drive's sign is set by its phase (or, for an exponential drive, by its "
                f"sign), and the amplitude's saved box starts at 0.")
    return None


def _param_entry(value, lo=None, hi=None, box=None) -> dict:
    """One ND parameter's persisted form: its ground-truth value, its SBI inference box (lo, hi), and
    the box COORDINATE. lo/hi None -> the placeholder box ``nd_bounds(value)``, so an auto-bounds
    parameter is byte-identical to the old scalar-schema emit; box None -> "linear", the historical
    behaviour and the only coordinate that existed before schema v3."""
    value = float(value)
    if lo is None or hi is None:
        lo, hi = nd_bounds(value)
    return {"value": value, "lo": float(lo), "hi": float(hi), "box": str(box or "linear")}


def proposed_scale(value: float, unit: str) -> dict:
    """A scale's persisted form where only its value is known: its range from half to twice the value, which every
    version before the fifth gave it."""
    value = float(value)
    return {"value": value, "lo": value / 2, "hi": value * 2, "unit": unit}


def _normalize(doc: dict) -> dict:
    """Return a version-1 or 2 ``doc`` at version 3 WITHOUT mutating the input, migrating through every
    intervening version. Anything else -- a version-3 doc, or one malformed -- is passed through untouched
    for ``_check_schema`` to check, or to reject with a user-facing message rather than an AttributeError
    here. Called before ``_check_schema`` on every load and save of a file older than version 4, which is
    what lets old Resources/Models/*/*.json survive every schema bump; ``to_version_4`` takes it from there, and
    ``to_version_5`` from that.

      v1 -> v2   scalar params become {value, lo, hi}, taking the placeholder box ``nd_bounds``
                 auto-generated at the time, so a migrated model keeps its exact previous behaviour.
      v2 -> v3   every param gains ``"box": "linear"``, likewise its previous behaviour.
    """
    version = doc.get("schema_version") if isinstance(doc, dict) else None
    if version not in (1, 2):
        return doc                                   # already version 3, or unreadable -> _check_schema
    params = doc.get("params")
    if not isinstance(params, dict):
        return {**doc, "schema_version": _VERSION_3}
    if version == 1:
        migrated = {name: _param_entry(v) for name, v in params.items()}
    else:
        migrated = {name: (_param_entry(e.get("value"), e.get("lo"), e.get("hi"), e.get("box"))
                           if isinstance(e, dict) else e)
                    for name, e in params.items()}
    return {**doc, "schema_version": _VERSION_3, "params": migrated}


def nd_log_params(doc: dict) -> list:
    """The ND parameter NAMES this model asks to be boxed in log space -- the per-model counterpart of
    ``config.REPARAM_LOG_PARAMS``, consumed by ``reparam.nd_log_mask``.
    Order follows the doc's params order, which ``save_user_model`` has already put in
    ``compiled.param_names`` order; ``nd_log_mask`` keys by NAME, so order is informational here."""
    params = doc.get("params")
    if not isinstance(params, dict):
        return []
    return [name for name, e in params.items()
            if isinstance(e, dict) and e.get("box") == "log"]


def _check_schema(doc: dict) -> None:
    """The structural check of a version-3 doc, the version every older file is normalised to
    (``_normalize``) and checked as before it migrates; raises ValueError with a user-facing message
    on any deviation. A doc of a version this app does not read is refused here; a version-4 or 5 doc is
    checked by ``_check_version_4`` or ``_check_version_5`` instead."""
    if not isinstance(doc, dict):
        raise ValueError("Model file is not a JSON object.")
    if doc.get("schema_version") != _VERSION_3:
        raise ValueError(f"Unsupported schema_version {doc.get('schema_version')!r} "
                         f"(this app reads versions 1 to {SCHEMA_VERSION}).")
    validate_name(doc.get("name"))
    variables = doc.get("variables")
    if not isinstance(variables, list) or not variables:
        raise ValueError("'variables' must be a non-empty list.")
    for v in variables:
        if not isinstance(v, dict) or not v.get("name") or "drift" not in v or "D" not in v or "init" not in v:
            raise ValueError("Each variable needs 'name', 'drift', 'D', 'init' and 'forcing' entries.")
        _finite(v["init"], f"Variable '{v.get('name')}': init")
        forcing = v.get("forcing")
        if forcing is not None:
            if not isinstance(forcing, dict) or forcing.get("kind") not in FORCE_KINDS:
                raise ValueError(f"Variable '{v['name']}': forcing kind must be one of {FORCE_KINDS}.")
            params = forcing.get("params")
            needed = set(FORCING_PARAM_NAMES[forcing["kind"]])
            if not isinstance(params, dict) or set(params) != needed:
                raise ValueError(
                    f"Variable '{v['name']}': {forcing['kind']} forcing needs exactly {sorted(needed)}.")
            for pname, pv in params.items():
                pval = _finite(pv, f"Variable '{v['name']}': forcing {pname}")
                # Still checked, though the migration to version 4 drops the drive's settings: a file
                # refused here was always refused. A drive at freq = 0 is not a drive -- that is what
                # "forcing": null expresses -- and tau = 0 divides by zero inside the exponential.
                problem = forcing_value_problem(v["name"], pname, pval)
                if problem:
                    raise ValueError(problem)
            if forcing["kind"] == "exponential" and forcing.get("sign") not in (1, -1):
                raise ValueError(f"Variable '{v['name']}': exponential forcing needs sign 1 or -1.")
    _check_params(doc.get("params"))
    _check_rescale(doc.get("rescale"))


def _check_params(params) -> None:
    """The parameters' values and boxes, as every version since version 3 checks them; raises ValueError."""
    if not isinstance(params, dict):
        raise ValueError("'params' must be an object of name -> {value, lo, hi}.")
    for pname, entry in params.items():
        if not isinstance(entry, dict) or set(entry) != {"value", "lo", "hi", "box"}:
            raise ValueError(f"Parameter '{pname}' must be an object with value, lo, hi and box.")
        value = _finite(entry["value"], f"Parameter '{pname}'")     # _finite first: keeps the NaN message
        lo = _finite(entry["lo"], f"Parameter '{pname}' lo")
        hi = _finite(entry["hi"], f"Parameter '{pname}' hi")
        if not lo < hi:
            raise ValueError(f"Parameter '{pname}': lo must be < hi (got [{lo}, {hi}]).")
        if not lo <= value <= hi:
            raise ValueError(f"Parameter '{pname}': value {value} is outside its bounds [{lo}, {hi}].")
        box = entry["box"]
        if box not in BOX_KINDS:
            raise ValueError(f"Parameter '{pname}': box must be one of {list(BOX_KINDS)} (got {box!r}).")
        # Refused, not silently downgraded. reparam._log_mask drops a log request whose lower bound is
        # non-positive back to linear with a warnings.warn -- correct there (it must not blow up a
        # multi-day run), but invisible in the GUI, so the model would train in a coordinate the user
        # did not choose and nothing on screen would say so.
        if box == "log" and lo <= 0:
            raise ValueError(
                f"Parameter '{pname}': a log box needs lo > 0 (got lo={lo}). Raise the lower bound, "
                f"or set its box to 'linear'.")


def _check_rescale(rescale) -> None:
    """The display scales, as versions 1 to 4 check them; raises ValueError."""
    if not isinstance(rescale, dict) or set(rescale) != {"x_scale", "t_scale"}:
        raise ValueError("'rescale' must contain exactly x_scale and t_scale.")
    for key in ("x_scale", "t_scale"):
        if _finite(rescale[key], key) <= 0:
            raise ValueError(f"{key} must be > 0 (it redimensionalizes the model's output, and a model "
                             f"eligible for inference infers it within half to twice this value).")


def _listed(words) -> str:
    """``words`` as a sentence lists them: "a", "a and b", "a, b and c"."""
    words = list(words)
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _is_text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _finite_number(value) -> bool:
    """True for a finite int or float; a bool, a text and anything else are no number here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:                                       # an int too large for a float
        return False


def _number(value):
    """``value``, which ``float`` is known to read, as a number: a number as it stands, and text as what it spells."""
    return value if _finite_number(value) else float(value)


def is_random_start(init) -> bool:
    """True when a version-4 variable's ``init`` is a range its start is drawn from, not a number."""
    return isinstance(init, dict)


def _check_start(name, init) -> None:
    """A version-4 variable's ``init``: a finite number, as every version reads one, or a range its start is drawn
    from at random, exactly ``{"draw", "lo", "hi"}`` -- a whole draw between whole numbers lo <= hi, each
    within ``WHOLE_START_LIMITS``, or a uniform one between finite numbers lo < hi. Raises ValueError naming the
    variable and the key at fault."""
    if not is_random_start(init):
        try:
            value = float(init)
        except OverflowError:                                   # an int too large for a float
            value = math.inf
        except (TypeError, ValueError):
            raise ValueError(f"Variable '{name}': 'init' must be a finite number, or a range its start is drawn from, "
                             f"{{\"draw\": \"whole\" or \"uniform\", \"lo\": ..., \"hi\": ...}} "
                             f"(got {init!r}).") from None
        if not math.isfinite(value):
            raise ValueError(f"Variable '{name}': init must be a finite number.")
        return
    extra = [key for key in init if key not in _START_KEYS]
    if extra:
        raise ValueError(f"Variable '{name}': unknown key {extra[0]!r} in its random start; a random start holds "
                         f"exactly 'draw', 'lo' and 'hi'.")
    missing = [key for key in _START_KEYS if key not in init]
    if missing:
        raise ValueError(f"Variable '{name}': its random start has no {missing[0]!r}; a random start holds exactly "
                         f"'draw', 'lo' and 'hi'.")
    draw, lo, hi = init["draw"], init["lo"], init["hi"]
    if draw not in _START_DRAWS:
        raise ValueError(f"Variable '{name}': a random start's 'draw' is 'whole' or 'uniform' (got {draw!r}).")
    for key, bound in (("lo", lo), ("hi", hi)):
        if not _finite_number(bound):
            raise ValueError(f"Variable '{name}': a random start's {key!r} must be a finite number (got {bound!r}).")
        if draw == "whole" and not float(bound).is_integer():
            raise ValueError(f"Variable '{name}': a whole random start's {key!r} must be a whole number "
                             f"(got {bound!r}).")
        lowest, highest = WHOLE_START_LIMITS
        if draw == "whole" and not lowest <= bound <= highest:
            raise ValueError(f"Variable '{name}': a whole random start's {key!r} must lie from {lowest} to {highest}, "
                             f"the whole numbers a start can be drawn from on every computer (got {bound!r}).")
    if draw == "whole" and lo > hi:
        raise ValueError(f"Variable '{name}': a whole random start needs 'lo' at most 'hi' (got {lo!r} and {hi!r}).")
    if draw == "uniform" and not lo < hi:
        raise ValueError(f"Variable '{name}': a uniform random start needs 'lo' below 'hi' (got {lo!r} and {hi!r}).")


def _check_version_4(doc: dict, version: int = _VERSION_4) -> None:
    """The strict structural check of a version-4 doc; raises ValueError naming the key or the name at fault. For a
    later ``version``, which differs in its scales alone, the scales are left to that version's own check.

    Strict because a key a version-4 file does not hold is refused rather than ignored: a misspelt part
    (``entry_point`` for ``entry_points``) read as one left out would leave the model without it, and a model
    without its entry points falls back to the drive per variable, held at zero. What every version
    holds -- the name, the parameters' boxes and the display scales -- is checked as a version-3 file's is, in the
    same words. Only the shapes are checked here: the expressions, the names they use and the units are the
    compiler's (``compile_model``)."""
    if not isinstance(doc, dict):
        raise ValueError("Model file is not a JSON object.")
    unknown = [key for key in doc if key not in _VERSION_4_KEYS + _VERSION_4_PARTS]
    if unknown:
        raise ValueError(f"Unknown key {unknown[0]!r} in the model file: a version {version} file holds "
                         f"{_listed(_VERSION_4_KEYS)}, and may hold {_listed(_VERSION_4_PARTS)}.")
    validate_name(doc.get("name"))
    variables = doc.get("variables")
    if not isinstance(variables, list) or not variables:
        raise ValueError("'variables' must be a non-empty list.")
    for v in variables:
        if not isinstance(v, dict):
            raise ValueError("Each variable needs exactly 'name', 'drift', 'D' and 'init' entries.")
        if "forcing" in v:
            raise ValueError(f"Variable '{v.get('name')}': a version {version} model declares its drives as entry "
                             f"points, so a variable has no 'forcing'.")
        extra = [key for key in v if key not in _VARIABLE_KEYS]
        if extra:
            raise ValueError(f"Variable '{v.get('name')}': unknown key {extra[0]!r}; a variable holds exactly "
                             f"'name', 'drift', 'D' and 'init'.")
        if not v.get("name") or any(key not in v for key in _VARIABLE_KEYS):
            raise ValueError("Each variable needs exactly 'name', 'drift', 'D' and 'init' entries.")
        # Text, as the compiler reads it: a number or a null would be read as its text, and refused, if at all, in
        # words about another part (a drift of 5 names no entry point).
        for key, what in (("drift", "drift"), ("D", "noise strength")):
            if not isinstance(v[key], str):
                raise ValueError(f"Variable '{v['name']}': its {what} ({key!r}) must be text, an expression "
                                 f"(got {v[key]!r}).")
        _check_start(v["name"], v["init"])
    _check_params(doc.get("params"))
    if version == _VERSION_4:
        _check_rescale(doc.get("rescale"))

    intermediates = doc.get("intermediates", [])
    if not isinstance(intermediates, list):
        raise ValueError("'intermediates' must be a list of {name, expr}.")
    for item in intermediates:
        if not isinstance(item, dict) or set(item) != {"name", "expr"}:
            got = sorted(item) if isinstance(item, dict) else item
            name = item.get("name") if isinstance(item, dict) else None
            raise ValueError(f"Intermediate {name!r} must hold exactly 'name' and 'expr' (got {got!r}).")
        if not _is_text(item["name"]) or not isinstance(item["expr"], str):
            raise ValueError(f"Intermediate {item['name']!r}: its name and its expression must be text.")

    entries = doc.get("entry_points", [])
    if not isinstance(entries, list):
        raise ValueError("'entry_points' must be a list of {name, unit, scale, derived}.")
    for entry in entries:
        if not isinstance(entry, dict) or not _is_text(entry.get("name")):
            raise ValueError("Each entry point needs a 'name', as text.")
        name = entry["name"]
        extra = [key for key in entry if key not in _ENTRY_POINT_KEYS]
        if extra:
            raise ValueError(f"Entry point '{name}': unknown key {extra[0]!r}; an entry point holds 'name' and may "
                             f"hold 'unit', 'scale' and 'derived'.")
        for key in ("unit", "scale"):
            if key in entry and not _is_text(entry[key]):
                raise ValueError(f"Entry point '{name}': its {key!r} must be text.")
        if "derived" in entry and "scale" not in entry:
            raise ValueError(f"Entry point '{name}' declares 'derived' and no 'scale': a derived expression stands "
                             f"in for a scale the box does not declare, so the scale's name must be declared with "
                             f"it.")
        if "scale" in entry and "unit" not in entry:
            raise ValueError(f"Entry point '{name}' declares a 'scale' and no 'unit': its drive is divided by that "
                             f"scale, so the unit the drive is given in must be declared with it.")
        if "unit" in entry and "scale" not in entry:
            raise ValueError(f"Entry point '{name}' declares a 'unit' and no 'scale': an entry point without a scale "
                             f"is on the default scale, x_scale / t_scale, and its drive is in length per time. "
                             f"Declare the scale with the unit, or neither.")
        if "derived" in entry:
            derived = entry["derived"]
            if not isinstance(derived, dict) or set(derived) != {"expr", "inputs"}:
                got = sorted(derived) if isinstance(derived, dict) else derived
                raise ValueError(f"Entry point '{name}': 'derived' must hold exactly 'expr' and 'inputs' "
                                 f"(got {got!r}).")
            inputs = derived["inputs"]
            if not isinstance(derived["expr"], str) or not isinstance(inputs, dict) or not all(
                    _is_text(k) and _is_text(u) for k, u in inputs.items()):
                raise ValueError(f"Entry point '{name}': the derived scale's expression must be text, and its "
                                 f"inputs must map each name to its unit, as text.")

    constants = doc.get("constants", {})
    if not isinstance(constants, dict):
        raise ValueError("'constants' must be an object of name -> {value, unit}.")
    for cname, spec in constants.items():
        if not isinstance(spec, dict) or set(spec) != {"value", "unit"}:
            got = sorted(spec) if isinstance(spec, dict) else spec
            raise ValueError(f"Constant '{cname}' must be an object of exactly a value and a unit (got {got!r}).")
        if isinstance(spec["value"], bool) or not isinstance(spec["value"], (int, float)):
            raise ValueError(f"Constant '{cname}': its value must be a number (got {spec['value']!r}).")
        _finite(spec["value"], f"Constant '{cname}'")
        if not _is_text(spec["unit"]):
            raise ValueError(f"Constant '{cname}': its unit must be text.")

    # A name means one thing: a parameter's box may not share its name with a part. (The compiler refuses a
    # parameter the texts name so; this catches one only the boxes list, which it never reads.)
    taken = {}
    for item in intermediates:
        taken.setdefault(item["name"], "an intermediate")
    for entry in entries:
        taken.setdefault(entry["name"], "an entry point")
        if "scale" in entry:
            taken.setdefault(entry["scale"], f"the scale of entry point '{entry['name']}'")
        for input_name in entry.get("derived", {}).get("inputs", {}):
            taken.setdefault(input_name, f"an input of the derived scale of entry point '{entry['name']}'")
    for cname in constants:
        taken.setdefault(cname, "a constant")
    for pname in doc["params"]:
        if pname in taken:
            raise ValueError(f"Parameter '{pname}' shares its name with {taken[pname]}; a name means one thing in "
                             f"a model, so rename one of the two.")


def _check_version_5(doc: dict) -> None:
    """The strict structural check of a version-5 doc: a version-4 one's in every part but the scales; then its starts
    and its parameters' numbers, which are numbers and not text that spells one, as an older file may hold; then the
    scales, which are told from the entry points. Raises ValueError naming what is at fault."""
    _check_version_4(doc, SCHEMA_VERSION)
    for variable in doc["variables"]:
        if not is_random_start(variable["init"]) and not _finite_number(variable["init"]):
            raise ValueError(f"Variable '{variable['name']}': init must be a finite number (got {variable['init']!r}).")
    for name, held in doc["params"].items():
        for key in _PARAM_NUMBERS:
            if not _finite_number(held[key]):
                raise ValueError(f"Parameter '{name}': its {key} must be a finite number (got {held[key]!r}).")
    _check_scales(doc)


def _derived_inputs(doc: dict) -> dict:
    """What the derived scales of a model read from the bounds file, each with its declared unit."""
    return {name: unit for entry in doc.get("entry_points", ())
            for name, unit in entry.get("derived", {}).get("inputs", {}).items()}


def needed_scales(doc: dict, ranged=()) -> dict:
    """Each scale a model needs of a bounds file, in order, with the unit it is declared in: the two every model has,
    then for each entry point its own scale or, where that is derived, what it is derived from. A derived scale named in
    ``ranged``, the scales a bounds file ranges, is needed itself in place of that. One that several share is told
    once."""
    declared = dict(_OWN_SCALES)
    for entry in doc.get("entry_points", ()):
        if _reads_inputs(entry, ranged):
            own = entry["derived"]["inputs"]
        else:
            own = {entry["scale"]: entry["unit"]} if "scale" in entry else {}
        for name, unit in own.items():
            declared.setdefault(name, unit)
    return declared


def _reads_inputs(entry: dict, ranged) -> bool:
    """Whether the scale of a doc's entry point is worked out from its inputs, on a bounds file that ranges the scales
    named in ``ranged``: a derived one the file does not range itself (``core.drives.scale_source``)."""
    return "derived" in entry and entry["scale"] not in ranged


def declared_scales(doc: dict) -> dict[str, str]:
    """Each scale the model of a version-5 ``doc`` declares, in order, with its unit: x_scale and t_scale, then for each
    entry point its own scale or, where that is derived, each input of the expression, whether or not the doc gives it a
    value. A derived scale the doc itself gives a range is told in place of its inputs, which nothing reads then.

    The unit is the one the doc gives the scale; for one it gives no value, the one the entry point declares, and nm and
    s for the first two. A derived scale is told in its entry point's unit always, and the doc may give its numbers in
    another of the same kind: read those with the unit beside them."""
    given = doc.get("rescale") or {}
    derived = {entry["scale"] for entry in doc.get("entry_points", ()) if "derived" in entry}
    return {name: given[name]["unit"] if name in given and name not in derived else unit
            for name, unit in needed_scales(doc, given).items()}


def _check_scales(doc: dict) -> None:
    """The scales of a version-5 doc whose other parts are sound; raises ValueError naming the scale at fault. A time
    scale of any length is sound: whether a simulation can settle at it follows from the frames an experiment records,
    which are not the model's (core/SBI/frame_steps.py)."""
    scales = doc.get("rescale")
    if not isinstance(scales, dict):
        raise ValueError("'rescale' must be an object of scale -> {value, lo, hi, unit}.")
    missing = [name for name in _OWN_SCALES if name not in scales]
    if missing:
        raise ValueError(f"'rescale' gives no {_listed(missing)}: every model gives x_scale and t_scale, each with a "
                         f"value, a range and a unit.")
    inputs = _derived_inputs(doc)
    known = needed_scales(doc)
    for entry in doc.get("entry_points", ()):
        if "scale" in entry:                    # a derived one too: a bounds file may range it in place of its inputs
            known.setdefault(entry["scale"], entry["unit"])
    for name, held in scales.items():
        if name not in known:
            raise ValueError(f"Unknown scale '{name}' in 'rescale': the scales of this model are {', '.join(known)}.")
        _check_scale(name, held, known[name], is_input=name in inputs)
    needed = needed_scales(doc, scales)
    for entry in doc.get("entry_points", ()):
        for name in entry.get("derived", {}).get("inputs", ()):
            if name in scales and name not in needed:
                raise ValueError(f"'rescale' gives both '{entry['scale']}' and '{name}', which it is derived from: "
                                 f"with '{entry['scale']}' given, nothing reads '{name}'. Give one or the other.")


def _check_scale(name: str, held, declared: str, *, is_input: bool) -> None:
    """One scale of a version-5 doc: exactly its value, its two limits and its unit, which measures what ``declared``
    does and, for an input of a derived scale, is that very unit, since the expression reads the number as it stands."""
    if not isinstance(held, dict) or set(held) != set(_SCALE_KEYS):
        got = sorted(held) if isinstance(held, dict) else held
        raise ValueError(f"Scale '{name}' must be an object of exactly value, lo, hi and unit (got {got!r}).")
    for key in ("value", "lo", "hi"):
        if not _finite_number(held[key]):
            raise ValueError(f"Scale '{name}': its {key} must be a finite number (got {held[key]!r}).")
    unit = held["unit"]
    if not _is_text(unit):
        raise ValueError(f"Scale '{name}': its unit must be text (got {unit!r}).")
    try:
        alike = unit_rules.dimension(unit) == unit_rules.dimension(declared)
        same = unit_rules.same_unit(unit, declared)
    except ValueError as e:
        raise ValueError(f"Scale '{name}': {e}") from None
    if is_input and not same:
        raise ValueError(f"Scale '{name}' is given in {unit}, and the scale derived from it reads it in {declared}: "
                         f"give it in {declared}.")
    if not alike:
        raise ValueError(f"Scale '{name}' cannot be in {unit}: it needs a unit of the same kind as {declared}.")
    value, lo, hi = held["value"], held["lo"], held["hi"]
    if not lo > 0:
        raise ValueError(f"Scale '{name}': its limits must be above 0 (got lo={lo}).")
    if not lo < hi:
        raise ValueError(f"Scale '{name}': lo must be < hi (got [{lo}, {hi}]).")
    if not lo <= value <= hi:
        raise ValueError(f"Scale '{name}': value {value} is outside its range [{lo}, {hi}].")


def to_version_4(doc3: dict) -> dict:
    """The version-4 form of a version-3 doc already checked by the version-3 rules (and, when it declares a drive,
    compiled as it is written: ``_current_form``), built new: ``doc3`` is never changed, and the result shares
    nothing with it that a change could reach.

    Each variable that declares a drive gains an entry point on itself, named F_<variable> -- the first of
    F_<variable>, F_<variable>_2, ... that nothing in the model uses, so that the name means one thing -- on the
    default scale (no unit, no scale), and its drift becomes ``(<drift>) + F_<variable>``: the drive is added after
    the drift, as version 3 adds it. The drive's kind and settings are dropped, and every variable loses its forcing
    key. A drift or a noise given as a number is the text the compiler has always read it as. Only what the version-3
    rules read is carried over (name, variables, params, rescale): a key a version-3 file holds besides them was never
    read, and is not read now."""
    taken = {"x_scale", "t_scale", *map(str, doc3["params"])}
    for v in doc3["variables"]:
        taken.add(str(v["name"]))
        for key in ("drift", "D"):
            taken.update(_IDENTIFIER.findall(str(v[key])))
    variables, entry_points = [], []
    for v in doc3["variables"]:
        drift = str(v["drift"])
        if v.get("forcing"):
            base = name = f"F_{v['name']}"
            n = 1
            while name in taken:
                n += 1
                name = f"{base}_{n}"
            taken.add(name)
            entry_points.append({"name": name})
            drift = f"({drift}) + {name}"
        noise = v["D"] if isinstance(v["D"], str) else str(v["D"] or 0)
        variables.append({"name": v["name"], "drift": drift, "D": noise, "init": v["init"]})
    doc4 = {"schema_version": _VERSION_4, "name": doc3["name"], "variables": variables}
    if entry_points:
        doc4["entry_points"] = entry_points
    doc4["params"] = copy.deepcopy(doc3["params"])
    doc4["rescale"] = copy.deepcopy(doc3["rescale"])
    return doc4


def to_version_5(doc4: dict) -> dict:
    """The version-5 form of a version-4 doc already checked by the version-4 rules, built new, sharing nothing with
    ``doc4``, which is never changed. Each of its two scales keeps its value, in nm and in s, and gains the range its
    bounds file has always had, half to twice the value; one version 4 gives no value for, such as a temperature its
    drive's scale is derived from, stays absent. A start or a parameter's number given as text, which versions 1 to 4
    read as the number it spells, is that number. Every other part is as it was."""
    doc5 = copy.deepcopy(doc4)
    doc5["schema_version"] = SCHEMA_VERSION
    for variable in doc5["variables"]:
        if not is_random_start(variable["init"]):
            variable["init"] = _number(variable["init"])
    for held in doc5["params"].values():
        held.update({key: _number(held[key]) for key in _PARAM_NUMBERS})
    doc5["rescale"] = {name: proposed_scale(doc4["rescale"][name], unit) for name, unit in _OWN_SCALES.items()}
    return doc5


def _current_form(doc) -> dict:
    """``doc`` in the version-5 form, checked by its own version's rules: a version-5 doc strictly, as it stands; a
    version-4 one strictly, then migrated; an older one normalised to version 3 and checked as it always was, then
    migrated through both (a new doc; ``doc`` is never changed). A doc of any other version, or no object at all, is
    refused.

    An older doc with a drive is also compiled as it is written before it migrates, because the migration rewrites a
    driven variable's drift as ``(<drift>) + F_<variable>``, which would change how a malformed one parses: the
    bracket it adds would close an unbalanced one, admitting a file always refused, and an empty drift would be
    refused in other words, naming a name its author never wrote. Compiled first, it is refused as it always was, in
    the same words, and the drift the migration writes is known to parse. An older doc without a drive is compiled
    once, by the caller, as it always was."""
    version = doc.get("schema_version") if isinstance(doc, dict) else None
    if version == SCHEMA_VERSION:
        _check_version_5(doc)
        return doc
    if version == _VERSION_4:
        _check_version_4(doc)
        return to_version_5(doc)
    doc = _normalize(doc)                                       # migrate v1 scalars / v2 boxless params
    _check_schema(doc)
    if any(v.get("forcing") for v in doc["variables"]):
        parse_user_model(doc["variables"])                     # the compile; raises ModelParseError
    return to_version_5(to_version_4(doc))


def compile_model(doc: dict) -> CompiledUserModel:
    """Compile a version-4 or 5 doc's texts -- its variables, intermediates, entry points and constants -- with
    ``parse_user_model``; raises ModelParseError naming the names at fault."""
    return parse_user_model(doc["variables"], doc.get("intermediates", ()), doc.get("entry_points", ()),
                            doc.get("constants"))


def read_model(data: bytes) -> dict:
    """The model a model file's bytes hold, validated, in the version-5 form, its name in capitals: the one reading of a
    model file, for a model registered from it (``load_user_model``) and for the copy a record keeps (``differs``).

    A version-1-to-3 file is normalised to version 3 and checked by the rules it has always been checked by, and
    compiled as it is written when it declares a drive (``_current_form``), so it is refused wherever it was, in
    the same words, then migrated in memory (``to_version_4``, ``to_version_5``); a version-4 file is checked strictly
    (``_check_version_4``), then migrated in memory; a version-5 file is checked strictly (``_check_version_5``). The
    file is only read: an older file becomes version 5 when it is saved, never by being read.

    A version-5 file is one a person may type (``_as_typed``): a name given twice in it is refused, where an older one
    keeps the last of the two, as it always has. The byte-order mark Notepad can write at a file's start is read past."""
    doc = _current_form(_as_typed(file_manager.as_text(data)))
    doc["name"] = doc["name"].upper()
    return doc


def load_user_model(path, *, data: "bytes | None" = None) -> dict:
    """The model of the file ``path``, as ``read_model`` reads it, from ``data`` where its bytes were read already. The
    JSON filename stem must equal the model name."""
    path = Path(path)
    doc = read_model(path.read_bytes() if data is None else data)
    if path.stem.upper() != doc["name"]:
        raise ValueError(f"File name '{path.stem}' does not match model name '{doc['name']}'.")
    return doc


def _as_typed(text: str):
    """What the JSON ``text`` of a model file holds. A ValueError naming a name that a version-5 one gives twice in one
    part, at any depth: Python's own reader keeps the last of the two without a word."""
    twice: list = []

    def part(pairs) -> dict:
        held = dict(pairs)
        if len(held) < len(pairs):
            names = [name for name, _value in pairs]
            twice.append(next(name for name in held if names.count(name) > 1))
        return held
    doc = json.loads(text, object_pairs_hook=part)
    if twice and isinstance(doc, dict) and doc.get("schema_version") == SCHEMA_VERSION:
        raise ValueError(f"'{twice[0]}' is given twice in one part of the file, and only one of the two would be read. Take "
                         f"one of them out.")
    return doc


def save_user_model(doc: dict, *, ranges: str = "default", units=None, drives=None, scales=None, cell=None,
                    also=()) -> Path:
    """Validate, compile-check, and persist a model as version 5, into its own folder (``config.model_folder``): its
    bounds file and its cell, each named ``ranges``, its units file and its model file, whose path is returned. What is
    written, and what is refused, is ``writes_of_save``'s; ``also`` are more files of the model's folder, each ``(path,
    text)``, written with them and before the model file. A write that fails leaves every file as it was
    (``write_all``)."""
    json_path, writes = writes_of_save(doc, ranges=ranges, units=units, drives=drives, scales=scales, cell=cell)
    write_all([*also, *writes], json_path.parent)
    return json_path


def writes_of_save(doc: dict, *, ranges: str = "default", units=None, drives=None, scales=None,
                   cell=None) -> tuple[Path, list]:
    """What a save of ``doc`` would write, each ``(path, text)`` in the order it is written, with the path of the model
    file, which is the last of them where it is written at all. Nothing is written here, so a page can say what a save
    writes, and what it would refuse, before it is asked for one.

    ``doc`` may be of any version the reader takes: an older one is checked by its version's rules and migrated
    first, so the file written is always version 5, every part of the model in it. ``units`` are the units file's words,
    a length, a time and a force among them; None keeps the model's own where they name its two scales' units, and
    otherwise gives those two and pN. A scale in another unit is converted into them, and one in the same unit keeps its
    numbers to the last digit. ``ranges`` in other capitals than a file of that name there takes the file's. ``drives``,
    a name to its two limits, is the section of drives of the bounds file the ranges came from, carried over unchanged:
    its numbers must be in the units saved, which this cannot tell for a model that has no units file yet. A cell read
    with such a file must give each a value (``SimConfig.inject_ground_truth``), so the cell gives each 0, a drive that
    is off.

    ``scales`` are the scales the bounds file and the cell give, in the form the doc gives its own and held to the same
    rules, where they are not the doc's: ranges may lack a scale the model file has a value of, or range a derived scale
    itself beside a model file that gives what it is derived from. None gives them the doc's. ``cell`` is the file of a
    cell to take as it is, byte for byte, in place of one made from the doc: it goes under the ranges' name, in the format
    it is in.

    Before anything is written, refused: the name of the units file (``model``); units the model's scales cannot be
    written in, or that a derived scale's inputs are not declared in, a units file PRISM may not write over, units that
    are not the model's present ones while drives are carried or a bounds or a cell file stands that this save does not
    write, and any units while such a file stands with no units file beside it (``units``); a name of ranges whose
    bounds or cell file PRISM may not write over (``ranges``). A file that holds the same values already, in either
    format, is not written, the model file among them.

    The parameter ORDER in the bounds file is ``parse_user_model``'s discovery order -- the model's own order, its
    parameters' column order in every simulation -- and the scales' is the doc's. Every discovered parameter must have a
    value in ``doc['params']``.
    """
    doc = _current_form(doc)
    name = validate_name(doc["name"])
    _refuse_the_units_name(name)
    doc = {**doc, "name": name}
    _check_version_5(doc)                                      # a migrated one too: what is written can be read back
    compiled = compile_model(doc)                              # raises ModelParseError on bad exprs
    missing = [p for p in compiled.param_names if p not in doc["params"]]
    if missing:
        raise ValueError(f"Missing value(s) for parameter(s): {missing}.")

    ranges = _as_spelt_there(name, ranges_name(ranges))
    drives = dict(drives or {})
    words = _units_to_write(name, doc, ranges, units, drives)
    ranged = doc if scales is None else {**doc, "rescale": dict(scales)}
    if scales is not None:
        _check_scales(ranged)
    _refuse_inputs_in_other_units(ranged, words)
    bounds, made = _input_texts(ranged, compiled.param_names, words, drives)
    model = json.dumps(doc, indent=2)
    # A file that holds the same values is left out, and is no reason to refuse, whoever wrote it.
    texts = [(path, text, what, field) for path, text, what, field in (
        (config.bounds_folder(name) / f"{ranges}.json", bounds, "bounds file", "ranges"),
        (config.cells_folder(name) / f"{ranges}.json", made if cell is None else None, "cell", "ranges"),
        (config.model_folder(name) / "units.json", input_files.units_text(words), "units file", "units"))
        if text is not None and not input_files.already_holds(path, text)]
    # The units are asked about first: where they cannot change, they are why the numbers of the other two would.
    for path, text, what, field in sorted(texts, key=lambda one: one[3] != "units"):
        why_not = input_files.may_write(path, text)
        if why_not:
            raise Refusal(f"The {what} {why_not}", field=field)

    # The model file LAST: the registry loads a model from it alone, so of a new model nothing is listed until its other
    # files are there. A model saved again is listed throughout, and its files say something together, the units above
    # all, so a failed write puts back the ones before it; what stops the computer itself between two writes is the one
    # thing that leaves the new beside the old.
    json_path = config.model_file(name)
    writes = [(path, text) for path, text, _what, _field in texts]
    if cell is not None:
        writes.append(_cell_as_it_is(Path(cell), config.cells_folder(name), ranges))
    if not _holds(json_path, doc):
        writes.append((json_path, model))
    return json_path, writes


def _cell_as_it_is(cell: Path, folder: Path, ranges: str) -> tuple[Path, bytes]:
    """The file ``cell`` as a save writes it into ``folder``, the cells of a model, under the name ``ranges``: its bytes, in
    the format it is in. Refused under the ranges when a cell of that name is there, in either format."""
    there = next((path.name for path in input_files.listed(folder) if path.stem.casefold() == ranges.casefold()), None)
    if there:
        raise Refusal(f"The cell {there} is already there, and it is not written over. Give the ranges another name.",
                      field="ranges")
    return folder / f"{ranges}{cell.suffix.lower()}", cell.read_bytes()


def write_all(writes: list, folder: Path) -> None:
    """Write each ``(path, text)`` of ``writes``, all under ``folder``, in order, or none of them; a file taken as it is
    comes as its bytes. When one fails, every file is put back byte for byte, the files and the folders that were not
    there are taken out, and the failure goes on, in words that name the file. When a file cannot be put back either, an
    OSError names each such file with the failure, for it no longer belongs with the rest."""
    before, path = [], folder
    try:
        for path, _text in writes:
            before.append((path, path.read_bytes() if path.exists() else None))
    except OSError as failure:
        raise _named(failure, path, folder, " Nothing was saved.") from failure
    made = {parent for path, _text in writes for parent in path.parents if not parent.exists()}
    try:
        for path, held in writes:
            if isinstance(held, bytes):
                file_manager._atomic_write(path, lambda fh, held=held: fh.write(held))
            else:
                file_manager.atomic_write_text(path, held)
    except BaseException as failure:
        left = [path.relative_to(folder).as_posix() for path, held in before if not _put_back(path, held)]
        for parent in sorted(made, key=lambda one: len(one.parts), reverse=True):
            try:
                parent.rmdir()
            except OSError:                                     # never made, or something else is in it
                pass
        if left:
            raise OSError(f"{str(_named(failure, path, folder)).rstrip('.')}. What stood in {_listed(left)} before the save "
                          f"could not be put back either, so the model's files no longer agree: save the model again before "
                          f"it is used.") from failure
        told = _named(failure, path, folder, " Nothing was saved.")
        if told is failure:
            raise
        raise told from failure


def _named(failure: BaseException, path: Path, folder: Path, then: str = "") -> BaseException:
    """``failure``, met as ``path`` was to be written, as one of its kind that names the file in the model's ``folder`` and
    not in the system's words, with ``then`` after it; ``failure`` itself where it is none of the system's."""
    if not isinstance(failure, OSError) or failure.errno is None:
        return failure
    why = " Another program may hold it open." if isinstance(failure, PermissionError) else (
        f" {str(failure.strerror or '').rstrip('.')}.")
    return type(failure)(f"{path.relative_to(folder).as_posix()} could not be written.{then}{why}")


def _put_back(path: Path, held: "bytes | None") -> bool:
    """Whether the file ``path`` holds ``held`` again, or is gone again for None."""
    try:
        if held is None:
            path.unlink(missing_ok=True)
        elif not path.exists() or path.read_bytes() != held:
            file_manager._atomic_write(path, lambda fh: fh.write(held))
    except OSError:
        return False
    return True


def _units_to_write(name: str, doc: dict, ranges: str, units, drives: dict) -> tuple:
    """The units file's words for a save of the model ``name``, as ``save_user_model`` takes ``units``. Refused under
    the units when they are not the model's present ones and ``drives`` are carried over, or a file the save does not
    write is read in those; and when such a file stands with no units file beside it."""
    path = config.units_file(name)
    present = file_manager.parse_units_file(path) if path.is_file() else ()
    if units is None:
        own = [doc["rescale"][scale]["unit"] for scale in _OWN_SCALES]
        units = present if present and all(_is_word_of(unit, present) for unit in own) else (*own, _FORCE_UNIT)
    words = units if isinstance(units, str) else tuple(units)
    input_files.units_text(words)                               # its own refusals: a word twice, one text for a list
    others = other_files(name, ranges)
    if not present:
        if others:
            none, mend = (("no units file that gives any", f"Write them in {path.name}") if path.is_file() else
                          ("no units file", "Put its units file back"))
            raise Refusal(f"{name} has {none}, so nothing says what units the numbers in {_listed(others)} are in, and "
                          f"this save would say {' '.join(words)}. {mend}, or save the model under another name.",
                          field="units")
        return words
    change = units_change(present, words)
    if not change:
        return present                                          # as the file spells and orders them: it stays
    if drives:
        raise Refusal(f"The units of {name} stay {' '.join(present)}: {change}, and the limits of its drives, "
                      f"{_listed(list(drives))}, carry no unit, so they cannot be converted.", field="units")
    if others:
        raise Refusal(f"The units of {name} stay {' '.join(present)}: {_listed(others)} "
                      f"{'is' if len(others) == 1 else 'are'} read in them, and {change}. Save the model under another "
                      f"name to give it other units.", field="units")
    return words


def units_change(present: tuple, words: tuple) -> str:
    """What a units file of ``present`` would undergo to say ``words``, in words: the units that would become others, be
    added or be taken away. "" when both name the same units, however each is spelt and whatever their order."""
    gone = [unit for unit in present if not any(one_unit(unit, word) for word in words)]
    new = [word for word in words if not any(one_unit(word, unit) for unit in present)]
    if gone and new:
        return f"{_listed(gone)} would become {_listed(new)}"
    return f"{_listed(new)} would be added" if new else f"{_listed(gone)} would be taken away" if gone else ""


def one_unit(unit: str, other: str) -> bool:
    """Whether two words of units files are one unit. A word that is no unit is only itself."""
    if unit == other:
        return True
    try:
        return unit_rules.same_unit(unit, other)
    except ValueError:
        return False


def _refuse_inputs_in_other_units(doc: dict, words: tuple) -> None:
    """Refuse, under the units, an input of a derived scale declared in another unit than the units file's ``words``
    give a value of its kind: the expression reads its number out of the bounds file as it stands, so a run refuses
    every drive on such a scale (``core.drives``). A derived scale the doc gives a range itself reads none."""
    for entry in doc.get("entry_points", ()):
        if not _reads_inputs(entry, doc["rescale"]):
            continue
        for name, unit in entry["derived"]["inputs"].items():
            cell = unit_rules.cell_unit(unit, words)
            if not unit_rules.same_unit(unit, cell):
                raise Refusal(f"The scale of '{entry['name']}' is worked out from '{name}', given in {unit}, and in the "
                              f"units {' '.join(words)} its number would be in {cell}. Give it in {cell}, or give the "
                              f"model units that have it in {unit}.", field="units")


# ── what two files of a model mean ───────────────────────────────────────────────────────────────────────────────────
#: What a units file's words are compared by: each kind of quantity a run reads in them, and the SI unit that finds it.
_KINDS_OF_UNIT = (("length", "m"), ("time", "s"), ("force", "N"))
#: What a drive with no scale of its own is divided by, in words.
_OWN_SCALE = "the model's length scale over its time scale"


def differs(one: tuple, other: tuple, *, made: str = "it") -> str:
    """"" when the model files ``one`` and ``other``, each its bytes with the units its numbers are in, mean the same to a
    simulation; else what differs, in words, the first difference and how many more there are. ``one`` is the model as it is
    now and ``other`` as it was for ``made``, "this prior" say.

    Each is read as the registry reads a model file (``read_model``, ``compile_model``), and what they say is compared:
    each variable's rate, noise and start, the named expressions, the constants, the drives with what each is divided by,
    how each scale is worked out, and the units. An equation is the same whatever its spacing, the order of a sum's terms
    or how a number is written; one worked over by hand into another form, or with a named expression renamed, is another
    one, since nothing here proves the two equal. A label, a usual value, a default range, the order of keys, the variables'
    order and the file's format are no difference. A ValueError when a file cannot be read."""
    (now, words), (was, held) = one, other
    told = _other_equations(now, was, made) + _other_units(now, was, words, held)
    if not told:
        return ""
    more = len(told) - 1
    return told[0] + ("" if not more else ", and one more thing differs" if more == 1 else
                      f", and {more} more things differ")


def told_apart(one: tuple, other: tuple) -> str:
    """How ``one`` and ``other``, as ``differs`` takes them, differ: "equations" when the files do, "units" when their
    units alone do, "" when they mean the same."""
    (now, words), (was, held) = one, other
    if _other_equations(now, was, "it"):
        return "equations"
    return "units" if _other_units(now, was, words, held) else ""


@functools.lru_cache(maxsize=64)
def _meaning(data: bytes) -> tuple[dict, CompiledUserModel]:
    """A model file's bytes as the registry reads them, kept: a list of records compares the same few files many times."""
    doc = read_model(data)
    return doc, compile_model(doc)


def _other_equations(now: bytes, was: bytes, made: str) -> list[str]:
    """Each thing a simulation reads of a model file that the file ``now`` says otherwise than ``was`` did, in words."""
    if now == was:
        return []
    (doc, new), (held, old) = _meaning(now), _meaning(was)
    told = []
    mine, theirs = _variables(doc, new), _variables(held, old)
    for name, (rate, noise, start) in mine.items():
        if name not in theirs:
            told.append(f"it has a variable {name} now and had none")
            continue
        old_rate, old_noise, old_start = theirs[name]
        if rate != old_rate:
            told.append(f"its equation for {name} is not the one {made} was made with")
        if noise != old_noise:
            told.append(f"its noise for {name} is not the one {made} was made with")
        if start != old_start:
            told.append(f"{name} starts {_said_start(start)} now and started {_said_start(old_start)}")
    told += [f"it has no variable {name} now and had one" for name in theirs if name not in mine]

    mine, theirs = ({name: _exact(expr) for name, expr in zip(made_of.intermediate_names, made_of.intermediate_exprs)}
                    for made_of in (new, old))
    told += _came_and_went("named expression", mine, theirs)
    told += [f"its named expression {name} is not the one {made} was made with"
             for name in mine if name in theirs and mine[name] != theirs[name]]

    told += _came_and_went("constant", new.constants, old.constants)
    told += [f"{name} is a constant of {_said_quantity(*quantity)} now and was {_said_quantity(*old.constants[name])}"
             for name, quantity in new.constants.items()
             if name in old.constants and not _same_quantity(quantity, old.constants[name])]

    mine, theirs = ({entry.name: entry for entry in made_of.entry_points} for made_of in (new, old))
    told += _came_and_went("drive", mine, theirs)
    for name, entry in mine.items():
        if name not in theirs:
            continue
        before = theirs[name]
        if (entry.unit is None) != (before.unit is None) or (entry.unit and not one_unit(entry.unit, before.unit)):
            told.append(f"the drive {name} is "
                        + (f"a length per time now and was in {before.unit}" if entry.unit is None else
                           f"given in {entry.unit} now and was "
                           + ("a length per time" if before.unit is None else f"in {before.unit}")))
        if entry.scale != before.scale:
            told.append(f"the drive {name} is divided by {entry.scale or _OWN_SCALE} now and was by "
                        f"{before.scale or _OWN_SCALE}")
    mine, theirs = _workings(new), _workings(old)
    told += [f"the scale {name} is not worked out as it was" for name, working in mine.items()
             if name in theirs and not _same_working(working, theirs[name])]
    return told


def _other_units(now: bytes, was: bytes, words, held) -> list[str]:
    """Each kind of quantity whose numbers the units ``words`` and ``held`` read otherwise, in words; a force where a file
    of the two reads one. Units that name no quantity of a kind say nothing of it."""
    if not words or not held or tuple(words) == tuple(held):
        return []
    told = []
    for kind, unit in _KINDS_OF_UNIT:
        if kind == "force" and not any(_reads_a_force(_meaning(data)[1]) for data in (now, was)):
            continue
        try:
            here, there = unit_rules.cell_unit(unit, tuple(words)), unit_rules.cell_unit(unit, tuple(held))
        except ValueError:                                      # a refusal is a ValueError too
            continue
        if not one_unit(here, there):
            told.append(f"{kind}s are in {here} now and were in {there}")
    return told


def _reads_a_force(compiled: CompiledUserModel) -> bool:
    """Whether a number of the model's is a force, or is worked out of one: a drive's, a scale's or a constant's."""
    units = [unit for entry in compiled.entry_points for unit in (entry.unit, *entry.inputs.values()) if unit]
    units += [unit for _value, unit in compiled.constants.values()]
    return any("[mass]" in unit_rules.dimension(unit) for unit in units)


def _variables(doc: dict, compiled: CompiledUserModel) -> dict:
    """Each variable's rate, noise and start, by its name, in the forms two files are compared in."""
    starts = {variable["name"]: variable["init"] for variable in doc["variables"]}
    return {name: (_exact(rate), _exact(noise), _start_of(starts[name]))
            for name, rate, noise in zip(compiled.var_names, compiled.drift_exprs, compiled.diff_exprs)}


def _start_of(init) -> tuple:
    """A variable's start as it is compared: the number, or how it is drawn and between what."""
    return ((init["draw"], float(init["lo"]), float(init["hi"])) if is_random_start(init) else ("at", float(init)))


def _said_start(start: tuple) -> str:
    draw, *numbers = start
    numbers = [_said_number(one) for one in numbers]
    return (f"at {numbers[0]}" if draw == "at" else f"at a whole number from {numbers[0]} to {numbers[1]}"
            if draw == "whole" else f"anywhere from {numbers[0]} to {numbers[1]}")


def _workings(compiled: CompiledUserModel) -> dict:
    """How each scale of a drive is worked out, by its name: its expression and what that reads from the bounds file, each
    in its unit; None for one the bounds file gives."""
    return {entry.scale: None if entry.derived is None else (_exact(entry.derived), dict(entry.inputs))
            for entry in compiled.entry_points if entry.scale}


def _same_working(one, other) -> bool:
    if one is None or other is None:
        return one is other
    (expr, inputs), (was, read) = one, other
    return expr == was and set(inputs) == set(read) and all(one_unit(unit, read[name]) for name, unit in inputs.items())


def _exact(expr):
    """An expression whose every number is the fraction its value is, so that 0.5, 1/2 and 5e-1 are one, and 1.0 is 1."""
    numbers = {}
    for number in expr.atoms(sympy.Number):
        with contextlib.suppress(OverflowError, TypeError, ValueError):      # past what a number here can hold: as it is
            numbers[number] = sympy.Rational(float(number))
    return expr.xreplace(numbers)


def _came_and_went(what: str, now, was) -> list[str]:
    """Each name only one of ``now`` and ``was`` has, a ``what``, in words."""
    return ([f"it has a {what} {name} now and had none" for name in now if name not in was]
            + [f"it has no {what} {name} now and had one" for name in was if name not in now])


def _same_quantity(one: tuple, other: tuple) -> bool:
    """Whether two constants, each a number and its unit, are one quantity, to the last digits a change of unit may cost."""
    registry = config.unit_registry()
    mine, theirs = (registry.Quantity(float(value), str(unit)).to_base_units() for value, unit in (one, other))
    return (mine.dimensionality == theirs.dimensionality
            and math.isclose(mine.magnitude, theirs.magnitude, rel_tol=1e-12))


def _said_number(value: float) -> str:
    """A number in its shortest form that gives it back, a whole one without its point."""
    return repr(float(value)).removesuffix(".0")


def _said_quantity(value: float, unit: str) -> str:
    return _said_number(value) + ("" if unit in ("", "dimensionless") else f" {unit}")


def _is_word_of(unit: str, words: tuple) -> bool:
    """Whether a value in ``unit`` is the same number in the units file's ``words``."""
    try:
        return unit_rules.same_unit(unit, unit_rules.cell_unit(unit, words))
    except Refusal:                                             # they name no unit of its kind
        return False


def other_files(name: str, ranges: str) -> list:
    """The bounds and cell files of the model ``name`` other than those named ``ranges``, by their paths in its folder,
    in either format, those in folders of their own among them."""
    folder = config.model_folder(name)
    kinds = (config.bounds_folder(name), config.cells_folder(name))
    own = {os.path.normcase(kind / f"{ranges}{ending}") for kind in kinds for ending in _INPUT_ENDINGS}
    return sorted(path.relative_to(folder).as_posix() for kind in kinds if kind.is_dir() for path in kind.rglob("*")
                  if path.suffix.lower() in _INPUT_ENDINGS and path.is_file() and os.path.normcase(path) not in own)


def _input_texts(doc: dict, param_names: list, words: tuple, drives: dict) -> tuple:
    """The texts of a model's bounds file and of its cell, its scales in the units file's ``words``."""
    params = {p: doc["params"][p] for p in param_names}
    scales = {scale: in_words(held, words) for scale, held in doc["rescale"].items()}
    bounds = input_files.bounds_text({p: (held["lo"], held["hi"]) for p, held in params.items()},
                                     {scale: (lo, hi) for scale, (_value, lo, hi) in scales.items()}, drives)
    # A cell is one preparation, with one starting point, so a start drawn at random writes its range's lo: a start
    # the draw can give, in a file that is a template for the user to edit.
    starts = {f"{v['name']}_init": v["init"]["lo"] if is_random_start(v["init"]) else v["init"]
              for v in doc["variables"]}
    cell = input_files.cell_text(starts, {p: held["value"] for p, held in params.items()},
                                 {scale: value for scale, (value, _lo, _hi) in scales.items()},
                                 {drive: 0.0 for drive in drives})
    return bounds, cell


def in_words(held: dict, words: tuple) -> tuple:
    """A scale's value and its two limits in the units file's ``words``: as they stand when its unit is the file's,
    however each is spelt, and converted otherwise, to the 15 digits a decimal number keeps for sure: 0.02 um is 20 nm,
    and not the 19.999999999999996 the arithmetic leaves. Units that cannot hold it are refused under the units."""
    numbers = (held["value"], held["lo"], held["hi"])
    if unit_rules.same_unit(held["unit"], unit_rules.cell_unit(held["unit"], words)):
        return numbers
    return tuple(float(f"{unit_rules.to_cell(number, held['unit'], words):.15g}") for number in numbers)


def _holds(path: Path, doc: dict) -> bool:
    """Whether the model file ``path`` holds ``doc``, the same names and values in the same order, however it is laid
    out: a kept training is held to the file's bytes, so one that would only be written again is not."""
    def held(text):
        return json.loads(text, object_pairs_hook=OrderedDict)
    try:
        return held(path.read_text(encoding="utf-8-sig")) == held(json.dumps(doc))
    except (OSError, ValueError):
        return False


def bounds_trouble(doc: dict, path, units, frame_interval: "float | None" = None) -> str:
    """Why the bounds file ``path`` cannot be used with the model of ``doc``, in a sentence naming what is at fault; ""
    for a file a run takes. ``units`` are the units its numbers are in, as ``cli.make_sim_config`` takes them: the units
    file's words, or its path; None for the model's own units file.

    What a run refuses, and no more: a file it cannot read, and units it cannot; a parameter of the equations with no
    limits, and one the equations do not name; limits that are no range, by the rule the Prior step holds them to
    before a run starts; no time scale; a scale whose range reaches 0, every draw of which on a log scale would be no
    number (``prior_parts.build_rescale_prior``); and a temperature the units give no force for. A scale left out, or
    one nothing reads, is no trouble: only a drive needs its scale, and says so. A time scale too long to simulate is
    told only with a ``frame_interval``, in seconds, the longest a run of the file can have: with none, an experiment
    of longer frames may yet take it. Whatever the file and the units hold, the answer is a sentence. Raises
    ModelParseError for a ``doc`` that does not compile."""
    from core import cli
    from core.SBI import derived
    compiled = compile_model(doc)
    try:
        cfg = cli.make_sim_config(doc["name"], list(compiled.param_names), compiled.state_dep_noise, str(path),
                                  units_override=units, hw=config.cpu_device(), frame_interval=frame_interval)
    except (Refusal, FileNotFoundError) as e:
        return str(e)
    except Exception as e:                   # noqa: BLE001 -- pint alone raises several kinds, for a word it misreads
        return _what_cannot_be_read(doc["name"], path, units, e)
    missing = [p for p in compiled.param_names if p not in cfg.params_dict]
    unknown = [p for p in cfg.params_dict if p not in compiled.param_names]
    told = []                                                   # both, for a name typed wrongly is one of each
    if missing:
        told.append(f"It gives no limits for {_listed(missing)}, which the equations of {doc['name']} name.")
    if unknown:
        told.append(f"It gives limits for {_listed(unknown)}, which the equations of {doc['name']} do not name.")
    if told:
        return " ".join(told)
    parts = (cfg.params_dict, cfg.rescale_params, cfg.force_params_dict)
    problems = input_files.limit_problems((name, *input_files.two_limits(limits))
                                          for part in parts for name, (_value, limits) in part.items())
    if problems:
        return problems[0]
    if "t_scale" not in cfg.rescale_params:
        return "It gives no limits for t_scale, the model's time scale."
    for name, (_value, (lo, _hi)) in cfg.rescale_params.items():
        if "scale" in name and lo <= 0:
            return f"The lower limit of {name}, {lo:g}, must be above 0: a scale is drawn evenly on a log scale."
    lost = derived.without_a_unit(cfg.rescale_idx, compiled.entry_points, compiled.constants, cfg.units_dict)
    if lost:
        return (f"It ranges the temperature {lost[0]}, and the units, {' '.join(cfg.units_dict)}, name no force and length, "
                f"such as pN and nm, to give {derived.scale_words(lost[0], cfg.rescale_idx, compiled.entry_points)} it "
                f"implies in.")
    return ""


def _what_cannot_be_read(name: str, path, units, failure: Exception) -> str:
    """Which of a bounds file and its units kept a run's configuration from being built, in a sentence: the file when it
    cannot be read by itself, else the units' words that are no unit, else ``failure``, as it was raised."""
    try:
        file_manager.parse_bounds_file(path)
    except Exception as e:                                      # noqa: BLE001 -- said, not raised
        return f"The bounds file {Path(path).name!r} cannot be read: {e}."
    try:
        if units is None or isinstance(units, (str, Path)):
            units = file_manager.parse_units_file(config.units_file(name) if units is None else units)
    except Exception as e:                                      # noqa: BLE001 -- said, not raised
        return f"The units cannot be read: {e}."
    words = [str(unit) for unit in units]
    wrong = [repr(word) for word in words if not _is_unit(word)]
    why = (f"{_listed(wrong)} {'is' if len(wrong) == 1 else 'are'} no unit" if wrong else
           str(failure) or type(failure).__name__)
    return f"The units {' '.join(words)} cannot be used: {why}."


def _is_unit(word: str) -> bool:
    """Whether ``word`` is a unit, one with no number in it, and not blank."""
    if not word.strip():
        return False
    try:
        unit_rules.dimension(word)
    except ValueError:
        return False
    return True


def is_link(path: Path) -> bool:
    """A symbolic link, or the link Windows makes of a folder, which the first question does not know."""
    return path.is_symlink() or path.is_junction()


def walk_folder(folder) -> Iterator[tuple[Path, list[str], list[str]]]:
    """``folder`` and every folder anywhere in it, each before those inside it, as (the folder, its files' names, the
    names of the links to a folder in it); nothing for a folder that is not there. No such link is entered: what it
    leads to stands elsewhere, and the system's own walk enters the kind Windows makes."""
    for at, folders, files in os.walk(folder):
        links = [name for name in folders if is_link(Path(at, name))]
        folders[:] = [name for name in folders if name not in links]
        yield Path(at), files, links


def folder_files(folder) -> tuple[Path, ...]:
    """Every file anywhere in ``folder``, by its path in it, but for what a link in it leads to (``walk_folder``)."""
    return tuple((at / file).relative_to(folder) for at, files, _links in walk_folder(folder) for file in files)


def delete_user_model(name: str, *, recycle: Callable[[Path], bool]) -> str:
    """Hand the whole folder of the model ``name`` to ``recycle``, which moves it where a person can put it back from
    (the window's is ``core.gui.recycle_bin.move_to_recycle_bin``): the model file, its units, bounds, cells, plans and
    experiments, and whatever else a person put there. Nothing is taken out of the folder here.

    What ``recycle`` answers, or raises, is not what is gone by: the folder is looked at before and after. One that is no
    longer there was deleted: the answer is "", or, where ``recycle`` did not say that it moved it, a sentence that says
    where it may not be. One that still stands is a ``Refusal`` under the model, which says that nothing was deleted when
    every file is still in it, and otherwise that part of it went and where to look. A folder that is a link, which leads
    to files that stand elsewhere, is refused too. A model whose folder is not there has nothing to hand over."""
    name = validate_name(name)
    folder = config.model_folder(name)
    if is_link(folder):
        raise Refusal(f"The folder of {name} is a link to a folder elsewhere, which PRISM does not delete: {folder}. "
                      f"Nothing was deleted.", field="model")
    if not folder.exists():
        return ""
    held = set(folder_files(folder))
    try:
        moved = recycle(folder)
    except Exception as error:                                  # noqa: BLE001 -- what stands afterwards is what is said
        log.warning("The folder of %s could not be handed to the Recycle Bin.", name, exc_info=error)
        moved = False
    if not folder.exists():
        return "" if moved else f"The folder of {name} is gone. It may not be in the Recycle Bin: look there."
    if held <= set(folder_files(folder)):
        raise Refusal(f"The folder of {name} could not be moved to the Recycle Bin, so nothing was deleted. A program "
                      f"may have one of its files open, or its drive may have no Recycle Bin: {folder}", field="model")
    raise Refusal(f"Only part of the folder of {name} was deleted. Look in the Recycle Bin for what went; the rest is "
                  f"still in the folder: {folder}", field="model")
