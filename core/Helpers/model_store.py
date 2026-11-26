"""Persistence for user-defined models.

The source of truth is the model file ``Resources/Models/<name_lower>/<NAME>.json`` (schema below), in the model's own
folder. Saving ALSO emits the decoupled ``bounds/default.txt`` + ``cells/default.txt`` + ``units.txt`` triple into that
folder, so the config path (``cli.make_sim_config``) consumes a user model exactly like a built-in: its units file is
found by the folder's name.

JSON schema (schema_version 4):
    {
      "schema_version": 4,
      "name": "MYMODEL",                       # uppercase; also the JSON filename stem
      "variables": [                            # declared order; variable 0 is the observable
        {"name": "x", "drift": "mu*x - x^3 + F", "D": "d0", "init": 0.1},
        # D: params/numbers = additive noise; referencing state vars = multiplicative (state-dependent).
        # init: a number, or a start drawn at random from a range: {"draw": "whole", "lo": 0, "hi": 9}, a whole
        # number from lo to hi inclusive, or {"draw": "uniform", "lo": -1.0, "hi": 1.0}. Training draws it once,
        # one start for each row of a batch, which every batch reuses; the prior's sweep draws once for its rounds
        # and its walk anew; the Fisher rotation and an observation with no cell draw one row from a fixed seed.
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
      "rescale": {"x_scale": 10.0, "t_scale": 0.01}   # the display scales, in nm and s whatever the units file says
    }

A version-4 file is read strictly (``_check_version_4``): a key it does not hold is refused, named, so that a misspelt
part is never read as one left out -- a model read without its entry points would fall back to the drive per
variable, the one chi mode fills. Only the shapes are checked there; the expressions, the names they use and the
units are the compiler's (``compile_model``, ``core.Models.user_model.parse_user_model``).

Schema history. Every migration runs IN MEMORY on every load and save, so existing ``Resources/Models/*/*.json`` keep
working across every bump, and reading a file never rewrites it: an older file becomes version 4 only when it is
saved.

  v1  each param a bare scalar; ``nd_bounds`` auto-generated a placeholder box.
  v2  per-parameter ``(lo, hi)``, so the builder can set a tighter SBI box than the placeholder.
      The emitted ND Bounds carry the user's box verbatim.
  v3  per-parameter ``"box"``, one of ``BOX_KINDS``. A variable may declare a drive of its own,
      ``"forcing": null | {"kind": "sin|step|triangular|exponential", "params": {"amp": 1.0, ...},
      "sign": 1 | -1}``, added after that variable's drift.
  v4  named intermediates, entry points and constants; a variable holds exactly name, drift, D and init, and its init
      may be a range its start is drawn from at random.

A version-1 or 2 file is first normalised to version 3 (``_normalize``), and every version-1-to-3 file is checked
by the version-3 rules (``_check_schema``) and, when it declares a drive, compiled as it is written, so it is
refused wherever it was, in the same words. It is then migrated (``to_version_4``): each variable's drive becomes an
entry point on that variable, F_<variable>, on the default scale, written at the end of its drift as
``(<drift>) + F_<variable>``, and the drive's kind and settings go. Such a model is still refused by parameter
inference, for it declares an entry point.

**What ``"box"`` does, and the thing it deliberately does NOT do.** ``"log"`` places that parameter's
box bijection in log space -- it is the per-model source for ``reparam.nd_log_mask``'s ``log_params``,
the same switch ``config.REPARAM_LOG_PARAMS`` provides globally for the built-ins, and it is recorded
in the posterior manifest's transform block so evaluation reconstructs the exact training box. It changes
the COORDINATE the latent GMM is fitted in (and therefore the coordinate the flow trains in), which is
what linearizes a multiplicative degeneracy before rotating.

It does **not** change where prior mass sits: ``UserPrior._global_map``'s stability sweep samples
uniformly in the LINEAR box regardless (``SBI/Priors/user_prior.py``). So ``"log"`` is not the same
thing as the rescale/forcing blocks' ``"log-uni"`` marginal (``SBI/Priors/*_prior.py``), which really
does sample log-uniformly -- and the field is named ``box`` rather than ``prior`` precisely so the two
cannot be read as the same knob. Making the sweep geometric is a separate science decision that would
have to move the built-ins too.

The x_scale/t_scale bounds stay the auto multiplicative range and must be strictly positive --
``SimConfig.t_nd_max`` divides by the t_scale LOWER bound.
"""
import copy
import json
import math
import re
import shutil
from pathlib import Path

from core import config
from core.forcing import FORCE_KINDS, FORCING_PARAM_NAMES
from core.Models.user_model import CompiledUserModel, parse_user_model

SCHEMA_VERSION = 4
# The version every older file is normalised to and checked as before it migrates: the last one in which a variable
# declares a drive of its own.
_VERSION_3 = 3
# A version-4 file's keys: the five every file holds, then the three parts a model may declare, in the file's order.
_VERSION_4_KEYS = ("schema_version", "name", "variables", "params", "rescale")
_VERSION_4_PARTS = ("intermediates", "entry_points", "constants")
_VARIABLE_KEYS = ("name", "drift", "D", "init")
# A version-4 variable's start drawn at random from a range: "whole", a whole number from lo to hi inclusive -- the
# built-in hair-bundle model's rule for its positions -- or "uniform", a number between them, for a model on a
# continuous scale. core.SBI.Priors.user_prior.drawn_inits draws it, where and as the built-ins draw theirs.
_START_KEYS = ("draw", "lo", "hi")
_START_DRAWS = ("whole", "uniform")
# The whole numbers a whole start may be drawn from, on every computer alike: numpy's randint draws a C long, which is
# 32 bits wide on Windows, so a bound past these would pass the reader and fail at the first draw, in numpy's words.
_WHOLE_START_LIMITS = (-2 ** 31, 2 ** 31 - 1)
_ENTRY_POINT_KEYS = ("name", "unit", "scale", "derived")
# The parts of version 4, each in the words the model builder's read-only sentence names it by.
_PART_WORDS = (("intermediates", "named intermediates"), ("entry_points", "entry points"), ("constants", "constants"))
# An identifier in an expression's text: what a migrated entry point's name must not be.
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Per-parameter box COORDINATE. "linear" is the historical (and still default) behaviour; "log" makes
# that dimension's box bijection geometric. See the module docstring for what this does and does not
# mean -- in particular it is NOT the rescale/forcing blocks' "log-uni" marginal.
BOX_KINDS = ("linear", "log")
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,23}$")
_BUILTIN_NAMES = frozenset({"BP", "NADROWSKI", "HOPF"})
# Windows reserved device names: creating Models/<name>/... would half-fail (mkdir 'nul' silently
# does nothing on Windows), leaving a registered-but-broken model.
_WINDOWS_RESERVED = frozenset({"CON", "PRN", "AUX", "NUL"}
                              | {f"COM{i}" for i in range(1, 10)}
                              | {f"LPT{i}" for i in range(1, 10)})

# Streaming feasibility ceiling for t_scale (seconds per ND unit): the emitted bounds DOUBLE t_scale,
# and SimConfig.steady_idx = TRANSIENT_ND_UNITS / (DT_EXP_S / (2*t_scale)) must stay < N_ND_MAX or
# every Simulate run dies on the config.py steady_idx assert after a clean save. The transient is those
# steady_idx steps at the box's finest step, whatever the time scale; a recording then takes a whole
# number of steps per frame, ceil(r) for a frame of r finest steps (core.SBI.clock), so one near the
# box's top needs ceil(r)/r more recorded steps than r -- up to twice as many just above r = 1, where a
# model at this ceiling has the least room left for its recording.
T_SCALE_MAX_S = config.N_ND_MAX * config.DT_EXP_S / (2.0 * config.TRANSIENT_ND_UNITS)


def validate_name(name: str) -> str:
    """Canonicalize + validate a model name; returns the UPPERCASE canonical form or raises ValueError."""
    name = str(name or "").strip()
    if not NAME_RE.match(name):
        raise ValueError(
            "Model name must start with a letter and use only letters/digits/_ (max 24 chars).")
    canonical = name.upper()
    if canonical in _BUILTIN_NAMES:
        raise ValueError(f"'{canonical}' is a built-in model name.")
    if canonical in _WINDOWS_RESERVED:
        raise ValueError(f"'{canonical}' is a reserved Windows device name.")
    if "nadrowski" in canonical.lower():
        raise ValueError("Model names containing 'nadrowski' are reserved.")
    return canonical


def _finite(value, label: str) -> float:
    """float() with a finiteness gate: inf/nan values would be emitted as tokens the bounds/cell
    parsers cannot read, persisting a registered-but-unusable model."""
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{label} must be a finite number.")
    return v


def list_user_models() -> list:
    """Saved user-model JSON paths, sorted by name: in each model's folder, the JSON file named for that folder, the
    model's name in capitals (``config.model_file``); a JSON file named for another folder is no model file. Sorted by
    the file's name as the system compares names, as they were when every model file stood in one folder. Empty if the
    folder doesn't exist yet."""
    if not config.MODELS_PATH.is_dir():
        return []
    found = [path for path in config.MODELS_PATH.glob("*/*.json") if path.stem.lower() == path.parent.name.lower()]
    return sorted(found, key=lambda path: Path(path.name))


def _fmt(v: float) -> str:
    return repr(float(v))


def nd_bounds(v: float) -> tuple:
    """The placeholder inference box for a parameter whose bounds the user has not set: (v-pad, v+pad)
    with pad = max(|v|, 1). PUBLIC because the model builder's 'auto' checkbox has to reproduce it
    exactly (one rule, two callers) -- it used to be reached through the underscore across a module
    boundary, which is what got it promoted."""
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
    migration to version 4 drops the drive's settings. A sentence rather than a raise, as
    ``t_scale_problem`` is: PUBLIC, the one wording of the rule.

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


def t_scale_problem(t_scale: float) -> "str | None":
    """The sentence refusing a t_scale at or above ``T_SCALE_MAX_S``, or None when it is below.
    ``t_scale`` must already be finite and positive. PUBLIC and a sentence because it has two callers
    that must say the same thing: the save's check of the display scales raises it as a ValueError,
    and the model builder's Validate raises it as a Refusal keyed to the t_scale box -- before this,
    Validate passed the value and only Save refused it, on the status line. One rule, one wording."""
    if t_scale >= T_SCALE_MAX_S:
        return (f"t_scale must be below {T_SCALE_MAX_S:g} s: slower models exceed the transient "
                f"budget (N_ND_MAX={config.N_ND_MAX} fine steps at the {config.DT_EXP_S * 1e3:g} ms "
                "sample rate) and could never stream.")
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


def _normalize(doc: dict) -> dict:
    """Return a version-1 or 2 ``doc`` at version 3 WITHOUT mutating the input, migrating through every
    intervening version. Anything else -- a version-3 doc, or one malformed -- is passed through untouched
    for ``_check_schema`` to check, or to reject with a user-facing message rather than an AttributeError
    here. Called before ``_check_schema`` on every load and save of a file older than version 4, which is
    what lets old Resources/Models/*/*.json survive every schema bump; ``to_version_4`` takes it from there.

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
    ``config.REPARAM_LOG_PARAMS``, consumed by ``orchestrator.build_prior`` via ``reparam.nd_log_mask``.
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
    on any deviation. A doc of a version this app does not read is refused here; a version-4 doc is
    checked by ``_check_version_4`` instead."""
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
    """The display scales, as every version checks them; raises ValueError."""
    if not isinstance(rescale, dict) or set(rescale) != {"x_scale", "t_scale"}:
        raise ValueError("'rescale' must contain exactly x_scale and t_scale.")
    for key in ("x_scale", "t_scale"):
        if _finite(rescale[key], key) <= 0:
            raise ValueError(f"{key} must be > 0 (it redimensionalizes the model's output, and a model "
                             f"eligible for inference infers it within half to twice this value).")
    problem = t_scale_problem(float(rescale["t_scale"]))
    if problem:
        raise ValueError(problem)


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


def is_random_start(init) -> bool:
    """True when a version-4 variable's ``init`` is a range its start is drawn from, not a number."""
    return isinstance(init, dict)


def _check_start(name, init) -> None:
    """A version-4 variable's ``init``: a finite number, as every version reads one, or a range its start is drawn
    from at random, exactly ``{"draw", "lo", "hi"}`` -- a whole draw between whole numbers lo <= hi, each
    within ``_WHOLE_START_LIMITS``, or a uniform one between finite numbers lo < hi. Raises ValueError naming the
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
        lowest, highest = _WHOLE_START_LIMITS
        if draw == "whole" and not lowest <= bound <= highest:
            raise ValueError(f"Variable '{name}': a whole random start's {key!r} must lie from {lowest} to {highest}, "
                             f"the whole numbers a start can be drawn from on every computer (got {bound!r}).")
    if draw == "whole" and lo > hi:
        raise ValueError(f"Variable '{name}': a whole random start needs 'lo' at most 'hi' (got {lo!r} and {hi!r}).")
    if draw == "uniform" and not lo < hi:
        raise ValueError(f"Variable '{name}': a uniform random start needs 'lo' below 'hi' (got {lo!r} and {hi!r}).")


def _check_version_4(doc: dict) -> None:
    """The strict structural check of a version-4 doc; raises ValueError naming the key or the name at fault.

    Strict because a key a version-4 file does not hold is refused rather than ignored: a misspelt part
    (``entry_point`` for ``entry_points``) read as one left out would leave the model without it, and a model
    without its entry points falls back to the drive per variable, the one chi mode fills. What every version
    holds -- the name, the parameters' boxes and the display scales -- is checked as a version-3 file's is, in the
    same words. Only the shapes are checked here: the expressions, the names they use and the units are the
    compiler's (``compile_model``)."""
    if not isinstance(doc, dict):
        raise ValueError("Model file is not a JSON object.")
    unknown = [key for key in doc if key not in _VERSION_4_KEYS + _VERSION_4_PARTS]
    if unknown:
        raise ValueError(f"Unknown key {unknown[0]!r} in the model file: a version 4 file holds "
                         f"{_listed(_VERSION_4_KEYS)}, and may hold {_listed(_VERSION_4_PARTS)}.")
    validate_name(doc.get("name"))
    variables = doc.get("variables")
    if not isinstance(variables, list) or not variables:
        raise ValueError("'variables' must be a non-empty list.")
    for v in variables:
        if not isinstance(v, dict):
            raise ValueError("Each variable needs exactly 'name', 'drift', 'D' and 'init' entries.")
        if "forcing" in v:
            raise ValueError(f"Variable '{v.get('name')}': a version 4 model declares its drives as entry points, "
                             f"so a variable has no 'forcing'.")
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


def to_version_4(doc3: dict) -> dict:
    """The version-4 form of a version-3 doc already checked by the version-3 rules (and, when it declares a drive,
    compiled as it is written: ``_version_4_form``), built new: ``doc3`` is never changed, and the result shares
    nothing with it that a change could reach.

    Each variable that declares a drive gains an entry point on itself, named F_<variable> -- the first of
    F_<variable>, F_<variable>_2, ... that nothing in the model uses, so that the name means one thing -- on the
    default scale (no unit, no scale), and its drift becomes ``(<drift>) + F_<variable>``: the drive is added after
    the drift, as version 3 adds it. The drive's kind and settings are dropped, and every variable loses its forcing
    key. Only what the version-3 rules read is carried over (name, variables, params, rescale): a key a version-3 file
    holds besides them was never read, and is not read now."""
    taken = {"x_scale", "t_scale", *map(str, doc3["params"])}
    for v in doc3["variables"]:
        taken.add(str(v["name"]))
        for key in ("drift", "D"):
            taken.update(_IDENTIFIER.findall(str(v[key])))
    variables, entry_points = [], []
    for v in doc3["variables"]:
        drift = v["drift"]
        if v.get("forcing"):
            base = name = f"F_{v['name']}"
            n = 1
            while name in taken:
                n += 1
                name = f"{base}_{n}"
            taken.add(name)
            entry_points.append({"name": name})
            drift = f"({drift}) + {name}"
        variables.append({"name": v["name"], "drift": drift, "D": v["D"], "init": v["init"]})
    doc4 = {"schema_version": SCHEMA_VERSION, "name": doc3["name"], "variables": variables}
    if entry_points:
        doc4["entry_points"] = entry_points
    doc4["params"] = copy.deepcopy(doc3["params"])
    doc4["rescale"] = copy.deepcopy(doc3["rescale"])
    return doc4


def _version_4_form(doc) -> dict:
    """``doc`` in the version-4 form, checked by its own version's rules: a version-4 doc strictly, as it stands; an
    older one normalised to version 3 and checked as it always was, then migrated (a new doc; ``doc`` is never
    changed). A doc of any other version, or no object at all, is refused.

    An older doc with a drive is also compiled as it is written before it migrates, because the migration rewrites a
    driven variable's drift as ``(<drift>) + F_<variable>``, which would change how a malformed one parses: the
    bracket it adds would close an unbalanced one, admitting a file always refused, and an empty drift would be
    refused in other words, naming a name its author never wrote. Compiled first, it is refused as it always was, in
    the same words, and the drift the migration writes is known to parse. An older doc without a drive is compiled
    once, by the caller, as it always was."""
    if isinstance(doc, dict) and doc.get("schema_version") == SCHEMA_VERSION:
        _check_version_4(doc)
        return doc
    doc = _normalize(doc)                                       # migrate v1 scalars / v2 boxless params
    _check_schema(doc)
    if any(v.get("forcing") for v in doc["variables"]):
        parse_user_model(doc["variables"])                     # today's compile; raises ModelParseError
    return to_version_4(doc)


def version_4_parts(doc4: dict) -> list:
    """The parts of version 4 a doc uses, in words and in the file's order: "random starts", when a variable's start is
    drawn at random (the variables come first), then "named intermediates", "entry points", "constants". A part
    declared empty is not used."""
    drawn = ["random starts"] if any(is_random_start(v.get("init")) for v in doc4.get("variables", ())) else []
    return drawn + [words for key, words in _PART_WORDS if doc4.get(key)]


def compile_model(doc4: dict) -> CompiledUserModel:
    """Compile a version-4 doc's texts -- its variables, intermediates, entry points and constants -- with
    ``parse_user_model``; raises ModelParseError naming the names at fault."""
    return parse_user_model(doc4["variables"], doc4.get("intermediates", ()), doc4.get("entry_points", ()),
                            doc4.get("constants"))


def load_user_model(path) -> dict:
    """Load + validate one saved model file, in the version-4 form. The JSON filename stem must equal the model name.

    A version-1-to-3 file is normalised to version 3 and checked by the rules it has always been checked by, and
    compiled as it is written when it declares a drive (``_version_4_form``), so it is refused wherever it was, in
    the same words, then migrated in memory (``to_version_4``); a version-4 file is checked strictly
    (``_check_version_4``). The file is only read: an older file becomes version 4 when it is saved, never by being
    read."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    doc = _version_4_form(doc)
    if path.stem.upper() != doc["name"].upper():
        raise ValueError(f"File name '{path.stem}' does not match model name '{doc['name']}'.")
    doc["name"] = doc["name"].upper()
    return doc


def builder_view(path) -> tuple:
    """``(doc, reason)``: the model file at ``path`` in the version-4 form (``load_user_model``), with None when the
    model builder may edit it, or with the sentence saying why it opens read-only: it uses a part of version 4 the
    builder cannot show yet, which a save from the builder, writing only what its form holds, would drop. A version-3
    file with a drive uses one, its entry point, and so does a model whose start is drawn at random, the form holding
    one number for a start. The file is only read."""
    doc = load_user_model(path)
    parts = version_4_parts(doc)
    if not parts:
        return doc, None
    return doc, (f"This model uses {_listed(parts)}, which the model builder cannot show yet. It is open read-only, "
                 f"so that a save cannot drop them.")


def save_user_model(doc: dict) -> Path:
    """Validate, compile-check, and persist a model as version 4, into its own folder (``config.model_folder``): the
    JSON + the bounds/cells/units triple.

    ``doc`` may be of any version the reader takes: an older one is checked by its version's rules and migrated
    first, so the file written is always version 4. The bounds and cell files declare no drive parameter: their
    Forcing section's heading stays, empty, as a model without a drive has always had it.

    The parameter ORDER in the Bounds ND section is ``parse_user_model``'s discovery order -- the same
    order ``UserModel`` consumes constructor columns in (the load-bearing invariant). Every discovered
    parameter must have a value in ``doc['params']``.
    """
    doc = _version_4_form(doc)
    name = validate_name(doc["name"])
    doc = {**doc, "name": name}
    compiled = compile_model(doc)                              # raises ModelParseError on bad exprs
    missing = [p for p in compiled.param_names if p not in doc["params"]]
    if missing:
        raise ValueError(f"Missing value(s) for parameter(s): {missing}.")

    x_scale = float(doc["rescale"]["x_scale"])
    t_scale = float(doc["rescale"]["t_scale"])

    # ── bounds/default.txt ──
    lines = ["# Non-dimensional Parameters"]
    for p in compiled.param_names:
        entry = doc["params"][p]
        lines.append(f"{p} in ({_fmt(entry['lo'])}, {_fmt(entry['hi'])})")   # user-set (or auto) SBI box
    lines.append("# Dimensional Parameters")
    for key, v in (("x_scale", x_scale), ("t_scale", t_scale)):
        lines.append(f"{key} in ({_fmt(v / 2)}, {_fmt(v * 2)})")   # strictly positive: t_nd_max divides by lo
    lines.append("# Forcing Parameters")                         # no drive parameter: the heading alone
    bounds_text = "\n".join(lines) + "\n"

    # ── cells/default.txt ──
    # A cell is one preparation, with one starting point, so a start drawn at random writes its range's lo: a start
    # the draw can give, in a file that is a template for the user to edit.
    lines = ["# Non-dimensional Initial Conditions"]
    for v in doc["variables"]:
        start = v["init"]["lo"] if is_random_start(v["init"]) else v["init"]
        lines.append(f"{v['name']}_init = {_fmt(start)}")
    lines.append("# Non-dimensional Parameters")
    for p in compiled.param_names:
        lines.append(f"{p} = {_fmt(doc['params'][p]['value'])}")
    lines.append("# Dimensional Parameters")
    lines.append(f"x_scale = {_fmt(x_scale)}")
    lines.append(f"t_scale = {_fmt(t_scale)}")
    lines.append("# Forcing Parameters")
    cells_text = "\n".join(lines) + "\n"

    # x_scale is interpreted as nm, t_scale as s (factor 1 from the experimental constants' seconds).
    units_text = "# Units\nnm s\n"

    # Write the triple FIRST and the JSON LAST: the registry loads models from the JSON alone, so the
    # JSON write is the commit point -- a failure mid-way leaves at worst orphan text files (fixed by
    # re-saving), never a registered model whose triple is missing or stale.
    for path, text in ((config.bounds_folder(name) / "default.txt", bounds_text),
                       (config.cells_folder(name) / "default.txt", cells_text),
                       (config.units_file(name), units_text)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    json_path = config.model_file(name)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
    return json_path


def delete_user_model(name: str) -> None:
    """Remove a user model's emitted bounds and cells folders and its units file, then its JSON, then its folder when
    nothing else is in it. Built-ins are refused.

    The JSON goes LAST of the model's own files (mirror of save_user_model's commit order): if a folder rmtree fails
    (e.g. a file held open on Windows), the JSON survives, the model stays registered, and a retry converges --
    deleting the JSON first would orphan the folders with no UI path to remove them. What the person put in the
    model's folder stays, the folder with it: its plans and its experiments, and any other file. With no file left in
    it, the folder goes too, its empty folders with it, so that a later save of the same name finds no folder of an
    earlier model in its way."""
    name = validate_name(name)                                  # also blocks the built-in names/folders
    for folder in (config.bounds_folder(name), config.cells_folder(name)):
        if folder.is_dir():
            shutil.rmtree(folder)
    config.units_file(name).unlink(missing_ok=True)
    json_path = config.model_file(name)
    if json_path.exists():
        json_path.unlink()
    _remove_if_empty(config.model_folder(name))


def _remove_if_empty(folder: Path) -> None:
    """``folder`` and the folders in it, the deepest first, when no file is left anywhere in it; nothing when one is.
    Only empty folders are removed, each by itself, so that a file is never taken with them. The model is deleted by
    then, so a folder that cannot be removed (one held open on Windows) is left where it is, unsaid."""
    if not folder.is_dir() or any(not path.is_dir() for path in folder.rglob("*")):
        return
    try:
        for path in sorted(folder.rglob("*"), key=lambda path: len(path.parts), reverse=True):
            path.rmdir()
        folder.rmdir()
    except OSError:
        pass
