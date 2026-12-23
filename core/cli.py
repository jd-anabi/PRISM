"""
Prompt-free configuration builders, shared by PRISM's two front ends.

The interactive prompts this module was named for went with the retired prompt CLI. What is
left is pure: a cell file checked and its values put in, the units file found, the unit conversion factors,
and the ``make_*_config`` builders that the GUI (``core/gui``) and the command-line tool (``core/tool``) each
call with values they obtained their own way. The module keeps the name ``core.cli``.
"""
from collections import OrderedDict
from pathlib import Path

import pint

from core import config, registry
from .config import (
    SimConfig, detect_device,
    DT_EXP_S, T_MIN_EXP_S, T_MAX_EXP_S,
)
from .SBI import frame_steps
from .Helpers import file_manager, input_files
from .refusals import Refusal, missing_values_phrase, require_file


class UnitParseError(Refusal):
    """Raised when the units file, or a unit typed in its place, names a unit pint can't resolve.

    Previously the parsers printed an error and called exit(), which killed the whole process --
    fatal for a GUI. They now raise this instead; each front end catches it -- the command-line tool
    turns it into a refusal (exit 1), and the GUI surfaces it as an error dialog.
    """


# ── Per-model input files ────────────────────────────────────────────────────
def resolve_units_file(model: str) -> str:
    """
    Auto-resolve the per-model units file (no prompt): units.json or units.txt in Resources/Models/<model>.

    :raises Refusal: (field "units") if the units file for this model is missing, or stands in both formats.
    """
    path = config.units_file(model)
    if not path.exists():
        raise Refusal(f"Missing units file for model '{model}': expected units.json or units.txt in {path.parent}",
                      field="units")
    input_files.refuse_two_formats(path, "units")
    return str(path)


# ── Post-training inference ─────────────────────────────────────────────────
def validate_gt_file(cfg: SimConfig, cell_path: str) -> list:
    """Non-mutating dry run of ``load_and_validate_gt``: the problems that would make it raise.

    Lets a GUI validate a cell the moment it is PICKED, on the GUI thread, instead of discovering the
    failure inside a worker halfway through an inference run. Mirrors SimConfig._fill_checked's rules --
    MISSING parameters are fatal, extras are ignored, and only ND/rescale are range-checked (forcing is
    the known drive, whose range is deliberately not enforced).

    :return: human-readable problem strings; empty means the cell can be injected.
    """
    try:
        _starts, param_vals, rescale_vals, forcing_vals = file_manager.parse_values_file(cell_path)
    except Refusal as refused:                        # it names the file and the place itself
        return [refused.message.rstrip(".")]
    except Exception as e:                            # noqa: BLE001 -- surfaced to the user as-is
        return [f"could not parse the cell file: {e}"]
    problems = []
    for label, vals, cfg_dict, check_bounds in (
            ("ND parameter", param_vals, cfg.params_dict, True),
            ("rescale parameter", rescale_vals, cfg.rescale_params, True),
            ("forcing parameter", forcing_vals, cfg.force_params_dict, False)):
        missing = sorted(set(cfg_dict) - set(vals))
        if missing:
            # the phrase takes its label as given; this loop's labels are singular because the
            # out-of-bounds line below reads "ND parameter k = ...", so the plural is spelled here
            problems.append(missing_values_phrase(f"{label}s", missing))
            continue
        if check_bounds:
            problems += [f"{label} {n} = {vals[n]:g} is outside its bounds ({lo:g}, {hi:g})"
                         for n, (_, (lo, hi)) in cfg_dict.items() if not (lo <= vals[n] <= hi)]
    return problems


def load_and_validate_gt(cfg: SimConfig, cell_path: str, *, data: "bytes | None" = None) -> list:
    """
    Parse a cell file's VALUES + initial conditions and inject them into cfg, validating (via
    SimConfig.inject_ground_truth) that the ND/rescale values lie within the bounds file's bounds.
    ``data`` is the file's bytes where the caller has read them, so that a file is read once.

    :return: names of cell values the bounds file does not declare, which were therefore IGNORED
             (e.g. f_scale + the drive when a forced cell is paired with spontaneous bounds). Empty in
             the usual matched case; callers may surface it, and existing callers can ignore it.
    :raises Refusal: (field "cell") for a blank path or one that names no file, before the parser
             (a file that exists but does not parse keeps the parser's behaviour).
    """
    if data is None:
        require_file("cell", cell_path, "cell")
        data = file_manager.read_bytes(cell_path)
    inits, param_vals, rescale_vals, forcing_vals = file_manager.parse_values_file(cell_path, data=data)
    cfg.sources["cell"], cfg.input_copies["cell"] = str(cell_path), (Path(cell_path).name, data)
    return cfg.inject_ground_truth(inits, param_vals, rescale_vals, forcing_vals)


# ── Units → conversion factors (standalone helper for the decoupled bounds/units path) ──────
def units_to_factors(units: tuple) -> tuple[list[float], float]:
    """
    From a set of unit strings compute (si_factors, s_to_cell). Called by ``make_sim_config``, and by the
    window (step 1, Model and options, and the reading of a plan's units) to refuse a typed unit token
    it cannot resolve before a run starts.
    """
    ureg = config.unit_registry()      # shared singleton: building one parses pint's full unit file
    try:
        si_factors = [ureg(unit).to_base_units().magnitude for unit in units]
    except pint.UndefinedUnitError as e:
        raise UnitParseError(f"{e}. Unrecognized unit in the units file.", field="units")
    time_unit = None
    for unit_str in units:
        try:
            if ureg.Quantity(1, unit_str).check("[time]"):
                time_unit = unit_str
                break
        except pint.UndefinedUnitError:
            continue
    if time_unit is None:
        raise Refusal("Could not detect a time unit from the units file. Include a time unit (e.g. ms).",
                      field="units")
    return si_factors, ureg.Quantity(1, "s").to(time_unit).magnitude


# ── Pure config cores (no prompts) — shared by `python -m core` and the GUI ────────────
def make_sim_config(model: str, labels: list[str], state_dep_drift: bool, bounds_file: str = None, *,
                    bounds_dicts=None, units_override=None,
                    hw: "DeviceConfig | None" = None, frame_interval: "float | None" = None,
                    framed_by=None) -> SimConfig:
    """
    Build a bounds-only SimConfig (no prompts) from a chosen model + bounds file. Ground-truth values,
    initial conditions, and T_obs are filled later (only for simulated inference). Shared by
    the command-line tool (core/tool) and the GUI's SBI config form.

    ``units_override`` DECLARES what the numbers in the bounds/cell files mean; it never converts them.
    Pass a path to a units file, or an iterable of unit tokens (e.g. ``("nm", "ms", "pN", "kHz")``).
    None keeps the model's own units file (``resolve_units_file``).

    ``bounds_dicts`` is the hand-entered alternative to ``bounds_file``: a
    ``(params, rescale, forcing)`` triple in ``parse_bounds_file``'s shape. Exactly one of the two must
    be given. Parameter ORDER within each dict is load-bearing (simulators bind columns positionally),
    so it is preserved verbatim.

    ``hw`` is the DeviceConfig to run on; None detects one. The GUI passes nothing and keeps
    detect_device(); the command-line tool builds it from --device.

    ``frame_interval`` is the frame interval, in seconds, of the experiment in use: a simulation's fine step and a
    prior's screen follow it. None, where no experiment is known, is ``DT_EXP_S``, 1 ms. A time scale too long to
    simulate at the interval given is refused under the bounds; at None it is not, since the experiment that decides it
    is not known. ``framed_by`` is that experiment where the caller read one, for the record of a prior built on this to
    keep its file (``SimConfig.framed_by``).
    """
    if (bounds_file is None) == (bounds_dicts is None):
        raise Refusal("make_sim_config needs exactly one of bounds_file or bounds_dicts.")
    held: dict = {}                              # each file read here: its key -> its path and the bytes that are parsed
    if bounds_dicts is not None:
        params_dict, rescale_params, force_params_dict = (OrderedDict(d) for d in bounds_dicts)
    else:
        # The file is checked by its input kind first, so both front ends refuse a missing one
        # with the field key; the parser's own FileNotFoundError is then reached only by a race.
        require_file("bounds", bounds_file, "bounds")
        held["bounds"] = str(bounds_file), file_manager.read_bytes(bounds_file)
        params_dict, rescale_params, force_params_dict, _ = file_manager.parse_bounds_file(bounds_file,
                                                                                           data=held["bounds"][1])
    if units_override is None or isinstance(units_override, (str, Path)):
        units_path = resolve_units_file(model) if units_override is None else str(units_override)
        held["units"] = units_path, file_manager.read_bytes(units_path)
        units_dict = file_manager.parse_units_file(units_path, data=held["units"][1])
    else:
        units_dict = tuple(str(u) for u in units_override)
    _, s_to_cell = units_to_factors(units_dict)

    if frame_interval is not None and "t_scale" in rescale_params:
        _t_scale, limits = rescale_params["t_scale"]
        frame_steps.refuse_too_slow(max(limits) / s_to_cell, frame_interval)
    spec = registry.get(model)
    if (registered := registry.source_of(model)) is not None:
        held["model"] = str(registered[0]), registered[1]
    # convert experimental constants from seconds to cell-file time units (training T-range)
    return SimConfig(
        model=model,
        labels=labels,
        state_dep_drift=state_dep_drift,
        inits_dict=OrderedDict(),               # filled from a cell file only if inferring on a simulation
        params_dict=params_dict,                # {name: (None, (lo,hi))} until a cell injects values
        rescale_params=rescale_params,
        force_params_dict=force_params_dict,
        units_dict=units_dict,
        dt_exp=(DT_EXP_S if frame_interval is None else float(frame_interval)) * s_to_cell,
        t_min_exp=T_MIN_EXP_S * s_to_cell,
        t_max_exp=T_MAX_EXP_S * s_to_cell,
        T_obs=None,                             # observation duration is supplied later, at the
                                                 # inference step (the GUI's field, or --t-obs)
        hw=detect_device() if hw is None else hw,
        sources={key: path for key, (path, _data) in held.items()},
        input_copies={key: (Path(path).name, data) for key, (path, data) in held.items()},
        framed_by=framed_by,
        entry_points=tuple(getattr(getattr(spec, "compiled", None), "entry_points", ())),
    )

