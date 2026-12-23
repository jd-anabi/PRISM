"""The SimConfig data carrier, split out of config.py (which stays the constants module and re-exports
the class permanently -- ``from core.config import SimConfig`` keeps working everywhere).

Every module-level constant is read as ``config.NAME`` -- a LIVE read, never a from-import
snapshot -- so a per-run assignment to ``core.config`` is still honoured here.
"""
import copy
import os
import math
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import torch

from core import config
from core.config import DeviceConfig, detect_device
from core.refusals import Refusal, missing_values_phrase


# The cached_property names on SimConfig -- what copy_for_run pops off its shallow copy BEFORE the
# deep copy, so the 2.4M-point grid and the pint registry are never duplicated. Closed by test:
# test_copy_for_run_drops_the_caches_first_and_keeps_chi_obs_freqs asserts this names EVERY
# cached_property on the class, so a new one cannot be added and silently deep-copied on every entry.
_CACHED = ("t", "_ureg", "length_unit", "time_unit", "force_unit", "freq_unit")


# === SIMULATION CONFIG DATACLASS ===
@dataclass
class SimConfig:
    """
    Carries all state needed to run the SBI pipeline.
    Replaces the 9-element tuple that was threaded through setup() -> run().
    """
    # Model selection
    model: str
    labels: list[str]
    state_dep_drift: bool

    # Parsed from cell file
    inits_dict: OrderedDict # {name: val}
    params_dict: OrderedDict # {name: (val, (lo, hi))}
    rescale_params: OrderedDict # {name: (val, (lo, hi))}
    force_params_dict: OrderedDict # {name: (val, (lo, hi))}
    units_dict: tuple
    # si_factors was removed here: built by iterating units_dict while the units file was still read
    # through a set, it had a non-deterministic order, so it could never be safely indexed, and nothing
    # ever read it. units_dict keeps the file's order now, which still says nothing of which unit is
    # which. Unit conversions go through get_unit_conversion_factor / freq_si_to_cell / the *_unit
    # properties, which match by DIMENSION rather than position.

    # Time / segmentation (legacy fallback fields; primary time setup uses dt_exp + T_obs)
    t_max: float = None
    dt: float = None

    # Experimental observation parameters (in cell file time units, set during setup)
    dt_exp: float = None          # the experiment's frame interval (cli.make_sim_config, at_frame_interval)
    t_min_exp: float = None       # shortest expected recording
    t_max_exp: float = None       # longest expected recording
    T_obs: float = None           # ground-truth observation duration (user input)
    # Resolved observation length in SAMPLES, written by orchestrator.generate_observations after any
    # cost-ceiling clipping. Downstream consumers (PPC in infer_and_visualize, the overlay figures)
    # MUST read this rather than recomputing int(T_obs/dt_exp): the two expressions are algebraically
    # equal but not numerically, and the ceiling branch writes T_obs back as N_obs*dt_exp, whose
    # re-truncation can land on N_obs-1. A one-sample disagreement there silently deleted all five
    # posterior-overlay figures. None => generate_observations has not run (the experimental paths,
    # which take their length from the recording itself).
    n_obs: int = None

    # Hardware
    hw: DeviceConfig = field(default_factory=detect_device)

    # The files this config was built from, as paths: {"model": ..., "bounds": ..., "units": ..., "cell": ...}.
    # Filled by cli.make_sim_config (model, bounds, units) and cli.load_and_validate_gt (cell); a hand-entered
    # bounds grid leaves "bounds" absent. Read by core.artifacts.provenance.inputs_from_cfg so every
    # manifest names its inputs by path AND content hash.
    sources: dict = field(default_factory=dict)

    # Those files as they were read for this, under the same keys, "model" the model's own file, "experiment",
    # "experiment_2" and on a run's experiments (``keeping``) and "cell_2" and on the further cells of a run that reads
    # several (``keeping_cells``) among them: each its name and its bytes, the very ones its
    # values come from. Every record made from this holds a copy of them (core.artifacts.copies), whatever becomes of the
    # files meanwhile. One counts only while ``sources`` names a file of its name.
    input_copies: dict = field(default_factory=dict, repr=False)

    # The experiment the frame interval was read from (core.experiments.Experiment), None where none was, as from the
    # command line. A prior's record alone names its file, since the prior is screened at those frames
    # (core.SBI.set_prior): it is not among ``sources``, for this serves every later stage as well, and each of those
    # keeps the experiment it is handed itself.
    framed_by: object = field(default=None, repr=False)

    # The model's entry points (core.Models.user_model.EntryPoint), as its file declared them when this was built: what
    # says which scale is worked out from what (core/SBI/derived.py). Kept here because a record is written and read of a
    # configuration whose model the registry may no longer hold.
    entry_points: tuple = ()

    # --- Derived properties ---
    @property
    def t_scale_bounds(self) -> tuple[float, float]:
        """(lo, hi) bounds on the t_scale rescaling parameter (λ/K_gs)."""
        _, (lo, hi) = self.rescale_params["t_scale"]
        return lo, hi

    @property
    def frame_interval(self) -> float:
        """The frame interval in seconds, as an experiment gives it."""
        return self.dt_exp / self.get_unit_conversion_factor("s")

    def at_frame_interval(self, seconds: float) -> "SimConfig":
        """This configuration at recordings of a frame every ``seconds``, the interval of the experiment a stage reads or
        trains on: itself when it is at that interval, else a copy that shares every other field but the experiment its
        interval was read from (``framed_by``), and makes its own time grid. Its clock is then the training's own
        (``core.SBI.recordings.settling``), which reads the experiment."""
        dt_exp = float(seconds) * self.get_unit_conversion_factor("s")
        if dt_exp == self.dt_exp:
            return self
        made = copy.copy(self)
        made.__dict__.pop("t", None)
        made.dt_exp, made.framed_by = dt_exp, None
        return made

    def keeping(self, *given) -> "SimConfig":
        """This configuration for a run handed ``given``: a copy that names the files of the experiments among them, each
        file once, in place of those this one names, or itself where none of them is an experiment. An experiment with no
        file of its own (``Experiment.file``) names none."""
        from core.experiments import Experiment
        read = [one for one in given if isinstance(one, Experiment)]
        if not read:
            return self
        return self._naming("experiment", [one.file for one in read if one.file is not None])

    def keeping_cells(self, files) -> "SimConfig":
        """This configuration for a run that reads several cells, ``files`` each one's path and its bytes as they were read:
        a copy that names each file once, in place of the cell this one names, or itself where there is none."""
        return self._naming("cell", files) if files else self

    def _naming(self, what: str, files) -> "SimConfig":
        """A copy of this configuration that names ``files``, each its path and its bytes, each once, as its files of the
        kind ``what`` ("experiment", "experiment_2" and on), in place of those it names of that kind."""
        made = copy.copy(self)
        made.sources, made.input_copies = ({key: held for key, held in kept.items() if key.split("_")[0] != what}
                                           for kept in (self.sources, self.input_copies))
        for number, (path, data) in enumerate(dict(files).items(), start=1):
            key = what if number == 1 else f"{what}_{number}"
            made.sources[key], made.input_copies[key] = str(path), (Path(path).name, data)
        return made

    @property
    def dt_nd_min(self) -> float:
        """The largest ND step the simulator takes: dt_exp / t_scale_max, the transient's step and the recorded
        step's ceiling (the step the prior's stability screen certifies)."""
        _, t_scale_hi = self.t_scale_bounds
        return self.dt_exp / t_scale_hi

    @property
    def t_nd_max(self) -> float:
        """Longest ND duration needed: t_max_exp / t_scale_min."""
        t_scale_lo, _ = self.t_scale_bounds
        return self.t_max_exp / t_scale_lo

    @cached_property
    def t(self) -> torch.Tensor:
        """
        Pre-simulated ND time vector, dt_nd_min apart, over the longest duration: its length is the
        training schedule's ceiling, and a prior's stability screen steps along its first times, which it
        makes without it (core.SBI.set_prior.screen_grid).

        Cached: SimConfig is effectively immutable once built, so we
        allocate the 2.4M-point tensor once per config lifetime.
        """
        # the second for legacy usage
        return torch.linspace(0, self.t_nd_max if self.dt_exp is not None else self.t_max, self.n_grid,
                              dtype=self.hw.dtype, device=self.hw.device)

    @property
    def n_grid(self) -> int:
        """How many times ``t`` holds, told without making it: a record names the count alone, and at short frames of a
        model whose time scale is short the grid is large."""
        if self.dt_exp is not None:
            return int(self.t_nd_max / self.dt_nd_min)
        return int(self.t_max / self.dt)

    @property
    def steady_idx(self) -> int:
        """
        Index where transient ends and steady-state begins.

        Fixed number of fine integration steps corresponding to TRANSIENT_ND_UNITS
        ND time units — model-intrinsic, independent of prior bounds on T or t_scale.
        """
        steady_idx = int(config.TRANSIENT_ND_UNITS / self.dt_nd_min)
        # Safety check: transient must leave budget for at least the minimum output batch
        assert steady_idx < config.N_ND_MAX, (
            f"TRANSIENT_ND_UNITS={config.TRANSIENT_ND_UNITS} produces steady_idx={steady_idx} "
            f">= N_ND_MAX={config.N_ND_MAX}. Reduce TRANSIENT_ND_UNITS or raise N_ND_MAX."
        )
        return steady_idx

    @property
    def has_ground_truth(self) -> bool:
        """True once ground-truth VALUES are loaded (a bounds-built config has None value slots)."""
        rows = list(self.params_dict.values()) + list(self.rescale_params.values())
        return len(rows) > 0 and all(row[0] is not None for row in rows)

    def _require_ground_truth(self) -> None:
        if not self.has_ground_truth:
            raise ValueError(
                "SimConfig was built from a bounds file (no ground-truth values). Load a cell file via "
                "inject_ground_truth(...) before generating a synthetic observation, or use experimental data."
            )

    @property
    def ground_truth(self) -> list[float]:
        """Ground-truth values for all inferred params (ND + rescale). Requires a loaded cell."""
        self._require_ground_truth()
        nd = [row[0] for row in self.params_dict.values()]
        rescale = [row[0] for row in self.rescale_params.values()]
        return nd + rescale

    @property
    def ground_truth_tensor(self) -> torch.Tensor:
        return torch.tensor(self.ground_truth, dtype=self.hw.dtype, device=self.hw.device)

    @property
    def nd_params_bounds(self) -> list[tuple]:
        """Parameter bounds for prior construction."""
        return [row[1] for row in self.params_dict.values()]

    @property
    def inits_tensor(self) -> torch.Tensor:
        """Initial conditions as a (1, n_vars) tensor. A bounds-built config has no inits until a cell loads."""
        if not self.inits_dict:
            raise ValueError(
                "SimConfig has no initial conditions (built from bounds + units only). Load a ground-truth "
                "cell file via inject_ground_truth(...) before generating an observation."
            )
        return torch.tensor(list(self.inits_dict.values()), dtype=self.hw.dtype, device=self.hw.device).unsqueeze(0)

    @property
    def params_tensor(self) -> torch.Tensor:
        """ND-only ground-truth parameters as a (1, n_params) tensor for the simulator. Requires a loaded cell."""
        self._require_ground_truth()
        nd = [row[0] for row in self.params_dict.values()]
        return torch.tensor(nd, dtype=self.hw.dtype, device=self.hw.device).unsqueeze(0)

    @staticmethod
    def _fill_checked(label: str, cell_vals: dict, cfg_dict: OrderedDict, check_bounds: bool) -> list:
        """Validate a cell values dict against a config (val,(lo,hi)) dict, then fill in the values.

        MISSING is fatal -- the bounds file declares a parameter the cell cannot supply, and a None left
        in slot 0 would crash later in params_tensor. EXTRA cell values are IGNORED and returned, so the
        caller can report them: the BOUNDS file is the single source of truth for which parameters are
        inferred, so a cell carrying more than the bounds declare is merely over-specified. That is what
        lets one cell serve several bounds files -- e.g. a forced cell (f_scale + a Forcing section) used
        with a spontaneous bounds file that declares neither.
        """
        missing = sorted(set(cfg_dict) - set(cell_vals))
        if missing:
            raise Refusal(f"Cell file is {missing_values_phrase(label, missing)}.", field="cell")
        if check_bounds:
            oob = [f"{n}={cell_vals[n]} not in ({lo}, {hi})"
                   for n, (_, (lo, hi)) in cfg_dict.items() if not (lo <= cell_vals[n] <= hi)]
            if oob:
                raise Refusal(f"Cell file {label} outside the bounds file's bounds: " + "; ".join(oob),
                              field="cell")
        for n in cfg_dict:
            cfg_dict[n] = (cell_vals[n], cfg_dict[n][1])
        return sorted(set(cell_vals) - set(cfg_dict))

    def inject_ground_truth(self, inits: dict, param_vals: dict,
                            rescale_vals: dict, forcing_vals: dict) -> list:
        """
        Fill ground-truth VALUES + initial conditions from a cell file into a bounds-built config.

        SAFEGUARD: every ND and rescale (inferred) parameter the BOUNDS file declares must be present in
        the cell and lie within its bounds — else a clear Refusal (field "cell") listing the offenders.
        Forcing is the known DRIVE (conditioning, not an inferred param): it must be present, but its range is not
        enforced (a spontaneous cell legitimately uses amp=0/freq=0 outside the drive prior's range).

        Values the cell carries that the bounds file does NOT declare are IGNORED and returned, so the
        caller can note them — see _fill_checked. This is what lets one cell be used across the three
        observation modes (a forced cell against a spontaneous bounds file drops f_scale + the drive).

        :return: names of cell values that were ignored, tagged by section (may be empty).
        """
        ignored = [f"{n} (ND)" for n in
                   self._fill_checked("ND parameters", param_vals, self.params_dict, check_bounds=True)]
        ignored += [f"{n} (rescale)" for n in
                    self._fill_checked("rescale parameters", rescale_vals, self.rescale_params,
                                       check_bounds=True)]
        ignored += [f"{n} (forcing)" for n in
                    self._fill_checked("forcing parameters", forcing_vals, self.force_params_dict,
                                       check_bounds=False)]
        self.inits_dict = OrderedDict(inits)
        return ignored

    def clear_ground_truth(self) -> None:
        """Drop every ground-truth VALUE, the initial conditions and the recorded cell.

        The inverse of inject_ground_truth, for LoadedObservation.install. An EXPERIMENTAL observation
        has no truth, and until this existed nothing ever cleared one: after a simulated inference the
        next round read the stale cell as that observation's ("the loaded cell's GROUND TRUTH lies
        OUTSIDE the truncation region", orchestrator.build_posterior) or was silently satisfied by it,
        and the experimental PPC started from the stale cell's inits (_observation_inits).

        BOUNDS ARE UNTOUCHED: the config goes back to being the bounds-built one it was before a cell
        loaded, so has_ground_truth reads False and _observation_inits falls back to the documented
        experimental inits. Forcing values are left alone too -- install sets them straight afterwards
        from the observation's own recorded drive (set_observation_context).
        """
        for d in (self.params_dict, self.rescale_params):
            for name, (_value, bounds) in list(d.items()):
                d[name] = (None, bounds)
        self.inits_dict = OrderedDict()
        self.sources.pop("cell", None)
        self.input_copies.pop("cell", None)

    def set_observation_context(self, T_obs: float, forcing_vals: dict | None = None) -> None:
        """
        Set the observation duration (and optionally forcing VALUES) for the experimental-data branch,
        so PPC / eye-test simulators that read cfg.T_obs and cfg.force_params_dict values work.
        """
        self.T_obs = T_obs
        if forcing_vals is not None:
            for name, v in forcing_vals.items():
                if name in self.force_params_dict:
                    self.force_params_dict[name] = (v, self.force_params_dict[name][1])

    @property
    def inferred_labels(self) -> list[str]:
        """LaTeX labels (with units) for all inferred params (ND + rescale) for plotting.

        ND params keep their model LaTeX (self.labels); rescale params are rendered via
        Helpers.labels.rescale_axis_label so a corner/SBC plot shows e.g. ``$x_{\\mathrm{scale}}$ (nm/ND)``
        instead of the raw string ``x_scale``."""
        from .Helpers import labels as _labels
        of_drives = self.drive_scale_units
        rescale_labels = [
            _labels.rescale_axis_label(name, length_unit=self.length_unit,
                                       time_unit=self.time_unit, force_unit=self.force_unit, unit=of_drives.get(name))
            for name in self.rescale_params
        ]
        return self.labels + rescale_labels

    @property
    def drive_scale_units(self) -> dict[str, str]:
        """The unit of each dimensional parameter that is the scale of a drive, by its name: the unit its entry point
        gives the drive in, in the cell's units. A scale whose unit those cannot express is left out."""
        from .Helpers import units
        said = {}
        for entry in self.entry_points:
            if entry.scale in self.rescale_params and entry.unit:
                try:
                    said[entry.scale] = units.cell_unit(entry.unit, tuple(self.units_dict))
                except ValueError:                 # a refusal is a ValueError too
                    continue
        return said

    @property
    def assumed_params(self) -> tuple[str, ...]:
        """The inferred parameters reported as ASSUMED INPUTS, by key (never by plotting label): the
        temperatures the box declares in place of a scale the model works out from them, ``("T",)`` on
        the hair bundle's box of the temperature, ``()`` on a box that declares none. Read off the box and
        the model's entry points through core/SBI/derived.py, which owns the rule.

        Such a temperature enters the simulation only through the derived scale, so it is reported as
        an input the analysis assumed rather than one it measured. It is still inferred, and it stays
        in every calibration test and every total; the reports only mark it. A consumer matches these
        keys by index through ``list(params_dict) + list(rescale_params)``."""
        from core.SBI import derived
        return derived.temperatures(self.rescale_idx, self.entry_points)

    @property
    def report_labels(self) -> list[str]:
        """``inferred_labels`` for the reports: an assumed parameter's label gains its unit and the
        mark, ``" (assumed input, K)"`` -- temperature, the only parameter ever assumed, is in kelvin
        (``k_b_cell`` is per kelvin). Every other label is the plotting label unchanged, so on a box
        that assumes nothing this is ``inferred_labels`` itself."""
        labels, assumed = self.inferred_labels, self.assumed_params
        if not assumed:
            return labels
        keys = list(self.params_dict) + list(self.rescale_params)
        return [f"{label} (assumed input, K)" if key in assumed else label
                for key, label in zip(keys, labels, strict=True)]

    @property
    def has_forcing(self) -> bool:
        """Whether this model carries any external forcing parameters. False for a spontaneous model
        (a no-forcing user model)."""
        return len(self.force_params_dict) > 0

    @property
    def observation_mode(self) -> str:
        """Which of the two observation protocols this config describes.

          "spontaneous"  no drive    -- ONE passive trace. f_scale is inert here (it only ever divides a
                                        force) so it should not be in the inferred set -- give such a
                                        cell a bounds file with neither a Forcing section nor f_scale.
          "forced"       has_forcing -- the cell's bounds file declares a Forcing section.

        The mode is chosen by which BOUNDS file is picked (has_forcing == "it declares a Forcing
        section").
        """
        return "forced" if self.has_forcing else "spontaneous"

    @property
    def forcing_idx(self) -> dict[str, int]:
        """Maps forcing param names to column indices, e.g. {"amp": 0, "freq": 1, ...}."""
        return {name: i for i, name in enumerate(self.force_params_dict.keys())}

    @property
    def rescale_idx(self) -> dict[str, int]:
        """Maps rescale param names to column indices, e.g. {"x_offset": 0, "x_scale": 1, ...}."""
        return {name: i for i, name in enumerate(self.rescale_params.keys())}

    @property
    def k_b_cell(self) -> float:
        """Boltzmann's constant in CELL units: (cell force) x (cell length) per kelvin.

        Derived from the units file rather than hard-coded, for the same reason ``freq_si_to_cell``
        is: a constant baked for nm/pN silently mis-scales a cell declared in um/nN by nine orders of
        magnitude. For the nm/ms/pN/kHz master cell this is 1.380649e-2 pN*nm/K, so k_B*T at 300 K is
        4.14 pN*nm -- the number to sanity-check a derived f_scale against.
        """
        return (config.K_B * self.get_unit_conversion_factor("N")
                * self.get_unit_conversion_factor("m"))

    def get_unit_conversion_factor(self, si_unit: str) -> float:
        """
        SI unit -> cell file equivalent unit conversion factor.

        Finds which unit in the cell file has the same dimensionality as si_unit,
        and returns the multiplicative factor to convert from SI value to cell value.

        Examples:
          - get_unit_conversion_factor("s")  -> 1000.0 if cell uses ms
          - get_unit_conversion_factor("N")  -> 1e12 if cell uses pN

        NOTE: do NOT use this for a drive FREQUENCY -- use ``freq_si_to_cell``, which derives the
        factor from the TIME unit. See that property for why.

        :param si_unit: SI unit string (e.g. "s", "N", "rad").
        :return: Conversion factor: cell_value = si_value * factor.
        :raises ValueError: If no unit in the cell file matches the given dimensionality.
        """
        ureg = self._ureg          # cached -- a fresh UnitRegistry per call is expensive and this is hot
        target_dim = ureg.Quantity(1, si_unit).dimensionality
        for unit_str in self.units_dict:
            try:
                if ureg.Quantity(1, unit_str).dimensionality == target_dim:
                    return ureg.Quantity(1, si_unit).to(unit_str).magnitude
            except Exception:                  # noqa: BLE001 -- undefined token; skip
                continue
        raise ValueError(f"No unit with dimensionality {target_dim} found in the units file.")

    @property
    def freq_si_to_cell(self) -> float:
        """Drive-frequency conversion factor: ``freq_cell = freq_Hz * freq_si_to_cell``.

        Frequency is INVERSE CELL TIME *by construction*, not an independently declared unit:
        core/forcing.py builds ``t_dim`` in cell time units and evaluates ``sin(2*pi*freq*t_dim)``, and
        statistics.py / chi.py index their FFTs with ``dt`` in cell time units. So a 30 Hz drive in an
        ``ms`` cell is 0.03 cycles/ms, NOT 30.

        Deriving the factor from the TIME unit is what makes it correct regardless of what (if anything)
        the units file declares for frequency. Matching a declared "Hz" token instead resolves to 1.0
        against an ``ms`` cell and inflates every experimental drive by 1000x -- the bug this replaces.
        Use ``check_unit_consistency()`` to surface a units file whose frequency token disagrees.
        """
        return 1.0 / self.get_unit_conversion_factor("s")

    def check_unit_consistency(self) -> list[str]:
        """Human-readable warnings where the DECLARED units disagree with how the pipeline uses them.

        Units *declare* what the numbers in the bounds/cell files mean; they are never auto-converted.
        So a declaration that contradicts the pipeline's own convention silently mis-scales real data.

        Check: the declared FREQUENCY token must be the reciprocal of the declared TIME token (Hz with s,
        kHz with ms, ...), because drive frequency is consumed as inverse cell time (see freq_si_to_cell).
        """
        msgs: list[str] = []
        t_tok, f_tok = self.time_unit, self.freq_unit
        if t_tok and f_tok:
            try:
                declared = self._ureg.Quantity(1, f_tok).to(f"1/{t_tok}").magnitude
            except Exception:                  # noqa: BLE001 -- unconvertible pair; nothing to assert
                return msgs
            if abs(declared - 1.0) > 1e-9:
                msgs.append(
                    f"Units file declares frequency in '{f_tok}' but time in '{t_tok}'. The pipeline "
                    f"consumes drive frequency as INVERSE CELL TIME (1/{t_tok}), so a '{f_tok}' value is "
                    f"off by {1.0 / declared:g}x. Declare the reciprocal of the time unit (e.g. kHz for "
                    f"ms) or drop the frequency token entirely -- it is display-only, and conversions "
                    f"derive from the time unit."
                )
        return msgs

    @cached_property
    def _ureg(self):
        return config.unit_registry()

    def _resolve_unit(self, si_unit: str) -> "str | None":
        """The cell's unit TOKEN whose dimensionality matches ``si_unit`` (e.g. "s" -> "ms"), or None.

        units_dict is in the order its units were declared, which says nothing of which is which, so
        match by DIMENSIONALITY, never by index."""
        ureg = self._ureg
        try:
            target = ureg.Quantity(1, si_unit).dimensionality
        except Exception:                      # noqa: BLE001
            return None
        for tok in self.units_dict:
            try:
                if ureg.Quantity(1, tok).dimensionality == target:
                    return tok
            except Exception:                  # noqa: BLE001 -- undefined token; skip
                continue
        return None

    @cached_property
    def length_unit(self) -> "str | None":
        """Cell length unit token (e.g. "nm") for displacement axis labels."""
        return self._resolve_unit("m")

    @cached_property
    def time_unit(self) -> "str | None":
        """Cell time unit token (e.g. "ms"). Note: trace TIME axes are shown in seconds; this is only for
        the rescale-param label t_scale (ms/ND)."""
        return self._resolve_unit("s")

    @cached_property
    def force_unit(self) -> "str | None":
        """Cell force unit token (e.g. "pN"); None for a model whose units file declares no force unit.

        CAVEAT for a model with NO f_scale: forcing.py then falls back to the Hopf-style nondim
        f_scale = x_scale / t_scale, so the EFFECTIVE force unit is length/time (nm/ms) regardless of
        what the units file declares. The declared token is still used to convert an experimental drive,
        so for such a model the declaration is a labelling convention, not a derived quantity."""
        return self._resolve_unit("N")

    @cached_property
    def freq_unit(self) -> "str | None":
        """Cell frequency unit token (e.g. "Hz"); None for a model whose units file declares none."""
        return self._resolve_unit("Hz")

    def copy_for_run(self) -> "SimConfig":
        """A deep copy for one run: what `core.runs.public_entry` hands every public stage,
        composition and diagnostic in place of the caller's config.

        The cached properties (_CACHED) are dropped off a SHALLOW copy before the deep copy, so the
        2.4M-point grid and the pint registry are never duplicated -- 19 ms and a transient 9.6 MB
        when they are, under 0.1 ms when they are not -- and the copy recomputes them lazily on the
        thread that uses it. `_ureg` recomputes to the same process-wide registry
        (config.unit_registry is lru_cached), so quantities from the copy and the caller still
        combine. The caller's own caches stay where they were. Everything a stage writes on --
        T_obs, n_obs, the four OrderedDicts through inject_ground_truth / clear_ground_truth /
        set_observation_context, sources, chi_obs_freqs -- is an independent equal object on the
        copy, so a refused, failed or cancelled run leaves the caller's config exactly as built.
        A CUDA tensor deep-copies onto its device.

        The model file it names is the one the model is registered from now, which is the one the run simulates: a model
        may have been saved again since this was built.
        """
        from core import registry
        c = copy.copy(self)
        for key in _CACHED:
            c.__dict__.pop(key, None)
        c = copy.deepcopy(c)
        registered = registry.source_of(self.model)
        if "model" in c.input_copies and registered is not None:
            path, data = registered
            c.sources["model"], c.input_copies["model"] = str(path), (path.name, data)
        return c
