"""
Pipeline orchestration for the SBI pipeline.

No input() anywhere; the front ends (core/gui, core/tool) call these stages.
This module owns the pipeline flow: observe -> prior -> posterior -> validate.
"""
import contextlib
import copy
import importlib
import json
import logging
import math
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import numpy as np
from matplotlib import pyplot as plt
from sbi.analysis import pairplot, sbc_rank_plot, plot_tarp
from sbi.diagnostics import run_sbc, check_sbc, run_tarp, check_tarp
from sbi.inference import DirectPosterior
from torch.distributions import Distribution, MixtureSameFamily
from tqdm import tqdm

from .config import (
    SimConfig,
    T_MIN_EXP_S, T_MAX_EXP_S,
    CHUNK_LEN, N_ND_MAX, SBC_N_CAL, STABILITY_SWEEP_ND_UNITS, TARP_NUM_BINS, TRAINING_NUM_RUNS,
    PRIOR_SWEEP_ITERATIONS, PRIOR_SWEEP_BATCH, TRAINING_RUN_SIZE, TRAINING_CHECKPOINT_EVERY,
    PRIOR_SWEEP_MAX_SETS, PRIOR_SWEEP_STEP, PRIOR_CLUSTER_MIN_SIZE, PRIOR_CLUSTER_MIN_SAMPLES,
    REPARAM_FISHER_M, REPARAM_FISHER_DZ, REPARAM_FISHER_POINTS, CAL_N_SCALES,
    DENSITY_ESTIMATOR, NSF_HIDDEN_FEATURES, NSF_NUM_TRANSFORMS, NSF_NUM_BINS,
    TRAINING_NUM_ROUNDS, TRAINING_BATCH_SIZE, TRAINING_LEARNING_RATE,
    TRAINING_STOP_AFTER_EPOCHS, TRAINING_MAX_NUM_EPOCHS, TRAINING_SHOW_SUMMARY, FORCING_SI_UNITS,
    EYE_TEST_CYCLES,
)
from . import cli, config, forcing
# PreflightWarning, the judgement channel, is defined in core.refusals (with its "always" filter) so
# a module can raise it without importing this one; ``orchestrator.PreflightWarning`` is that
# same class, re-exported here for every caller and test that names it through this module.
from .refusals import (PreflightWarning, Refusal, default_clause, describe, require_at_least, require_between,
                       require_choice, require_file, require_given, require_positive)
from .rng import calibration_seed, require_seed, seeded
from .Helpers import helpers, visualizers, file_manager, labels
from .Helpers.visualizers import thin_ticks as _thin_ticks
from .artifacts import (LoadedPrior, LoadedPosterior, LoadedObservation, LoadedCalibration,
                        LoadedInference, resolve_store)
from .artifacts.store import check_if_name_taken
from .artifacts.provenance import inputs_from_cfg as _inputs_from_cfg
from .artifacts.provenance import file_ref as _file_ref
# Every public stage below works on a private copy of its config. RUN_BOUNDARY_FILES keeps a
# stage's warnings pointing at its caller through the decorator's extra frame.
from .runs import RUN_BOUNDARY_FILES, public_entry
from .SBI.overlay import emit_overlay_figures as _emit_overlay_figures
from .SBI.run_guards import (_find_nd_gmm, _gmm_fingerprint,  # noqa: E402
                             assert_prior_used_matches_posterior, _assert_prior_matches_region,
                             _assert_chi_config_is_deliberate, _assert_user_model_in_sync,
                             _log_params_for)
from .SBI import (embedded_network, pipeline, analysis, decorrelate, chi, derived, overlay, ppc,
                  truncate,
                  statistics, training_checkpoint, fit_state)
from .SBI import clock as _clock
from .SBI.Priors import sbi_prior_wrapper
from .SBI.reparam import (
    build_inferred_bijection, TransformedPosterior, build_rescale_bijection, kept_inverse,
    build_rotated_bijection, RotatedLatentPrior,
    nd_log_mask, resolved_log_params,
    rotation_of, rotation_of_prior, transform_device, UnitToBoxTransform,
)

# Directories have spaces in their names, so use importlib for these imports
_scaling_mod = importlib.import_module("core.SBI.Priors.Scaling Priors.scaling_prior")
ScalingPrior = _scaling_mod.ScalingPrior

_forcing_mod = importlib.import_module("core.SBI.Priors.Forcing Priors.forcing_prior")
ForcingPrior = _forcing_mod.ForcingPrior

_product_mod = importlib.import_module("core.SBI.Priors.Product Prior.product_prior")
ProductPrior = _product_mod.ProductPrior

# Every in-stage message of this module is a record on this logger, with its level saying what it
# is: info for banners, timings, tables and progress; warning for what the operator should act
# on. The front ends route it -- the window's handler to the pane at that level, the tool's to stdout
# (info) or stderr (warning, error) -- and the run buffer copies it into the artifact's log.txt. No
# level is set here: core/runs.py sets the ``core`` family's, once, at import.
log = logging.getLogger(__name__)


def _preflight_warn(msg: str) -> None:
    """The ONE channel a composition reports a judgement through. stacklevel=3 points the warning at the
    front end that called the composition, not at this helper: the composition's @public_entry wrapper
    is skipped when counting (RUN_BOUNDARY_FILES), so it is not the frame the warning names."""
    warnings.warn(msg, PreflightWarning, stacklevel=3, skip_file_prefixes=RUN_BOUNDARY_FILES)


def _truth_outside_region(T_train, region, truth) -> list:
    """Per-direction messages for a truth outside a truncation region; [] when it is inside.

    ONE wording, two callers: build_posterior's truth-outside-the-region block (which warns, once, in
    its own words around these) and simulated_inference's region check. The latent inverse is taken
    under no_grad and compared on the CPU in float64, which is the dtype a region's bounds are stored
    in.
    """
    with torch.no_grad():
        z = T_train.inv(truth.reshape(1, -1)).detach().cpu().to(torch.float64)
    if bool(region.contains(z)[0]):
        return []
    sel = z[0, region.dims]
    bad = [f"direction {d}: truth {float(v):+.3g} outside [{float(a):.3g}, {float(b):.3g}]"
           for d, v, a, b in zip(region.dims, sel, region.lo, region.hi)
           if v < a or v > b]
    # contains() is False for a non-finite coordinate too, which neither comparison above names
    return bad or [f"direction {d}: truth {float(v)!r} not inside [{float(a):.3g}, {float(b):.3g}]"
                   for d, v, a, b in zip(region.dims, sel, region.lo, region.hi)]


def _parent_fisher_eigenvalues(parent_posterior) -> list[float] | None:
    """The eigenvalues of the rotation a narrowing round reuses: its parent posterior's own record of
    them. None when there is no parent, the parent carries no manifest, or its record holds none (an
    unrotated parent, or one whose eigenvalues were themselves unknown)."""
    body = getattr(getattr(parent_posterior, "manifest", None), "body", None) or {}
    evals = (body.get("transform") or {}).get("fisher_eigenvalues")
    return None if evals is None else [float(v) for v in evals]


# ── Step 1: Synthetic data ──────────────────────────────────────────────────
@public_entry
def generate_observations(cfg: SimConfig, *, name: str = "", note: str = "", fig_sink=None,
                          store=None, if_name_taken: str = "refuse") -> LoadedObservation:
    """
    Simulate a ground-truth observation matching experimental conditions, and WRITE it as an
    observation artifact (the trace figure, the payload, and a manifest carrying the source cell,
    its ground truth and its inits) so a fresh session can put itself back where inference ran.

    Simulates on the record clock (core/SBI/clock.py): the transient at dt_nd_min, the step the prior's
    stability screen certified, then a whole number of fine steps per frame, none coarser than dt_nd_min,
    keeping one point per frame at the physical sampling rate dt_exp over T_obs — exactly mirroring what
    the training loop produces.

    ``if_name_taken``: "refuse" (the default) or "unnamed", what the write at the end does with a name
    another observation took while this one was simulated (the entry found it free): refused, as the
    entry refuses one, or dropped, the observation saved without a name, under its id, with a warning
    that says so. The window asks for "unnamed"; the command line never does.
    """
    store = resolve_store(store)
    store.assert_name_free("observation", name)      # before the simulation, not at the write
    check_if_name_taken(if_name_taken)
    t = cfg.t  # full pre-simulated ND time vector at dt_nd_min

    # Ground-truth rescale and forcing params as (1, n) tensors
    forcing_gt = torch.tensor([[val for val, _ in cfg.force_params_dict.values()]], dtype=cfg.hw.dtype, device=cfg.hw.device)
    rescale_gt = torch.tensor([[val for val, _ in cfg.rescale_params.values()]], dtype=cfg.hw.dtype, device=cfg.hw.device)
    # TIER 1 (a box that declares T instead of f_scale): substitute the DERIVED f_scale into T's column before anything
    # simulates. A no-op for a box that declares f_scale. `sim_rescale_idx` is what the force
    # builders and gen_chi_raw must then be given -- handed the INFERRED index, which names T and
    # no f_scale, each raises RuntimeError (core.forcing.require_simulator_index) before it builds
    # a drive or simulates anything.
    rescale_gt = derived.to_sim_rescale(cfg.params_tensor, rescale_gt, cfg.rescale_idx,
                                       *cfg.tier1_args)
    # The force scale this observation is really simulated at, for its record: derived on the tier-1
    # box, the cell's declared one otherwise, and none on a box whose simulator has no force scale.
    sim_f_idx = cfg.sim_rescale_idx.get("f_scale")
    simulated_f_scale = None if sim_f_idx is None else float(rescale_gt[0, sim_f_idx])

    # Ground-truth t_scale for this observation
    t_scale_gt = rescale_gt[:, cfg.rescale_idx["t_scale"]].item()

    # Compute ND quantities for this observation (same logic as training loop): its record clock, the
    # transient at dt_nd_min and then a whole number of fine steps per frame of exactly dt_nd_gt, so the
    # observation is the cell at t_scale_gt with frames dt_exp apart and its drive's clock starting at
    # the first frame (core/SBI/clock.py).
    dt_nd_gt = cfg.dt_exp / t_scale_gt
    T_nd_obs = cfg.T_obs / t_scale_gt
    N_obs = int(T_nd_obs / dt_nd_gt)
    obs_clock = _clock.frame_clock(cfg.dt_exp, t_scale_gt, N_obs, cfg.dt_nd_min, cfg.steady_idx, CHUNK_LEN)
    n_fine_total = obs_clock.n_fine

    # OOD warning: NN was only trained on combinations with n_fine_total <= N_ND_MAX
    if n_fine_total > N_ND_MAX:
        warnings.warn(
            f"Synthetic GT observation out-of-distribution: n_fine_total={n_fine_total} "
            f"> N_ND_MAX={N_ND_MAX}. Network was trained only on combinations with "
            f"n_fine_total <= {N_ND_MAX}. Posterior may extrapolate poorly.",
            stacklevel=2, skip_file_prefixes=RUN_BOUNDARY_FILES,
        )

    # Cost ceiling: if simulation exceeds the pre-simulated grid, clip and update T_obs
    # so that log(T_obs) conditioning matches the actual trajectory length downstream.
    if n_fine_total > len(t):
        N_obs = (len(t) - cfg.steady_idx) // obs_clock.stride
        obs_clock = _clock.frame_clock(cfg.dt_exp, t_scale_gt, N_obs, cfg.dt_nd_min, cfg.steady_idx, CHUNK_LEN)
        n_fine_total = obs_clock.n_fine
        actual_T_obs = N_obs * cfg.dt_exp
        warnings.warn(
            f"Observation cost ceiling hit: requested T_obs={cfg.T_obs:.4f} exceeds "
            f"pre-simulated grid. Clipping N_obs to {N_obs} (actual T_obs={actual_T_obs:.4f}). "
            f"cfg.T_obs updated so downstream code sees the consistent value.",
            stacklevel=2, skip_file_prefixes=RUN_BOUNDARY_FILES,
        )
        cfg.T_obs = actual_T_obs  # keep log(T) conditioning consistent across pipeline

    # Publish the RESOLVED length (post-clipping) so downstream stages use this exact count instead
    # of re-deriving it. infer_and_visualize used to recompute int(cfg.T_obs / cfg.dt_exp), which is
    # algebraically the same but can differ by one sample -- and after the clip above it re-truncates
    # cfg.T_obs = N_obs*dt_exp back to N_obs-1. The observation and the PPC traces then had different
    # widths, and _emit_overlay_figures' shape guard dropped all five overlay figures without a word.
    cfg.n_obs = N_obs

    t_fine = obs_clock.grid(cfg.hw.dtype, cfg.hw.device)
    n_vars = cfg.inits_tensor.shape[-1]

    # The clock's segments: the transient, then recorded segments of at most CHUNK_LEN steps each
    n_segs_gt = obs_clock.n_segments

    x_scale = rescale_gt[:, cfg.rescale_idx["x_scale"]].unsqueeze(1)
    x_offset = rescale_gt[:, cfg.rescale_idx["x_offset"]].unsqueeze(1) if "x_offset" in cfg.rescale_idx else 0.0
    t_offset = rescale_gt[:, cfg.rescale_idx["t_offset"]].item() if "t_offset" in cfg.rescale_idx else 0.0

    def _spont_run(force_tensor):
        x_fine = pipeline.gen_obs(
            model=cfg.model, params=cfg.params_tensor, t=t_fine, inits=cfg.inits_tensor,
            force=force_tensor, n_segs=n_segs_gt, steady_idx=obs_clock.n_transient,
            state_dep_drift=cfg.state_dep_drift, var_idx=0,
            dtype=cfg.hw.dtype, device=cfg.hw.device, clock=obs_clock,
        )[0, :, :]
        return obs_clock.frames(x_fine)

    if cfg.has_forcing and not cfg.chi_mode:
        force = pipeline.build_nondim_sin_force_tensor(forcing_gt, None, rescale_gt,
                                                      cfg.forcing_idx, cfg.sim_rescale_idx,
                                                      t_dim=obs_clock.drive_times(cfg.hw.dtype, cfg.hw.device))
        x_nd = _spont_run(force)                                 # forced run -> Group G
        x_nd_spont = _spont_run(torch.zeros_like(force))         # spontaneous -> Groups A-F
        x_dim = helpers.rescale(x_nd, x_scale, x_offset)
        x_spont_dim = helpers.rescale(x_nd_spont, x_scale, x_offset)
        del x_nd, x_nd_spont, force
    else:
        # No single-frequency drive (spontaneous, or chi-mode which drives its own K-freq probe):
        # a single spontaneous run; the base observation IS the passive trace.
        zero_force = torch.zeros((1, forcing.n_force_channels(cfg.model, cfg.forcing_idx, n_vars),
                                  n_fine_total), dtype=cfg.hw.dtype, device=cfg.hw.device)
        x_spont_dim = helpers.rescale(_spont_run(zero_force), x_scale, x_offset)
        x_dim = x_spont_dim                                      # the observation IS the passive trace

    # Dimensional time vector for plotting, in SECONDS (N_obs points at dt_exp spacing). t_dim is
    # display-only (never fed to gen_stats), so converting cell-time-units -> s here makes every
    # downstream trace plot seconds without per-site conversion.
    s_per_cell = 1.0 / cfg.get_unit_conversion_factor("s")   # cell time unit (e.g. ms) -> seconds
    t_dim = (torch.arange(N_obs, dtype=cfg.hw.dtype) * cfg.dt_exp + t_offset) * s_per_cell
    t_dim = t_dim.unsqueeze(0)  # (1, N_obs), seconds

    # Summary statistics + conditioning vector. Layout: [S | log(T) | forcing]; log(T) is grouped
    # with the summary pathway. Keep this order in sync with gen_training_data and build_posterior.
    if cfg.chi_mode:
        # [S(49), Group G zeroed | log(T) | padded probe SET] -- probes at mult_k * Omega_0.
        # An OBSERVATION uses the deterministic grid, not the training sampler's jitter: this is a
        # specific measurement, and the PPC has to be able to reproduce its exact drive frequencies.
        obs_stats = pipeline.gen_stats(x_spont_dim, None, cfg.dt_exp, None, None, None,
                                       device=cfg.hw.device, spontaneous_only=True)
        obs_mults = chi.chi_multipliers_for(cfg)
        chi_block, _chi_mask = pipeline.gen_chi_block(
            cfg.model, cfg.params_tensor, rescale_gt, x_spont_dim, inits=cfg.inits_tensor,
            rescale_idx=cfg.sim_rescale_idx, multipliers=obs_mults, f0_nd=cfg.chi_f0, k_pad=cfg.chi_k_pad,
            bounds=cfg.chi_freq_bounds, max_cycles=cfg.chi_max_cycles,
            state_dep_drift=cfg.state_dep_drift, dtype=cfg.hw.dtype, device=cfg.hw.device, clock=obs_clock)
        # Record the ABSOLUTE probe frequencies this observation was measured at, so the PPC drives
        # the same experiment rather than re-deriving frequencies from each posterior sample's own
        # f_peak -- which would simulate a different experiment and make the PPC agree for the wrong
        # reason.
        cfg.chi_obs_freqs = (obs_mults.to(cfg.hw.device)
                             * chi.peak_freq(x_spont_dim, cfg.dt_exp).median()).detach()
        obs_stats = statistics.conditioning_rows(obs_stats, cfg.T_obs, chi_block.cpu())
    elif cfg.has_forcing:
        obs_stats = pipeline.gen_stats(
            x_spont_dim, x_dim, cfg.dt_exp,
            forcing_gt[:, cfg.forcing_idx["amp"]], forcing_gt[:, cfg.forcing_idx["freq"]],
            forcing_gt[:, cfg.forcing_idx["phase"]], device=cfg.hw.device,
        )
        obs_stats = statistics.conditioning_rows(obs_stats, cfg.T_obs, forcing_gt.cpu())
    else:
        obs_stats = pipeline.gen_stats(x_spont_dim, None, cfg.dt_exp, None, None, None,
                                       device=cfg.hw.device, spontaneous_only=True)
        obs_stats = statistics.conditioning_rows(obs_stats, cfg.T_obs)

    src = getattr(cfg, "sources", {}).get("cell")
    source = {
        "kind": "simulated",
        "cell": _file_ref(src, relative_to=config.RESOURCES_ROOT) if src else None,
        "params": {k: float(v) for k, (v, _) in cfg.params_dict.items()},
        "rescale": {k: float(v) for k, (v, _) in cfg.rescale_params.items()},
        "forcing": {k: float(v) for k, (v, _) in cfg.force_params_dict.items()},
        "inits": {k: float(v) for k, v in cfg.inits_dict.items()},
        "T_obs_s": float(cfg.T_obs / cfg.get_unit_conversion_factor("s")),
    }
    forcing_vals = ({k: float(v) for k, (v, _) in cfg.force_params_dict.items()}
                    if (cfg.has_forcing and not cfg.chi_mode) else {})
    return _write_observation(store, cfg, name, note, fig_sink, obs_stats, x_dim, t_dim,
                              title="Ground-truth trace", source=source, forcing_vals=forcing_vals,
                              simulated_f_scale=simulated_f_scale, if_name_taken=if_name_taken)


@public_entry
def build_experiment_observation(cfg: SimConfig, rec: "RecordingSet", *, name: str = "", note: str = "",
                                 fig_sink=None, store=None, if_name_taken: str = "refuse",
                                 drawn_around: str | None = None) -> LoadedObservation:
    """A bench recording set -> the observation artifact. Every file is checked, then every file hashed,
    BEFORE any compute (a blank or missing recording is a Refusal naming that recording's field here, not a
    traceback inside a worker, and before any other recording is read), then the mode's builder runs --
    refusing a bad drive before any lock-in -- and the artifact records the recordings, the drive and the
    context. ``if_name_taken`` is ``generate_observations``'s.

    ``drawn_around`` is the digest of the observation a narrowed posterior was drawn around, which
    ``experimental_inference`` hands on when the inference it makes this observation for refuses any other:
    recordings that build another observation are refused then, once they are built and before anything is
    written, under ``accept_other_observation`` and in the inference's own words. None refuses nothing."""
    store = resolve_store(store)
    store.assert_name_free("observation", name)      # with the file checks, before any compute
    check_if_name_taken(if_name_taken)
    named = [(rec.spont, "spont", None)] + [(p, "forced", f) for p, f in rec.forced]
    # The field each role answers to, for the front ends' tables: the passive recording, forced mode's
    # one driven recording, or a chi probe's recording (picked in the probe table).
    role_field = {"spont": "recording_spont",
                  "forced": "recording_probe" if cfg.observation_mode == "chi" else "recording_forced"}
    # Every recording is checked before the first is hashed: a second one missing was found only after the first
    # had been read whole.
    for p, role, f in named:
        # "is blank" for an empty path, "was not found" for a path with no file behind it: the same rule
        # and the same sentence the Inference step runs at the press.
        require_file(role_field[role], p, "recording")
        # Every driven chi recording states the frequency it was driven at, in Hz. Role-scoped on
        # purpose: `named`'s FIRST element is the passive recording, whose frequency is None BY
        # CONSTRUCTION, so an unscoped check would refuse every chi observation. A lock-in
        # aimed at a guessed mult_k * Omega_0 instead of the drive the bench applied decays like a sinc
        # -- a fraction of 1/T_obs off destroys the estimate, and nothing says so.
        if cfg.observation_mode == "chi" and role == "forced" and f is None:
            raise Refusal(f"chi mode: forced recording {p!r} has no drive frequency; every driven "
                          f"chi recording must state the frequency (Hz) it was driven at",
                          field="recording_probe")
    refs = []
    for p, role, f in named:
        r = _file_ref(p)
        r.update({"role": role, "freq_Hz": None if f is None else float(f)})
        refs.append(r)
    X_spont = file_manager.load_experimental_data(rec.spont, dtype=cfg.hw.dtype)
    if cfg.observation_mode == "chi":
        # Every `f` is a real frequency here: the file-check loop above refused a None one.
        forced = [(file_manager.load_experimental_data(p, dtype=cfg.hw.dtype), float(f))
                  for p, f in rec.forced]
        obs_stats, obs_data, t_dim = build_experiment_obs_chi(cfg, X_spont, forced, rec.T_obs_s, rec.F0_si)
    elif cfg.has_forcing:
        if len(rec.forced) != 1:
            raise Refusal(f"forced mode takes exactly one forced recording, got {len(rec.forced)}",
                          field="recording_forced")
        X_forced = file_manager.load_experimental_data(rec.forced[0][0], dtype=cfg.hw.dtype)
        obs_stats, obs_data, t_dim = build_experiment_obs(cfg, X_spont, X_forced, rec.T_obs_s,
                                                          rec.forcing_params_si or {})
    else:
        obs_stats, obs_data, t_dim = build_experiment_obs_spontaneous(cfg, X_spont, rec.T_obs_s)
    if drawn_around is not None:
        # The narrowed posterior's rule, once the recordings are built and before they are written: the inference
        # would refuse this observation only after its record was made.
        from .artifacts.manifest import tensor_digest
        built = tensor_digest(obs_stats)
        if built != drawn_around:
            raise Refusal(_another_observation_text(drawn_around, built) + _ANOTHER_OBSERVATION_FIX,
                          field="accept_other_observation")
    # The context _write_observation records is THIS recording's, not what the session's cfg last held:
    # the length of the trace that is plotted and eye-tested (the passive trace for spontaneous and chi,
    # the forced one for forced), which a simulated observation before it would otherwise have left.
    cfg.n_obs = int(obs_data.shape[-1])
    if cfg.observation_mode == "chi":
        # The frequencies the bench drove at, in CELL units and in rec.forced order: the units
        # generate_observations records and the lock-in above used. Without them the PPC falls back to
        # re-deriving mult_k * f_peak per posterior sample, which simulates a different experiment.
        cfg.chi_obs_freqs = torch.tensor([float(f) * cfg.freq_si_to_cell for _, f in rec.forced],
                                         dtype=cfg.hw.dtype, device=cfg.hw.device)
        cfg.chi_n_freqs = len(rec.forced)
    else:
        cfg.chi_obs_freqs = None
    forcing_vals = ({k: float(v) for k, (v, _) in cfg.force_params_dict.items()}
                    if (cfg.has_forcing and not cfg.chi_mode) else {})
    source = {"kind": "experimental", "recordings": refs, "T_obs_s": float(rec.T_obs_s),
              "F0_si": None if rec.F0_si is None else float(rec.F0_si),
              "forcing_params_si": None if rec.forcing_params_si is None else
              {k: float(v) for k, v in rec.forcing_params_si.items()}}
    return _write_observation(store, cfg, name, note, fig_sink, obs_stats, obs_data, t_dim,
                              title="Observed trace", source=source, forcing_vals=forcing_vals,
                              if_name_taken=if_name_taken)


def _another_observation_text(want: str, got: str) -> str:
    """What a posterior narrowed around the observation of digest ``want`` says of an observation of digest ``got``:
    the one sentence of the inference's refusal of it, of the observation stage's when it is made for that
    inference, and of the inference's warning when the other observation is accepted."""
    return (f"[tsnpe] this posterior is NOT AMORTIZED. TSNPE trained it on a prior restricted to a "
            f"region drawn around the observation with digest {want}; the observation supplied has digest "
            f"{got}. Near that observation (the same cell re-simulated with new noise, say) it is "
            f"valid; anywhere else the flow has never seen a training row and extrapolates confidently rather "
            f"than returning the prior.")


#: What the refusal of another observation adds to ``_another_observation_text``: the way past it.
_ANOTHER_OBSERVATION_FIX = (" Use the recorded observation or an amortized posterior. To run anyway, "
                            "pass Accept(other_observation=True); the inference will record it.")


def _write_observation(store, cfg, name, note, fig_sink, x_obs, obs_data, t_dim, *, title, source, forcing_vals,
                       simulated_f_scale: float | None = None, if_name_taken: str = "refuse"):
    """The one write site for both observation stages: the payload, the trace figure, and the manifest
    carrying the mode, the conditioning geometry, the digest, the context and the source. Read back
    through the loader, exactly as a later load would verify it.

    ``simulated_f_scale`` is the force scale a simulated observation was really simulated at; when
    given, the record's ``config`` carries it. A recording passes none. ``if_name_taken`` is the stage's,
    for the write."""
    from .artifacts.manifest import conditioning_block, tensor_digest, tensor_to_json
    digest = tensor_digest(x_obs)
    with store.create("observation", cfg, name=name, note=note, if_name_taken=if_name_taken) as w:
        if simulated_f_scale is not None:
            w.config["simulated_f_scale"] = float(simulated_f_scale)
        file_manager.atomic_torch_save({"x_obs": x_obs.detach().cpu(), "obs_data": obs_data.detach().cpu(),
                                        "t_dim": t_dim.detach().cpu()}, w.payload("observation.pt"))
        visualizers.plot(t_dim.squeeze(0).cpu().detach().numpy(), obs_data[0, :].cpu().detach().numpy(),
                         title=title, labels=(labels.axis_label("t", "s"), labels.axis_label("x", cfg.length_unit)),
                         sink=w.fig_sink(fig_sink))
        w.fingerprints["x_obs"] = digest
        w.body = {"mode": cfg.observation_mode, "conditioning": conditioning_block(cfg), "x_obs_digest": digest,
                  "T_obs_cell": float(cfg.T_obs),
                  "n_obs": int(cfg.n_obs) if cfg.n_obs is not None else int(obs_data.shape[-1]),
                  "forcing_vals": forcing_vals,
                  "chi_obs_freqs": tensor_to_json(getattr(cfg, "chi_obs_freqs", None)),
                  "source": source}
    return store.load_observation(cfg, w.id)


# ── Step 2: Prior construction ──────────────────────────────────────────────




def training_identity(cfg: SimConfig, prior, run_size: int, n_runs: int, truncation=None) -> dict:
    """The simulation identity, as the dict training_checkpoint digests. A delegate to
    core.artifacts.identity.SimulationIdentity, kept under this name for this module's readings, which
    compute it before a training starts (``training_reading``, ``matching_fits``, ``fresh_run_near_misses``)
    and pass whatever they hold for a prior -- a LoadedPrior, or a stub that must fail open."""
    from .artifacts.identity import SimulationIdentity
    return SimulationIdentity.from_cfg(cfg, prior, run_size, n_runs, truncation=truncation).to_dict()


def _training_run_size(cfg: SimConfig, size_cap: int) -> int:
    """Rows per training batch: the hardware batch, capped. A CEILING, never a replacement.

    THE one resolution, because build_posterior and fresh_run_near_misses must agree to the row: the
    run size is part of the simulation identity, so a detector that resolved it differently would look
    in a directory the run never touches. The old Posterior tab did exactly that -- `cap or _hw_batch(cfg)`
    against the stage's `min(hw, cap)` -- and with a cap above the hardware batch it asked about the
    wrong cache. Pure; the announcements stay in build_posterior.
    """
    return _capped_run_size(cfg.hw.batch_size, size_cap)


def _capped_run_size(hw_batch: int, size_cap: int) -> int:
    """_training_run_size on the hardware batch alone. Split out so training_preview resolves the width
    with the SAME expression before any config exists: the budget group is on screen at launch, when
    there is a hardware batch but no config to read it from."""
    return min(size_cap, hw_batch) if size_cap else hw_batch


def fresh_run_near_misses(cfg: SimConfig, prior, *, num_runs=None, run_size_cap=None, truncation=None,
                          checkpoint_every=None, store=None) -> list:
    """training_checkpoint.near_miss_siblings for the identity build_posterior WOULD use. [] when
    checkpointing resolves to off, when the run's own cache already holds batches (a resume), or when
    no committed sibling is one field away. Pure; fails open for a stub prior
    (``SimulationIdentity.from_cfg`` records its fingerprint as None).

    Once the old Posterior tab's detector; no page calls it today. build_posterior asks
    ``training_checkpoint.near_miss_siblings`` the same question itself, of the same identity at the same
    run size (``_training_run_size``) under the same store root, so the question the user is asked and
    the refusal that follows can never disagree about which directory this run will touch. This answer
    is advisory; the stage's own is binding.
    """
    ck_every = TRAINING_CHECKPOINT_EVERY if checkpoint_every is None else int(checkpoint_every)
    if not ck_every:
        return []                            # nothing is read or written, so nothing is near
    store = resolve_store(store)
    n_runs = TRAINING_NUM_RUNS if num_runs is None else int(num_runs)
    size_cap = TRAINING_RUN_SIZE if run_size_cap is None else int(run_size_cap)
    ident = training_identity(cfg, prior, _training_run_size(cfg, size_cap), n_runs,
                              truncation=truncation)
    root = store.kind_dir("simulation")
    if (training_checkpoint.peek(training_checkpoint.resolve_dir(ident, root)) or {}).get("batches_done"):
        return []                            # this IS a resume; there is nothing to warn about
    return training_checkpoint.near_miss_siblings(ident, root)


def _cfg_for_a_reading(cfg):
    """``cfg`` as a reading may hand it to the simulation identity, which asks the time grid its length. A config makes
    that grid the first time it is read, on its own device, and keeps it, so a reading would leave millions of points
    on the graphics card, and fail with the card. A config that holds its grid, or a stand-in with none to make, is
    handed back as it is. Any other gets a shallow copy holding the grid ``SimConfig.t``'s own lines make for a twin of
    it on the ``meta`` device, which has a shape and allocates nothing. Nothing is written on ``cfg``."""
    make = getattr(getattr(type(cfg), "t", None), "func", None)
    if make is None or "t" in vars(cfg):
        return cfg
    twin, view = copy.copy(cfg), copy.copy(cfg)
    twin.hw = copy.copy(cfg.hw)
    twin.hw.device = torch.device("meta")
    view.__dict__["t"] = make(twin)
    return view


@dataclass(frozen=True)
class TrainingReading:
    """What a training at a given budget WOULD do with the saved simulation sets, read from the disk alone:
    the half of ``TrainingPreview`` that asks the graphics card nothing, for a page that reads it as a person
    types. ``checkpoint``, ``batches_done``, ``siblings``, ``cadence`` and ``checkpoint_error`` are the
    preview's. ``sibling_diffs``: every other saved set with everything it differs in
    (``training_checkpoint.SiblingDifference``, the most batches first), held only when this run would start
    a set of its own: () with the cadence off, a config or a prior missing, batches in this run's own set, or
    a ``checkpoint_error``. ``width``: the rows per batch in every state, the one handed in, else the stage's
    for this config; None with no config, or one that cannot say.
    """
    checkpoint: str
    batches_done: int
    siblings: str
    sibling_diffs: tuple
    cadence: int
    checkpoint_error: str | None
    width: int | None


def training_reading(cfg, prior, *, num_runs: int, run_size_cap: int, checkpoint_every=None, truncation=None,
                     store=None, width=None) -> TrainingReading:
    """The saved simulation sets as build_posterior would meet them at this budget. Reads the store, writes
    nothing, asks the graphics card nothing, and NEVER RAISES on what it reads: a failure building the
    identity, resolving the store, peeking the state or walking the other sets lands in ``checkpoint_error``,
    with ``checkpoint`` "new" and nothing else held. ``training_preview`` is this and the memory figures.

    ONE RESOLUTION, THE STAGE'S, as the preview's docstring tells it, and every other set is read once: the
    line and the differences are made from the same walk. ``width`` is handed in by the preview, which has
    resolved its hardware; else it is the stage's own, read from the config in every state, since a page says
    what a training will simulate before a prior is held. No hardware is detected for it: a config that cannot
    say holds none, and is said only inside the guarded block, where the cache is read. INTS ONLY, as the
    preview's: ``num_runs``, ``run_size_cap`` and ``checkpoint_every`` are what the boxes hold after their rules
    passed.
    """
    n_runs, size_cap = int(num_runs), int(run_size_cap)
    if width is None and cfg is not None:
        with contextlib.suppress(Exception):
            width = _training_run_size(cfg, size_cap)
    # The cache, in build_posterior's order: the cadence first (nothing is read when it is off), then
    # the identity, the directory under the store the run writes to, and its committed state.
    cadence = TRAINING_CHECKPOINT_EVERY if checkpoint_every is None else int(checkpoint_every)
    checkpoint, batches_done, siblings, sibling_diffs, checkpoint_error = "new", 0, "", (), None
    if not cadence:
        checkpoint = "off"
    elif cfg is None or prior is None:
        checkpoint = "needs_config"
    else:
        try:
            width = _training_run_size(cfg, size_cap) if width is None else width
            ident = training_identity(_cfg_for_a_reading(cfg), prior, width, n_runs, truncation=truncation)
            root = resolve_store(store).kind_dir("simulation")
            state = training_checkpoint.peek(training_checkpoint.resolve_dir(ident, root)) or {}
            if state.get("batches_done"):
                batches_done = int(state["batches_done"])
                checkpoint = "resume_complete" if state.get("complete") else "resume_partial"
            else:
                rows = list(training_checkpoint._sibling_diffs(ident, root))
                siblings = training_checkpoint._siblings_line(rows)
                sibling_diffs = training_checkpoint._differing(ident, rows)
                checkpoint = "new_with_siblings" if siblings else "new"
        except Exception as e:               # noqa: BLE001 -- a status line must never raise
            checkpoint, batches_done, siblings, sibling_diffs = "new", 0, "", ()
            checkpoint_error = f"{type(e).__name__}: {e}"
    return TrainingReading(checkpoint=checkpoint, batches_done=batches_done, siblings=siblings,
                           sibling_diffs=sibling_diffs, cadence=cadence, checkpoint_error=checkpoint_error,
                           width=width)


def matching_fits(cfg, prior, *, num_runs, run_size_cap, hidden_features, num_transforms, learning_rate,
                  stop_after_epochs, max_num_epochs, checkpoint_every, store=None) -> tuple:
    """The kept trainings build_posterior would name as ones it could resume instead of this training: what
    it hands ``fit_state.matching_kept_fits`` before its fit, asked before anything is spent. It answers for an
    amortized training that keeps its fit: a narrowing round's identity holds its region, which this does not
    take. Each argument is the stage's, None for the configuration's own. () when the cadence is off (the stage
    then keeps no fit), a config or a prior is missing, or the kept trainings cannot be listed. Reads the store
    and the records, writes nothing, asks the graphics card nothing, NEVER RAISES.

    THE ONE LINE THAT IS NOT THE STAGE'S is ``z_score_x``. The stage reads it off the network it has built,
    which does not exist here: a network standardises its own summaries exactly when it holds a probe set,
    and ``build_embedding_net`` gives it one exactly in chi mode.
    """
    try:
        ck_every = TRAINING_CHECKPOINT_EVERY if checkpoint_every is None else int(checkpoint_every)
        if not ck_every or cfg is None or prior is None:
            return ()
        n_runs = TRAINING_NUM_RUNS if num_runs is None else int(num_runs)
        size_cap = TRAINING_RUN_SIZE if run_size_cap is None else int(run_size_cap)
        max_ep = TRAINING_MAX_NUM_EPOCHS if max_num_epochs is None else int(max_num_epochs)
        hf = NSF_HIDDEN_FEATURES if hidden_features is None else int(hidden_features)
        nt = NSF_NUM_TRANSFORMS if num_transforms is None else int(num_transforms)
        lr = TRAINING_LEARNING_RATE if learning_rate is None else float(learning_rate)
        patience = TRAINING_STOP_AFTER_EPOCHS if stop_after_epochs is None else int(stop_after_epochs)
        settings = pipeline.fit_settings(
            model=DENSITY_ESTIMATOR, hidden_features=hf, num_transforms=nt, num_bins=NSF_NUM_BINS,
            learning_rate=lr, stop_after_epochs=patience, max_num_epochs=max_ep,
            batch_size=TRAINING_BATCH_SIZE,
            z_score_x="none" if cfg.chi_mode else "independent",
            device=cfg.hw.device, dtype=cfg.hw.dtype, num_rounds=TRAINING_NUM_ROUNDS)
        simulation = training_identity(_cfg_for_a_reading(cfg), prior, _training_run_size(cfg, size_cap), n_runs)
        identity = {"simulation": simulation, "batches": n_runs, "code": fit_state.loaded_code(),
                    "constants": fit_state.constants(), "libraries": fit_state.loaded_libraries(),
                    "settings": settings}
        return tuple(fit_state.matching_kept_fits(resolve_store(store), identity))
    except Exception:                        # noqa: BLE001 -- a page's fact must never raise
        return ()


@dataclass(frozen=True)
class TrainingPreview:
    """What a training run at a given budget WOULD do, as build_posterior resolves it: every number the
    budget group's three lines show, so the lines only format.

    ``width`` / ``hw_batch``: rows per batch after the cap, and the hardware batch it is capped from --
    always ints, because the hardware always resolves. ``n_fine`` / ``n_vars``: the worst-case geometry
    the memory estimate assumed; None when that arithmetic failed. ``need_elements`` /
    ``have_elements``: pipeline's own peak for one batch and the planner's budget; None off CUDA (the
    planner never splits a batch there) and on a failure, which ``estimate_error`` then names.
    ``checkpoint``: "off" | "needs_config" | "resume_complete" | "resume_partial" |
    "new_with_siblings" | "new". ``checkpoint_error`` names a failure to build the identity or read
    the cache; ``checkpoint`` is then "new" with ``batches_done`` 0 and ``siblings`` "", so a front end
    reads the error first. ``cadence``: the checkpoint cadence the run would use, 0 = off.
    ``device_type`` / ``itemsize``: the resolved hardware, for the CUDA-only line and the GiB figure.
    ``sibling_diffs``: ``TrainingReading``'s.
    """
    n_runs: int
    width: int
    hw_batch: int
    n_fine: int | None
    n_vars: int | None
    need_elements: int | None
    have_elements: int | None
    estimate_error: str | None
    checkpoint: str
    batches_done: int
    siblings: str
    cadence: int
    checkpoint_error: str | None
    device_type: str
    itemsize: int
    sibling_diffs: tuple = ()


def training_preview(cfg, prior, *, num_runs: int, run_size_cap: int, truncation=None,
                     checkpoint_every=None, store=None, hw=None) -> TrainingPreview:
    """What build_posterior WOULD do at this budget, for the budget group's three lines. Reads the store
    and writes nothing; copies nothing (a reader, not a public entry); NEVER RAISES.

    ONE RESOLUTION, THE STAGE'S. The lines used to derive their own answers: the width through a helper
    of the old Posterior tab's, the cache directory under the process-default root instead of the store the run
    writes to, and the cadence from config.TRAINING_CHECKPOINT_EVERY -- the LIVE module copy, where the
    stage reads this module's import-time binding. Each was a way for the line to say one thing and the
    run to do another. Here, as build_posterior and fresh_run_near_misses resolve them: the width is
    _capped_run_size (what _training_run_size returns); the identity is training_identity; the
    directory is resolve_dir under the given or default store's kind_dir("simulation"), and the state
    and the siblings are read under that same root; the cadence is TRAINING_CHECKPOINT_EVERY as bound
    here, or ``checkpoint_every``; the memory figures are pipeline's own peak_sim_elements and
    sim_memory_budget_elements, with n_vars from _observation_inits (the initial-condition width a
    training batch is simulated from -- len(cfg.inits_dict) is 0 on a config with no cell).

    INTS ONLY: ``num_runs`` and ``run_size_cap`` are what the boxes hold after their rules passed. The
    Narrowing round step does not call this while a box is blank or out of rule.

    THE NO-CONFIG BRANCH IS EXPLICIT, because the budget group is on screen at launch with no config.
    The hardware is ``cfg.hw``, else ``hw`` (a device a caller hands in), else detect_device(),
    so ``width`` and ``hw_batch`` always resolve. With ``cfg is None`` the memory geometry is the
    hardware defaults (n_fine = N_ND_MAX, 3 state variables, no steady-state cut, one force channel),
    and ``checkpoint`` is "needs_config" when the config or the prior is None (the prior is part of the
    identity). Checkpointing off is decided first, before anything is read.

    FAIL-SOFT. A config it cannot read (the gate tests' object() sentinel, a stub) or a planner that
    raises lands in ``estimate_error``; a failure building the identity, resolving the store, peeking
    the state or describing the siblings lands in ``checkpoint_error``. A status line that raised
    would take the whole page down with it.
    """
    hw = getattr(cfg, "hw", None) or hw or config.detect_device()
    n_runs, size_cap = int(num_runs), int(run_size_cap)
    width = _capped_run_size(hw.batch_size, size_cap)

    # The memory figures: the worst geometry the Sobol pre-filter admits, at this width, through the
    # planner's own cost model. Off CUDA _max_sim_batch returns the batch unchanged, so there is nothing
    # to estimate and the elements stay None.
    n_fine = n_vars = need = have = estimate_error = None
    try:
        if cfg is None:
            n_fine, n_vars, steady, n_ch = N_ND_MAX, 3, 0, 1
        else:
            n_fine = min(N_ND_MAX, int(cfg.t.shape[0]))
            n_vars = int(_observation_inits(cfg).shape[-1])
            steady = int(cfg.steady_idx)
            n_ch = forcing.n_force_channels(cfg.model, cfg.forcing_idx, n_vars)
        if hw.device.type == "cuda":
            # var_idx=0 on the training path, so exactly one variable is kept (n_out = 1).
            need = pipeline.peak_sim_elements(width, n_fine, steady, n_vars, n_ch, 1)
            have = pipeline.sim_memory_budget_elements(hw.device, hw.dtype)
    except Exception as e:                   # noqa: BLE001 -- a status line must never raise
        n_fine = n_vars = need = have = None
        estimate_error = f"{type(e).__name__}: {e}"

    reading = training_reading(cfg, prior, num_runs=n_runs, run_size_cap=size_cap, truncation=truncation,
                               checkpoint_every=checkpoint_every, store=store, width=width)
    return TrainingPreview(n_runs=n_runs, width=width, hw_batch=int(hw.batch_size), n_fine=n_fine,
                           n_vars=n_vars, need_elements=need, have_elements=have,
                           estimate_error=estimate_error, checkpoint=reading.checkpoint,
                           batches_done=reading.batches_done, siblings=reading.siblings,
                           cadence=reading.cadence, checkpoint_error=reading.checkpoint_error,
                           device_type=hw.device.type, itemsize=int(hw.dtype.itemsize),
                           sibling_diffs=reading.sibling_diffs)


def _near_miss_lines(ckpt_dir, near) -> str:
    """The three richest near misses, one line each: what they hold, and the single field that differs."""
    out = []
    for r in near[:3]:
        st = training_checkpoint.peek(ckpt_dir.parent / r["name"]) or {}
        out.append(f"  {r['name']}: {r['batches']:,} batches "
                   f"({'complete' if st.get('complete') else 'partial'}) -- differs only in "
                   f"{r['field']}: this run {r['mine']!r}, that cache {r['theirs']!r}")
    return "\n".join(out)


def _near_miss_message(ckpt_dir, near) -> str:
    """The near-miss cache refusal's text. The spend it prevents is days of simulation, so it names the
    field, BOTH values, and the two ways out -- continue that cache, or say explicitly that this is a
    new run.
    Only the keyword is named: the button and the flag come from the front-end tables
    (core/gui/fields.py, core/tool/fields.py), keyed by the Refusal's field."""
    return (f"This run would start a NEW simulation cache at {ckpt_dir} from zero, but a committed "
            f"cache ONE setting away exists:\n" + _near_miss_lines(ckpt_dir, near) +
            f"\nIf you meant to continue that cache, set {near[0]['field']} back to "
            f"{near[0]['theirs']!r}. To start a new cache anyway, pass new_run=True.")


def _no_cache_message(ckpt_dir, near) -> str:
    msg = f"resume='require' but there is no resumable cache at {ckpt_dir}."
    if near:
        msg += "\nA committed cache ONE setting away exists:\n" + _near_miss_lines(ckpt_dir, near)
    return msg


@public_entry
def build_prior(cfg: SimConfig, ref: str | None, build_new: bool,
                *, name: str = "", note: str = "", fig_sink=None, store=None,
                num_iterations: int | None = None, sweep_batch: int | None = None,
                max_sets: int | None = None, walk_step: float | None = None,
                stability_units: float | None = None,
                min_cluster_size: int | None = None,
                min_samples: int | None = None,
                if_name_taken: str = "refuse") -> LoadedPrior:
    """
    Load a prior artifact by name or id, or construct a new product prior and WRITE it at once:
        ProductPrior = ND parameter prior x rescaling prior x forcing prior

    Returns a LoadedPrior -- the artifact's id and manifest travel with the prior, so a posterior
    trained from it can name its parent. A built prior is unnamed until store.rename gives it a
    name (the GUI's Save button); nothing is ever in memory only, which is what makes the
    checkpoint identity's prior fingerprint reproducible after this process ends.

    :param cfg: Pipeline configuration.
    :param ref: a prior artifact's name or id; None when building.
    :param build_new: True to construct from scratch.
    :param name: the artifact's name ("" = unnamed) when building. A name already taken is refused
                     HERE, at the entry, not by the write at the end: the stage (the stability
                     screen, then the clustering and the mixture fit) takes minutes on the card and
                     far longer on the CPU, and there is no reason to spend it to learn the name is
                     in use.
    :param note: free-text note recorded on the artifact when building.
    :param fig_sink: Optional (title, fig) -> None display callback for the corner plot. Every front end
                     passes one; a stage given None closes what it draws (a build saves the PNG into
                     the artifact first).
    :param store: the ArtifactStore to read/write; None = the process default.
    :param num_iterations: GLOBAL sweep rounds; None = config.PRIOR_SWEEP_ITERATIONS.
    :param sweep_batch: candidates per global round; None = config.PRIOR_SWEEP_BATCH (0 = follow the
                     hardware batch). ⚠ NOT a speed knob -- see the note at the constant (527 s at
                     batch 2048 against >70 min unfinished at 32; the sweep is iteration-bounded).
    :param max_sets: accepted sets that stop the LOCAL flood-fill; None = config.PRIOR_SWEEP_MAX_SETS.
    :param walk_step: flood-fill random-walk stride; None = config.PRIOR_SWEEP_STEP.
    :param stability_units: ND time units the stability screen integrates over; None =
                     config.STABILITY_SWEEP_ND_UNITS. This defines what "stable" MEANS, so changing
                     it changes the prior's support, not just how long the sweep takes.
    :param min_cluster_size: HDBSCAN floor on an island; None = config.PRIOR_CLUSTER_MIN_SIZE.
    :param min_samples: HDBSCAN density conservatism; None = config.PRIOR_CLUSTER_MIN_SAMPLES.
                     ⚠ These two are the CLUSTERING stage, not the sweep: HDBSCAN's label count is
                     handed straight to the GMM's n_components, so they set how many modes the
                     prior has. A prior with a different component count is a different prior.
    :param if_name_taken: "refuse" (the default) or "unnamed": what the write at the end does with a
                     name another prior took while this one was swept (the entry found it free):
                     refused, as the entry refuses one, though the sweep is then lost; or dropped, the
                     prior saved without a name, under its id, with a warning that says so. The window
                     asks for "unnamed"; the command line never does.
    :return: A LoadedPrior wrapping the artifact's ProductPrior (ND x rescale x forcing).

    ⚠ WHY THESE ARE PARAMETERS AND NOT "JUST SET THE CONFIG CONSTANT" -- the same reason
    build_posterior's budget is: this module does `from .config import PRIOR_SWEEP_ITERATIONS, ...`,
    which SNAPSHOTS them at import, so a caller writing `config.PRIOR_SWEEP_ITERATIONS = 10` is a
    silent no-op and the sweep runs at 50 anyway with nothing to say otherwise.
    """
    store = resolve_store(store)
    # BEFORE THE SPEND, not at the write: create() refuses a duplicate name, and it runs after the
    # sweep. Uniform across every stage (see build_posterior, the observation stages, validate and
    # infer), and a no-op for the unnamed default.
    store.assert_name_free("prior", name)
    check_if_name_taken(if_name_taken)
    # FIRST, before the stability sweep: is this chi configuration the one you meant? The
    # prior itself is chi-independent, so this is here purely to fail at the START of a session
    # rather than after its first expensive stage.
    _assert_chi_config_is_deliberate(cfg)

    # User-model guard: the bounds ND section order MUST equal the compiled param order (torch.unbind
    # binds columns positionally). A hand-edited JSON over a stale Bounds file would mis-bind silently.
    # One check, shared with the mask audit, which loads a prior to simulate from it too.
    _assert_user_model_in_sync(cfg)

    if not build_new and ref is not None:
        loaded = store.load_prior(cfg, ref)
        # A stage given no sink closes what it draws, as the build branch below does through its
        # writer's sink (ArtifactWriter.fig_sink). Handing None on to visualize_dist reached its
        # bare-library plt.show(), which under the tool's Agg backend only warns "non-interactive" and
        # never closes the corner figure: one leaked figure per load for the life of the process.
        sink = fig_sink if fig_sink is not None else (lambda _title, fig: plt.close(fig))
        visualizers.visualize_dist(loaded.nd_prior, labels=cfg.labels, title="Prior (loaded)", sink=sink)
        return loaded

    # --- Build from scratch ---

    # 3. ND parameter prior (stability-filtered GMM)
    # Stability is a per-parameter property — screen on a short fixed-length trajectory
    # (STABILITY_SWEEP_ND_UNITS) rather than the full master grid. The global sweep and the
    # local walk both integrate the whole of t_stab, so every kept point passed one test.
    # THE SEVEN SWEEP AND CLUSTERING KNOBS, resolved here (None -> the config constant) and refused here,
    # before cfg.t is sliced and before the sweep. Four of them used to travel as
    # None and be resolved -- min_cluster_size and min_samples CLAMPED, max(2, ...) -- inside gen_prior,
    # so a 1 became a 2 nobody chose and the manifest's knobs recorded None for values the sweep did
    # use. gen_prior and the manifest now get the resolved numbers. The load branch above returned
    # before this line, so a load never reads -- and never refuses -- any of them.
    n_iter = require_at_least("num_iterations",
                              PRIOR_SWEEP_ITERATIONS if num_iterations is None else num_iterations, 1)
    # The sweep's batch is its OWN knob, not the training batch. They were the same number,
    # and because the sweep is ITERATION-bounded rather than accept-bounded, shrinking that number for
    # a cheap run made the prior worse WITHOUT making it faster -- 527 s at batch 2048 against >70 min
    # and unfinished at batch 32. PRIOR_SWEEP_BATCH = 0 keeps the historical behaviour (follow the
    # hardware batch), which is still what a real run wants; see config for when to set it.
    sweep_batch_r = require_at_least("sweep_batch", PRIOR_SWEEP_BATCH if sweep_batch is None else sweep_batch, 0)
    max_sets_r = require_at_least("max_sets", PRIOR_SWEEP_MAX_SETS if max_sets is None else max_sets, 1)
    walk_step_r = require_positive("walk_step", PRIOR_SWEEP_STEP if walk_step is None else walk_step)
    stab_units = require_positive("stability_units",
                                  STABILITY_SWEEP_ND_UNITS if stability_units is None else stability_units)
    min_cluster_size_r = require_at_least(
        "min_cluster_size", PRIOR_CLUSTER_MIN_SIZE if min_cluster_size is None else min_cluster_size, 2)
    min_samples_r = require_at_least(
        "min_samples", PRIOR_CLUSTER_MIN_SAMPLES if min_samples is None else min_samples, 1)
    # Before the sweep, not at the record's write after it: the prior's record and every simulation on a tier-1
    # box read Boltzmann's constant in the cell's units.
    _refuse_a_tier1_box_whose_units_name_no_force(cfg)
    # AFTER every knob rule above (and the name check and chi guard before them): a refused build must
    # not announce a construction it never performs.
    log.info("Constructing the prior from scratch.")
    sweep_batch = sweep_batch_r or cfg.hw.batch_size          # a TYPED 0 = follow the hardware batch
    n_stab_fine = int(stab_units / cfg.dt_nd_min)
    t_stab = cfg.t[:n_stab_fine]
    prior_segs = max(1, math.ceil(n_stab_fine / CHUNK_LEN))
    nd_prior = pipeline.gen_prior(
        model=cfg.model, t=t_stab,
        global_batch_size=sweep_batch,
        local_batch_size=(sweep_batch // 2),
        segs=prior_segs,
        prior_bounds=cfg.nd_params_bounds,
        state_dep_drift=cfg.state_dep_drift,
        num_iterations=n_iter,
        n_max=max_sets_r, step=walk_step_r,
        min_cluster_size=min_cluster_size_r, min_samples=min_samples_r,
        # geometric/log box on the ND params that asked for one: a user model's own per-parameter
        # choice, else config.REPARAM_LOG_PARAMS. See _log_params_for.
        log_mask=nd_log_mask(cfg, log_params=_log_params_for(cfg)),
        dtype=cfg.hw.dtype, device=cfg.hw.device,
    )

    nd_log = nd_log_mask(cfg, log_params=_log_params_for(cfg))
    gmm = _find_nd_gmm(nd_prior)
    with store.create("prior", cfg, name=name, note=note, if_name_taken=if_name_taken) as w:
        file_manager.save_mix_dist(nd_prior, str(w.payload("prior.pt")),
                                   model=cfg.model, param_keys=list(cfg.params_dict.keys()))
        visualizers.visualize_dist(nd_prior, labels=cfg.labels, title="Prior", sink=w.fig_sink(fig_sink))
        w.fingerprints["gmm"] = _gmm_fingerprint(nd_prior)
        knobs = {"num_iterations": n_iter, "sweep_batch": sweep_batch, "max_sets": max_sets_r,
                 "walk_step": walk_step_r, "stability_units": stab_units,
                 "min_cluster_size": min_cluster_size_r, "min_samples": min_samples_r}
        w.config.update(knobs)
        w.body = {
            "gmm": {"n_components": int(gmm.mixture_distribution.probs.numel()) if gmm is not None else None,
                    "param_keys": list(cfg.params_dict),
                    "box": {"nd_lows": [float(b[0]) for _, b in cfg.params_dict.values()],
                            "nd_highs": [float(b[1]) for _, b in cfg.params_dict.values()],
                            "log_mask": [bool(v) for v in nd_log.tolist()]}},
            "sweep": dict(knobs),
            # gen_prior does not return the accepted count; recorded honestly as unknown.
            "stability": {"accepted_sets": None, "iterations": n_iter},
        }
    return store.load_prior(cfg, w.id)


def _refuse_a_tier1_box_whose_units_name_no_force(cfg: SimConfig) -> None:
    """Refuse, under the units, a box that declares the temperature in place of the force scale when its units
    cannot give Boltzmann's constant in the cell's units (``SimConfig.k_b_cell``), which needs a force unit and a
    length unit: the force scale is derived from the temperature with it. Every other box passes untouched."""
    if not derived.uses_derived_f_scale(cfg.rescale_idx):
        return
    try:
        cfg.k_b_cell
    except ValueError:
        units = " ".join(str(unit) for unit in cfg.units_dict)
        raise Refusal(f"The units must name a force unit and a length unit, such as pN and nm, for a bounds file that "
                      f"declares the temperature {derived.TEMPERATURE_PARAM} in place of the force scale, which is "
                      f"derived from it with Boltzmann's constant in those units; got '{units}'.",
                      field="units") from None


def build_rescale_prior(cfg: SimConfig) -> Distribution:
    """
    Construct the rescaling-parameter prior from cell file bounds.

    Scale parameters (names containing 'scale') use log-uniform — they're positive
    and span orders of magnitude, so uniform would over-weight the high end.
    Offset parameters use uniform — they can be negative or zero.
    """
    bounds = [row[1] for row in cfg.rescale_params.values()]
    types = tuple(
        "log-uni" if "scale" in name else "uniform"
        for name in cfg.rescale_params.keys()
    )
    scaling = ScalingPrior(cfg.hw.dtype, cfg.hw.device)
    return scaling.construct_prior(bounds, types)


def build_forcing_prior(cfg: SimConfig) -> Distribution:
    """
    Construct the forcing-parameter prior from the bounds file's Forcing section (cfg.force_params_dict).

    'freq' uses log-uniform — hair bundle resonances span decades of Hz, and uniform
    over-weights the high end. All other forcing params (amp, phase, offset) use
    uniform — amp bound can include 0 (log-uniform would fail), phase is a bounded
    angle, offset can be negative.
    """
    if not cfg.has_forcing:
        return None                                   # no drive -> no forcing prior (spontaneous model)
    bounds = [row[1] for row in cfg.force_params_dict.values()]
    types = tuple(
        "log-uni" if name == "freq" else "uniform"
        for name in cfg.force_params_dict.keys()
    )
    forcing = ForcingPrior(cfg.hw.dtype, cfg.hw.device)
    return forcing.construct_prior(bounds, types)


# ── a kept training resumed with a setting that differs ──────────────────────────────────────────────
# The setting a front end can change to answer each part of a kept training's identity: the simulation
# set's fields a setting of this call decides, and the fit's settings this call passes. Everything else
# -- the box's fields, which the bounds file decides, and what the kept training alone fixes -- is
# answered by the bounds file or by no setting at all.
_FIT_FIELD = {("simulation", "prior_fingerprint"): "prior", ("simulation", "n_runs"): "num_runs",
              ("simulation", "run_size"): "run_size_cap", ("simulation", "model"): "model",
              ("simulation", "units_sha256"): "units", ("simulation", "device"): "device",
              ("simulation", "dtype"): "device", ("settings", "hidden_features"): "hidden_features",
              ("settings", "num_transforms"): "num_transforms", ("settings", "learning_rate"): "learning_rate",
              ("settings", "stop_after_epochs"): "stop_after_epochs",
              ("settings", "max_num_epochs"): "max_num_epochs", ("settings", "device"): "device",
              ("settings", "dtype"): "device",
              # the kind of observation, a frequency response or not: build_posterior names it so whichever entry the
              # frequency response decides comes first, its two values the modes (the other two modes are told
              # apart by the bounds file, so a difference in "mode" alone is not named by this setting)
              ("simulation", "chi_mode"): "chi_mode"}
_BOX_KEYS = ("param_keys", "nd_lows", "nd_highs", "rescale_lows", "rescale_highs", "log_params")
# The fit's settings no setting of this call changes, in words.
_SETTING_WORDS = {"density_estimator": "the flow's family", "num_bins": "the spline bins",
                  "training_batch_size": "the training batch size", "num_rounds": "the training rounds",
                  "validation_fraction": "the validation fraction", "clip_max_norm": "the gradient clip",
                  "z_score_theta": "the parameters' z-scoring", "z_score_x": "the summaries' z-scoring",
                  "tail_bound": "the spline's tail bound", "hidden_layers_spline_context": "the spline's context layers",
                  "num_blocks": "the blocks per transform", "dropout_probability": "the dropout",
                  "use_batch_norm": "the batch norm", "data_device": "the data's device"}


def _fit_refusal(kept, d) -> Refusal:
    """The refusal of a kept training resumed where its identity differs at ``d`` (a
    ``fit_state.Difference``), naming what differs, both values, and the setting that answers it."""
    field = _FIT_FIELD.get((d.part, d.name))
    if field is None:
        field = "bounds" if d.part == "simulation" and d.name in _BOX_KEYS else "resume_fit"
    if field != "resume_fit":
        words = describe(field)
    elif d.part == "simulation":
        words = f"the simulation set's '{d.name}'"
    elif d.part == "settings":
        words = _SETTING_WORDS.get(d.name, f"the setting '{d.name}'")
    else:
        words = "the number of batches it was trained on"
    return Refusal(f"The kept training {kept.id} cannot be resumed with these settings: {words} was "
                   f"{d.kept!r} when it was kept, and is {d.now!r} now.", field=field)


def _a_number(key: str, value, *, whole: bool):
    """``value`` as it was handed, for the rule of one of a training's settings: a value that rule cannot read as a
    number, a whole one for a count (a text such as "abc"), is refused under the setting's own field, where the
    rule's conversion would stop the stage with a bare error. A blank is left to the rule, which refuses it."""
    if value is None:
        return value
    try:
        int(value) if whole else float(value)
    except (TypeError, ValueError, OverflowError):
        what = describe(key)
        raise Refusal(f"{what[0].upper()}{what[1:]} must be {'a whole number' if whole else 'a number'}; got "
                      f"{value!r}{default_clause(key)}.", field=key) from None
    return value


# ── Step 3: Posterior construction ──────────────────────────────────────────
@public_entry
def build_posterior(
    cfg: SimConfig,
    prior: LoadedPrior,                  # the built/loaded prior wrapper; .prior is the physical inferred prior
    ref: str | None,
    train_new: bool,
    *, name: str = "", note: str = "", fig_sink=None, store=None,
    num_runs: int | None = None, run_size_cap: int | None = None,
    truncation=None,
    observation=None, parent_posterior=None, accept=None,
    hidden_features: int | None = None, num_transforms: int | None = None,
    learning_rate: float | None = None, stop_after_epochs: int | None = None,
    max_num_epochs: int | None = None, checkpoint_every: int | None = None,
    resume: str = "auto", new_run: bool = False,
    fisher_m: int | None = None, fisher_dz: float | None = None,
    fisher_points: int | None = None,
    save_fit: bool | None = None, resume_fit: str | None = None, if_name_taken: str = "refuse",
) -> LoadedPosterior:
    """
    Load an existing posterior artifact through the store, or train a new one via NPE in latent
    space -- writing it to the store at completion, the moment it is read back. Either way the
    return is a LoadedPosterior whose ``.posterior`` (a TransformedPosterior) is what every
    downstream stage samples/log_probs in physical-parameter coordinates.

    :param name / note: the artifact's name ("" = unnamed) and note. Every training run is WRITTEN at
                     completion -- the Save button is a rename -- so a multi-day run can no longer be
                     lost to a forgotten click, and every posterior has an id its children can name.
    :param fig_sink: Optional (title, fig) -> None display callback for the training-loss curve
                     (a GUI embeds it). Every front end passes one; a stage given None closes what it
                     draws, after the artifact's writer has saved the PNG.
    :param store: the ArtifactStore the simulation cache and the region-fingerprint lookup read/write
                     under; None = the process default.
    :param num_runs: Training BATCHES to simulate; None (the default) = config.TRAINING_NUM_RUNS;
                     every caller passes it as an argument (the GUI, `python -m core train/smoke`).
    :param run_size_cap: CEILING on simulations per batch, 0 = follow the hardware default; None =
                     config.TRAINING_RUN_SIZE.
    :param truncation: a ``SBI.truncate.TruncationRegion`` to restrict the PRIOR to (TSNPE round 2+).
                     None = ordinary amortized NPE. The resulting artifact is marked NON-AMORTIZED in
                     its manifest and the load path refuses it for general inference.
    :param observation / parent_posterior: for a TSNPE round, the LoadedObservation the region was
                     drawn around (its ``.digest`` is what the artifact records as what it is valid
                     near) and the LoadedPosterior it was drawn from; recorded as parents. The
                     acceptances the parent was loaded under (``parent_posterior.accepted``) are
                     recorded in ``training.accepted``, which is empty without a parent.
    :param accept: LOAD path only. An ``artifacts.Accept``; a NON-AMORTIZED artifact is refused unless
                     ``accept.truncated`` (the Training step passes it), and the flag is recorded.
    :param hidden_features: flow width per transform; None = config.NSF_HIDDEN_FEATURES.
    :param num_transforms: flow depth; None = config.NSF_NUM_TRANSFORMS.
    :param learning_rate: Adam LR; None = config.TRAINING_LEARNING_RATE.
    :param stop_after_epochs: early-stopping patience; None = config.TRAINING_STOP_AFTER_EPOCHS.
    :param max_num_epochs: the epoch ceiling handed to sbi, which trains at most N+1 epochs; None =
                     config.TRAINING_MAX_NUM_EPOCHS.
    :param checkpoint_every: training batches between checkpoint writes, 0 = checkpointing OFF (no
                     simulation cache is read or written); None = config.TRAINING_CHECKPOINT_EVERY.
                     NOT part of the simulation identity -- the checkpoint header stores no cadence
                     either, so changing it never re-keys a cache.
    :param resume: "auto" (resume this run's own cache when it holds batches), "require" (refuse if
                     there is none) or "never" (refuse if there is one). Recorded as an OUTCOME in
                     the manifest (``training.resumed_from_batch``), not as a setting.
    :param new_run: consent. Silences the near-miss refusal below and NOTHING else -- it never
                     forces a fresh start over a resumable cache of this run's own.
    :param fisher_m: ensemble per latent perturbation for the rotation; None =
                     config.REPARAM_FISHER_M.
    :param fisher_dz: latent central-difference step; None = config.REPARAM_FISHER_DZ.
    :param fisher_points: operating points the Fisher is averaged over; None =
                     config.REPARAM_FISHER_POINTS. n_points=1 is GT-only, which re-correlates
                     off-GT -- averaging is what makes ONE linear rotation valid prior-wide.
                     ⚠ A RESUMED run reuses the checkpoint's stored V and ignores all three
                     : V is not reproducible across processes, so a fresh one would
                     put the reused rows in a different coordinate than their stored targets.
                     ⚠ So does a TRUNCATED run (``truncation=``): it reuses the region's V and never
                     runs the Fisher at all -- the box is measured in the parent's basis and is
                     meaningless in any other (the region-carries-its-basis rule).
                     Either way, and on an unrotated run, the manifest records all three as None:
                     they are written only when the Fisher ran in this process. The rotation's
                     EIGENVALUES travel with V instead -- the cache header's on a resume, the parent
                     posterior's on a truncated round -- and are recorded whenever they are known.
    :param save_fit: whether the fit is saved at the end of every pass, so that a training stopped
                     partway is kept and can be resumed (``core.SBI.fit_state``). None = saved whenever
                     its rows are in a kept simulation set (checkpointing on); True refuses when
                     checkpointing is off, since a kept training is resumed on its kept rows; False saves
                     nothing. The run says once, before the fit, when its training is not saved.
    :param resume_fit: the id of a kept training to resume instead of starting a new fit
                     (``core.SBI.fit_state.kept_fits`` lists them). The kept training's own record gives
                     every setting not given here -- the budget, the flow, the patience, the ceiling, the
                     cadence, the posterior's name and note -- and a setting given that differs from it
                     is refused, naming it, as is anything the training was kept with that has changed
                     since (the rows, the code, the constants, the libraries). These checks run before
                     anything is read; once the rows are read back, the split, the network and its
                     standardisers are checked against the kept ones, and a kept training that fails
                     them is marked as one that cannot be resumed. None = a new training.
    :param if_name_taken: "refuse" (the default) or "unnamed": what the posterior's write at the end
                     does with a name another posterior took while this one trained (the entry found it
                     free): refused, as the entry refuses one -- the finished training is then kept, to
                     be resumed under another name -- or dropped, the posterior saved without a name,
                     under its id, with a warning that says so. The window asks for "unnamed"; the
                     command line never does.
    :return: a LoadedPosterior; ``.posterior`` is the TransformedPosterior every downstream stage samples.

    ⚠ THESE FOUR ARE WHAT A COMPLETE TRAINING CHECKPOINT (THE SIMULATION CACHE) IS FOR. Its own
    docstring says a finished checkpoint "is a cache of the whole simulation run, so you can retrain
    the flow at a different capacity/learning rate without re-simulating" -- and until 2026-08-27
    there was no way to do that without editing config.py. Re-trying capacity costs ~46 h against
    ~57 h for a full run.
    ⚠ And note the 2026-08-25 characterisation ruled out more capacity on the BROKEN conditioning
    (a clean loss plateau well before the best epoch); that verdict is worth re-testing on the
    repaired conditioning, not inherited.

    ⚠ WHY THESE ARE PARAMETERS AND NOT "JUST SET THE CONFIG CONSTANT". This module does
    `from .config import TRAINING_NUM_RUNS, TRAINING_RUN_SIZE`, which SNAPSHOTS both at import -- so a
    caller writing `config.TRAINING_NUM_RUNS = 2000` is a silent no-op and the run uses 5000 anyway,
    with nothing to say otherwise. (`python -m core train` and `smoke` pass them as arguments, which
    is why the tool rebinds no module global; a GUI mutating one per run would leak across runs.)
    Passing them keeps every front end byte-identical and makes the override explicit and testable.

    ⚠ AND THEY ARE NOT INTERCHANGEABLE BUDGET KNOBS. Each batch shares ONE Sobol (t_scale_k, T_k)
    pair, overridden for every row in it -- so `num_runs` is the (t_scale, T) DIVERSITY count and the
    run size is rows per operating point. 5000x2048 and 10000x1024 have equal totals and different
    statistics (calibration has the same property). Batch WIDTH is also nearly free in SIMULATION
    wall-clock -- the solver is kernel-launch-bound; measured 7.37 s at 2048 against 7.74 s at 1024 --
    so narrowing it does not speed the simulation up: it trades training rows for peak VRAM about 1:1,
    and the one stage it shortens is the flow's fit, whose time grows with the rows.
    """
    store = resolve_store(store)
    # A posterior is trained from its prior and loaded beside it: a call that hands none is refused first, before
    # the kept training's record or anything else is read.
    require_given("prior", prior)
    # A RESUMED TRAINING RUNS ON ITS OWN RECORD. Read first, because the record gives the name, the note
    # and every setting not given here; a setting given is kept as given, and compared with the
    # record's below, before anything is read.
    kept = None
    if resume_fit is not None:
        kept = fit_state.kept_fit(store, resume_fit)
        if not train_new:
            raise Refusal("A kept training is resumed by a training call; this call loads a posterior.",
                          field="resume_fit")
        if save_fit is False:
            raise Refusal("A resumed training is saved as it goes; saving cannot be switched off for it.",
                          field="resume_fit")
        if kept.region is not None and truncation is None:
            # A narrowing round's rows were drawn in its region, which only the round hands on: as a plain
            # training it would be refused only once its identity was compared, its whole region in the sentence.
            raise Refusal(f"The kept training {kept.id} is a narrowing round's, and resumes only as a narrowing "
                          f"round, in the region it was trained in.", field="resume_fit")
        name = name or kept.posterior_name
        note = note or kept.note
        _own = kept.config
        num_runs = _own.get("num_runs") if num_runs is None else num_runs
        run_size_cap = _own.get("run_size_cap") if run_size_cap is None else run_size_cap
        hidden_features = _own.get("hidden_features") if hidden_features is None else hidden_features
        num_transforms = _own.get("num_transforms") if num_transforms is None else num_transforms
        learning_rate = _own.get("learning_rate") if learning_rate is None else learning_rate
        stop_after_epochs = _own.get("stop_after_epochs") if stop_after_epochs is None else stop_after_epochs
        max_num_epochs = _own.get("max_num_epochs") if max_num_epochs is None else max_num_epochs
        checkpoint_every = _own.get("checkpoint_every") if checkpoint_every is None else checkpoint_every
    # Before anything is spent, on BOTH branches. A LOAD with a name is not a thing the GUI does, but
    # the check is cheap and uniform, and a load that would end in a refused rename is worth refusing
    # up front too. Days of training, in the training branch's case.
    store.assert_name_free("posterior", name)
    check_if_name_taken(if_name_taken)
    from .artifacts import Accept
    from .artifacts.manifest import (conditioning_block, config_from_cfg, region_to_json, tensor_digest,
                                     tensor_to_json)
    accept = accept or Accept()
    # The observation now carries its own digest: a separately-supplied one is no longer taken as a
    # parameter, it is read straight off the LoadedObservation a narrowed posterior records as the one
    # it is valid near.
    x_obs_digest = observation.digest if observation is not None else None
    _t0 = time.time()
    _spread = None
    inferred, force_prior = prior.prior, prior.force_prior
    # Tier 1: announce the DERIVED force scale before the first simulation, for the
    # same reason the chi banner exists -- a training distribution that changed silently is what cost
    # the 2026-08-19 run. Reports rather than refuses: whether ~1e4 pN is reasonable is a judgement
    # about the preparation, not something a threshold in this file should decide.
    if derived.uses_derived_f_scale(cfg.rescale_idx):
        try:
            _s = inferred.sample((4096,)).to("cpu")
            log.info(derived.describe_derived_f_scale(
                _s[:, :len(cfg.params_dict)], _s[:, len(cfg.params_dict):],
                cfg.rescale_idx, cfg.nd_idx, cfg.k_b_cell,
                chi_f0=cfg.chi_f0 if cfg.chi_mode else None))
        except Exception as _e:                  # noqa: BLE001 -- a banner must never stop a run
            log.warning(f"[tier1] could not describe the derived f_scale: {_e}")

    # EVERY KNOB IS RESOLVED HERE (None -> the config constant) and refused here, before the Fisher and
    # every simulation: sbi only objects to a bad flow knob after the whole budget is spent, a zero
    # patience or learning rate does not object at all -- it writes an untrained posterior -- and
    # decorrelate's `m or REPARAM_FISHER_M` turned a Fisher 0 into the default without a word. The
    # manifest records these same resolved names.
    # Refused only on a call that TRAINS: the branch below
    # loads exactly when `not train_new and ref is not None`, decided from the arguments alone, and a
    # load reads none of the budget, cadence, flow or Fisher knobs. The old Posterior tab sent its boxes
    # on a load too, and refusing a load over a box the load never reads is the defect the flow knobs'
    # exemption fixed first; the budget and the cadence now follow it. The resume POLICY is checked on
    # both branches.
    trains = train_new or ref is None
    # Each knob reaches its rule as it was handed, and the rule converts it: an int() before the rule cut a
    # count of 10000.5 to 10000 unseen, and stopped on a text that is no number with a bare error. A load
    # converts none of them, since it reads none.
    # The budget, resolved before anything reads it: both are part of the checkpoint identity below.
    n_runs = TRAINING_NUM_RUNS if num_runs is None else num_runs
    size_cap = TRAINING_RUN_SIZE if run_size_cap is None else run_size_cap
    # The cadence, resolved beside them for the same reason: everything that decides WHETHER a
    # simulation cache is touched has to be settled before the identity is built.
    ck_every = TRAINING_CHECKPOINT_EVERY if checkpoint_every is None else checkpoint_every
    max_ep = TRAINING_MAX_NUM_EPOCHS if max_num_epochs is None else max_num_epochs
    hf = NSF_HIDDEN_FEATURES if hidden_features is None else hidden_features
    nt = NSF_NUM_TRANSFORMS if num_transforms is None else num_transforms
    lr = TRAINING_LEARNING_RATE if learning_rate is None else learning_rate
    patience = TRAINING_STOP_AFTER_EPOCHS if stop_after_epochs is None else stop_after_epochs
    # The rotation's three, resolved HERE and passed down resolved; the record below names them only
    # when the Fisher actually ran with them.
    fm = REPARAM_FISHER_M if fisher_m is None else fisher_m
    fdz = REPARAM_FISHER_DZ if fisher_dz is None else fisher_dz
    fp = REPARAM_FISHER_POINTS if fisher_points is None else fisher_points
    if trains:
        n_runs = require_at_least("num_runs", _a_number("num_runs", n_runs, whole=True), 1)
        # 0 = follow the hardware batch, and 0 = checkpointing off
        size_cap = require_at_least("run_size_cap", _a_number("run_size_cap", size_cap, whole=True), 0)
        ck_every = require_at_least("checkpoint_every", _a_number("checkpoint_every", ck_every, whole=True), 0)
        hf = require_at_least("hidden_features", _a_number("hidden_features", hf, whole=True), 1)
        nt = require_at_least("num_transforms", _a_number("num_transforms", nt, whole=True), 1)
        lr = require_positive("learning_rate", _a_number("learning_rate", lr, whole=False))
        patience = require_at_least("stop_after_epochs", _a_number("stop_after_epochs", patience, whole=True), 1)
        max_ep = require_at_least("max_num_epochs", _a_number("max_num_epochs", max_ep, whole=True), 1)
        fm = require_at_least("fisher_m", _a_number("fisher_m", fm, whole=True), 1)
        fdz = require_positive("fisher_dz", _a_number("fisher_dz", fdz, whole=False))
        fp = require_at_least("fisher_points", _a_number("fisher_points", fp, whole=True), 1)
        if save_fit and not ck_every:
            # A kept training is resumed on its kept rows; with checkpointing off there are none.
            raise Refusal("Saving the training as it goes needs its rows in a kept simulation set, and "
                          "checkpointing is off (checkpoint_every=0).", field="checkpoint_every")
    resume = require_choice("resume", resume, ("auto", "require", "never"))
    if kept is not None:
        # A kept training is resumed on the simulation set it was trained on, which is read back first.
        if resume == "never":
            raise Refusal("A kept training is resumed on its kept simulation set, which resume='never' "
                          "refuses to read.", field="resume")
        if not ck_every:
            raise Refusal("A kept training is resumed on its kept simulation set, and checkpointing is off "
                          "(checkpoint_every=0).", field="checkpoint_every")
    if resume != "auto" and not ck_every and train_new:
        # Without this, a `resume='require'` drill with checkpointing off exits 0 having tested
        # nothing: there is no cache for the policy to act on, so the policy is silently ignored.
        # Two settings could answer it, the cadence and the policy. The policy is the one moved off its
        # default, so it is the field named; the sentence names the cadence.
        raise Refusal(
            f"resume={resume!r} needs checkpointing on: with checkpoint_every=0 no simulation cache "
            f"is read or written, so the policy has nothing to act on. Pass checkpoint_every=N, or "
            f"leave resume at 'auto'.", field="resume")
    # Above BOTH branches, and the load branch is the subtle half. store.load_posterior compares the
    # posterior against cfg -- so a STALE cfg loading the posterior trained under that same stale cfg
    # agrees with itself and says nothing, while every inference it serves is at a retired band. This
    # check is against config.py, which is the only party to the comparison that cannot go stale.
    _assert_chi_config_is_deliberate(cfg)

    # The TRAINING bijection. Its log box must be the one gen_prior fitted the latent GMM in, hence
    # the same resolver the guard below and the manifest use (_log_params_for).
    T = build_inferred_bijection(cfg, log_params=_log_params_for(cfg))

    if not train_new and ref is not None:
        if truncation is not None:
            raise Refusal(
                "build_posterior(truncation=...) restricts the prior for a NEW training run; a loaded "
                "posterior already carries whatever region it was trained under. Load it without a "
                "region, or train a new round from it.")
        loaded = store.load_posterior(cfg, ref, accept=accept)
        region = loaded.posterior.truncation
        if region is not None:
            # The region names the base prior its parent restricted; the prior loaded beside this
            # artifact must be that one (silent when either side is unverifiable, as in training).
            _assert_prior_matches_region(region, inferred, f"Posterior '{loaded.name or loaded.id}'")
            log.warning(f"[tsnpe] loaded a NON-AMORTIZED posterior: valid only near the observation with "
                        f"digest {loaded.posterior.x_obs_digest or '(not recorded)'} ({region!r}). "
                        f"Calibration restricts its prior to that region; inference on any other "
                        f"observation refuses unless told to accept it.")
        return loaded

    # --- Build a LATENT product prior for SBI to train on ---
    # Physical prior layout: ProductPrior([nd_prior_physical, rescale_prior_physical]).
    # Extract latent ND (the MixtureSameFamily inside the TransformedDistribution):
    nd_prior_physical      = inferred.distributions[0]   # TransformedDistribution(latent_gmm, T_nd)
    if not isinstance(nd_prior_physical, torch.distributions.TransformedDistribution):
        raise Refusal(
            "Loaded ND prior is not a TransformedDistribution — it was saved with the pre-reparameterization "
            "pipeline. Regenerate the prior with the current `gen_prior` before training a new posterior.",
            field="prior")
    rescale_prior_physical = inferred.distributions[1]   # MultipleIndependent
    latent_nd = nd_prior_physical.base_dist              # the raw latent MixtureSameFamily

    # The latent ND GMM was fit in its box's coordinate. If we now train with a different ND log
    # box (REPARAM_LOG_PARAMS changed since this prior was built), physical training samples would
    # be drawn from the wrong prior. Require the loaded prior's box mask to match the config mask.
    from torch.distributions.transforms import ComposeTransform as _Compose
    _nd_box = next((inner for tr in nd_prior_physical.transforms
                    for inner in (tr.parts if isinstance(tr, _Compose) else [tr])
                    if isinstance(inner, UnitToBoxTransform)), None)
    if _nd_box is not None:
        _want = nd_log_mask(cfg, log_params=_log_params_for(cfg)).to(_nd_box.log_mask.device)
        if not torch.equal(_nd_box.log_mask, _want):
            _src = ("this user model's per-parameter box settings"
                    if _log_params_for(cfg) is not None else "config.REPARAM_LOG_PARAMS")
            raise Refusal(
                f"Loaded ND prior's log-box mask does not match {_src} "
                f"(prior log dims={_nd_box.log_mask.tolist()}, config wants={_want.tolist()}). "
                "The latent GMM was fit in a different coordinate — REBUILD the ND prior "
                "(construct a new prior) before training a new posterior.",
                field="prior"
            )

    # Pushforward the physical rescale prior through T_rescale's inverse. The inverse is kept_inverse's,
    # not torch's own: this prior is pickled inside the posterior, and torch's inverse loses the
    # transform it inverts when pickled, so the loaded posterior's prior could not draw a point.
    T_rescale = build_rescale_bijection(cfg)
    latent_rescale = torch.distributions.TransformedDistribution(rescale_prior_physical, kept_inverse(T_rescale))

    latent_inferred_prior = ProductPrior(
        distributions=[latent_nd, latent_rescale],
        dims=[len(cfg.params_dict), len(cfg.rescale_params)],
    )

    # Optional decorrelating reparameterization: rotate the flow's latent coordinate
    # into the simulation-based Fisher eigenbasis so the well-identified-but-correlated posterior
    # is axis-aligned and the flow can calibrate it. REPARAM_ROTATE=False => V=None => plain.
    # The Fisher rotation probes a representative drive (decorrelate reads forcing_idx["amp"/…]); a
    # no-forcing model has no such params, so rotation is disabled for it. V=None is the plain pipeline.
    # Read the flag off the CONFIG, not the module: `from .config import REPARAM_ROTATE` snapshots at
    # import, so a GUI toggle could never have taken effect. Works in ALL THREE observation modes --
    # decorrelate.feats builds its Jacobian over whichever feature set the mode conditions on.
    #
    # chi mode used to be excluded here, because "chi(omega) already attacks the degeneracy the
    # rotation targets". That was never measured, and it is false: on the master cell k~x_scale is
    # 0.98 forced vs 0.95 chi (`python -m core identifiability jacobian`, 2026-08-05), i.e. chi leaves the dominant
    # alias essentially intact while improving nearly everything else. The rotation exists for that
    # alias, so chi gets one too. Cost note: the Fisher pays (1 + K) simulations per evaluation in chi
    # mode instead of 2, so a rotation costs ~(K+1)/2 x what it does in forced mode -- REPARAM_FISHER_M
    # and REPARAM_FISHER_POINTS are the knobs if that is too slow.
    # The training batch's OWN ceiling -- not hw.batch_size, and deliberately not PRIOR_SWEEP_BATCH's
    # twin. A CEILING rather than a replacement, because three pipeline tests shrink runs by writing
    # cfg.hw.batch_size directly and a replacing knob would silently override them.
    # Announced when it binds: a cap that changes the shape of a multi-day run is not allowed to be
    # silent, and the printed row count is also the check that TRAINING_NUM_RUNS was moved to match.
    # Resolved HERE, above the rotation, because the checkpoint's identity includes it.
    run_size = _training_run_size(cfg, size_cap)
    if size_cap and size_cap < cfg.hw.batch_size:
        log.info(f"Training batch capped at {size_cap} (hardware default {cfg.hw.batch_size}) — "
                 f"{n_runs} batches x {size_cap} = {n_runs * size_cap:,} training rows.")
    if n_runs != TRAINING_NUM_RUNS:
        # Announced for the same reason the cap is: a batch count that changes the shape (and the
        # (t_scale, T) diversity) of a multi-day run is not allowed to be silent.
        log.info(f"Training batch COUNT overridden: {n_runs} batches (config default "
                 f"{TRAINING_NUM_RUNS}) — {n_runs * run_size:,} training rows.")

    # UNCONDITIONAL, unlike the two announcements above, which fire only when a knob was overridden.
    # This is the cost-on-screen rule on the command line: the GUI has a budget group, and the tool
    # has this line. It is the one place a run states what it is about to simulate. An info record:
    # the tool's stdout handler prints it with exactly this text.
    log.info(f"[budget] {n_runs:,} batches x {run_size:,} rows = {n_runs * run_size:,} training rows")

    # --- the training checkpoint: resolved BEFORE the rotation, because a resume REUSES V ---
    # This ordering is the whole reason the resume works with rotation ON, which is how the retrain
    # runs. `build_latent_fisher_rotation` seeds its noise under fork_rng but draws its
    # OPERATING POINTS from the caller's global RNG (decorrelate's z_med/z_samp), which nothing seeds
    # -- so a restarted process computes a DIFFERENT V, hence a different T_train, hence different
    # LATENT targets for every batch after the seam, silently mixed with the pre-crash rows. The
    # rotation is not reproducible across processes, so a resume reuses the stored one.
    # Reusing the stored V also skips the Fisher entirely on a resume, which is the single largest
    # pre-training cost.
    ckpt_dir = ckpt_resumed = None
    if ck_every and train_new:
        # The region is part of the identity (the key is always present, None for an amortized run),
        # so a TSNPE round has its OWN directory and can never resume the amortized run's rows, nor
        # the other way round.
        from .artifacts.identity import SimulationIdentity
        ident = SimulationIdentity.from_cfg(cfg, prior, run_size, n_runs, truncation=truncation).to_dict()
        ckpt_dir = training_checkpoint.resolve_dir(ident, store.kind_dir("simulation"))
        _st = training_checkpoint.peek(ckpt_dir)
        if kept is not None:
            # THE CHECKS AT THE CLICK, before the near-miss refusal (a resume on other rows must name what
            # differs from the kept training, not offer a new simulation set) and before anything is
            # read: whether it can be resumed now (its code, constants and libraries, its simulation set,
            # a running process), then its rows, its batches and its settings as this call has them, the
            # simulation set they name and the cadence. The summaries' z-scoring follows the network the
            # mode builds, which does not exist yet: the kept one stands in here, and the restore compares
            # it once the network is built.
            if not kept.can_resume:
                raise Refusal(f"The kept training {kept.id} cannot be resumed: {kept.why_not}.",
                              field="resume_fit")
            _now = {"simulation": ident, "batches": n_runs, "settings": pipeline.fit_settings(
                model=DENSITY_ESTIMATOR, hidden_features=hf, num_transforms=nt, num_bins=NSF_NUM_BINS,
                learning_rate=lr, stop_after_epochs=patience, max_num_epochs=max_ep,
                batch_size=TRAINING_BATCH_SIZE,
                z_score_x=(kept.identity.get("settings") or {}).get("z_score_x"),
                device=cfg.hw.device, dtype=cfg.hw.dtype, num_rounds=TRAINING_NUM_ROUNDS)}
            _d = fit_state.first_difference(kept.identity, fit_state._plain(_now),
                                            parts=("simulation", "batches", "settings"))
            _kept_set_identity = kept.identity.get("simulation") or {}
            if _d is not None and _kept_set_identity.get("chi_mode") != ident.get("chi_mode"):
                # Kept in another kind of observation, a frequency response against a recording's own: every entry
                # the frequency response decides differs, and the first of them is said as the kind itself.
                _d = fit_state.Difference("simulation", "chi_mode", _kept_set_identity.get("mode"), ident.get("mode"))
            if _d is not None:
                raise _fit_refusal(kept, _d)
            # The simulation set these settings name must be the kept training's own, and whole. The digest
            # that names a set's folder reads the identity more finely than the comparison above does (a
            # numpy float and a float of the same value name two folders), and the naming may change with
            # the code. Should the two part, a resume that went on would compute a new rotation and simulate
            # a whole new set, and the read-back would then mark the kept training as one that cannot be
            # resumed.
            _kept_set = kept.parents.get("simulation")
            if ckpt_dir.name != _kept_set:
                raise Refusal(f"The kept training {kept.id} cannot be resumed with these settings: they name the "
                              f"simulation set {ckpt_dir.name}, and it was trained on {_kept_set}.",
                              field="resume_fit")
            if not (_st and _st.get("complete") and _st.get("batches_done") == n_runs):
                _why = (f"its simulation set {_kept_set} is not in the store any more" if not _st else
                        f"its simulation set {_kept_set} holds {_st.get('batches_done')} committed batches, "
                        f"not the {n_runs} it was trained on")
                raise Refusal(f"The kept training {kept.id} cannot be resumed: {_why}.", field="resume_fit")
            # The cadence is not part of the identity: the kept set is whole, so a resume commits no batch at
            # any cadence. One given that differs is refused all the same, so that the posterior records the
            # cadence its rows were committed at.
            _kept_every = kept.config.get("checkpoint_every")
            if _kept_every is not None and ck_every != _kept_every:
                raise Refusal(f"The kept training {kept.id} cannot be resumed with these settings: "
                              f"{describe('checkpoint_every')} was {_kept_every!r} when it was kept, and is "
                              f"{ck_every!r} now.", field="checkpoint_every")
            # A narrowing round's kept training resumes around the observation and from the parent it
            # was drawn with; an amortized one names neither.
            _obs_id = observation.id if observation is not None else None
            if _obs_id != kept.parents.get("observation"):
                raise Refusal(f"The kept training {kept.id} was trained around the observation "
                              f"{kept.parents.get('observation')}, and this round names {_obs_id}.",
                              field="observation")
            _parent_id = parent_posterior.id if parent_posterior is not None else None
            if _parent_id != kept.parents.get("parent_posterior"):
                raise Refusal(f"The kept training {kept.id} was drawn from the posterior "
                              f"{kept.parents.get('parent_posterior')}, and this round names {_parent_id}.",
                              field="posterior")
        # A COMPLETE checkpoint counts too, and deliberately so. Its rows are already expressed in the
        # V they were generated under, so recomputing V here would make gen_training_data's probe
        # check refuse the very rows it is about to reuse -- turning the "died during NN training,
        # don't re-simulate for days" path into a hard failure. Any committed batch pins V.
        if _st and _st.get("batches_done"):
            ckpt_resumed = training_checkpoint.read_header(ckpt_dir)
        else:
            # The near-miss cache refusal, plus the hoisted resume='require'. HERE: after the
            # taken-name refusal (``store.assert_name_free``, at the top of this function) and before
            # the truncation branch's refusals and the Fisher rotation below -- before any
            # simulation, and before the cache's own create() (``pipeline.gen_training_data``), so
            # every refusal still lands before any spend. One consequence of the order: a caller who
            # consents with new_run=True can still be refused moments later by an unrelated truncation
            # check (a region with no observation digest, a rotation mismatch) -- harmless, since
            # nothing has been simulated yet. That refusal's own pin
            # (test_a_round_whose_region_names_no_observation_is_refused_before_the_spend) runs with
            # checkpointing off, so it never reaches this block. The pipeline's copy
            # of the require refusal fires only after a freshly computed rotation, which is the most
            # expensive thing this run does before it simulates; it stays there as a second line.
            near = training_checkpoint.near_miss_siblings(ident, store.kind_dir("simulation"))
            if resume == "require":
                raise Refusal(_no_cache_message(ckpt_dir, near), field="resume")
            if near and not new_run:
                raise Refusal(_near_miss_message(ckpt_dir, near), field="new_run")

    # Without kept rows a training is not saved as it goes; the run says so among its opening lines,
    # before the rotation and the simulation, which can take long.
    if kept is None and (save_fit is False or ckpt_dir is None):
        log.info("[fit] saving is switched off: this training is not saved as it goes and cannot be resumed."
                 if save_fit is False else
                 "[fit] the simulation set is not kept (checkpointing off), so this training is not saved as "
                 "it goes and cannot be resumed.")

    rotate = cfg.reparam_rotate
    # Two locals, kept apart on purpose. fisher_evals is set only by the freshly computed branch below,
    # so it stays the one witness that the Fisher RAN in this process, and the record's three Fisher
    # settings hang on it alone. evals_rec is what the record and the cache header carry: the same
    # values on a fresh run, the cache header's on a resume (which reuses the stored V), the parent
    # posterior's on a narrowing round (which reuses the parent's V), and None when the run is
    # unrotated or the values are unknown.
    fisher_evals = None
    evals_rec = None
    if truncation is not None:
        # ── TSNPE: THE BASIS COMES WITH THE REGION, AND THE FISHER IS NEVER RUN ─────────────────────
        # The region's dims are columns of the PARENT posterior's V, and V is not reproducible across
        # processes (the operating points come from the unseeded global RNG). The 2026-09-02 round
        # computed a fresh V' here and enforced the parent's box in it: 0.01% of the parent posterior
        # survived, and the ground truth did not.
        # So a truncated round trains in the region's own V, refuses a checkpoint stored under any
        # other, and refuses a config whose rotation flag disagrees with the region -- a rotated
        # box has no meaning in an unrotated latent and vice versa.
        if bool(rotate) != (truncation.V is not None):
            raise Refusal(
                f"cfg.reparam_rotate is {bool(rotate)} but the truncation region was measured "
                f"{'WITH' if truncation.V is not None else 'WITHOUT'} a Fisher rotation. A truncated "
                f"round trains in the parent posterior's basis: load the config the parent was trained "
                f"with, or rebuild the region from a posterior trained under this one.")
        # What binds a narrowed posterior to its one observation: the region already knows which
        # observation it was drawn around (build_truncation_region records it from the same observation
        # artifact it checked the digest of), so the artifact's digest is that one -- a separately
        # supplied one must agree, and None is filled in rather than recorded as "valid near
        # observation None".
        if truncation.x_obs_digest is not None:
            if x_obs_digest is not None and x_obs_digest != truncation.x_obs_digest:
                raise Refusal(
                    f"x_obs_digest={x_obs_digest!r} does not match the observation the truncation "
                    f"region was drawn around ({truncation.x_obs_digest}); a non-amortized artifact "
                    f"must name the observation its region came from.")
            x_obs_digest = truncation.x_obs_digest
        # x_obs_digest is now final. Refuse HERE, before any simulation or training: a region built by
        # hand (build_truncation_region always sets the digest) that names no observation would
        # otherwise train and simulate the whole round only to have store.load_posterior refuse the
        # finished artifact at read-back, because a narrowed posterior that names no observation can
        # never be checked against one.
        if x_obs_digest is None:
            raise Refusal(
                "A non-amortized round's region must name the observation it was drawn around "
                "(x_obs_digest is None): the posterior it would produce could never be checked against "
                "its own observation, and the store would refuse to load it after the whole spend. "
                "Build the region through build_truncation_region, or pass the observation.")
        # The box restricts the PARENT's training prior, and check_basis sees V and the box but not
        # the GMM: supplied another prior, the round would train that prior restricted to a box
        # nobody measured on it, with every basis check green. The region carries the parent's GMM
        # fingerprint; silence only when one side is unverifiable (a pre-2026-09-10 region, a
        # stand-in prior), the same policy as validate_calibration's prior check.
        _want = getattr(truncation, "prior_fingerprint", None)
        try:
            _assert_prior_matches_region(truncation, inferred, "A truncated round")
        except ValueError as _e:
            _hit = store.find_prior_by_fingerprint(_want)
            raise Refusal(f"{_e} The region's fingerprint is that of prior '{_hit.label}' [{_hit.id}]."
                          if _hit else str(_e), field="prior") from None
        if _want is not None and _gmm_fingerprint(inferred) is not None:
            log.info(f"[tsnpe] prior: the parent's training prior ({_want}), "
                     f"verified against the loaded one.")
        else:
            log.warning("[tsnpe] prior: NOT verifiable against the parent's (the region carries no prior "
                        "fingerprint, or the loaded prior has no GMM) -- make sure the loaded prior is the "
                        "one the parent posterior was trained with.")
        V = None if truncation.V is None else truncation.V.to(device=cfg.hw.device, dtype=cfg.hw.dtype)
        # The rotation is the parent's, so its eigenvalues are too; an unrotated region has none.
        evals_rec = _parent_fisher_eigenvalues(parent_posterior) if truncation.V is not None else None
        if ckpt_resumed is not None:
            # Rows may be resumed only if they were DRAWN UNDER THIS REGION: the stored identity must
            # record it (the amortized parent's never does -- its rows are the full prior's, and
            # resuming them is a silent no-op of the whole round), and the stored V must
            # be the region's. Both checks; the identity is what keeps the parent's own V from
            # passing the second one.
            _where = f"The training checkpoint at {ckpt_dir} ({_st['batches_done']} batches)"
            _stored_region = (ckpt_resumed.get("identity") or {}).get("truncation")
            if _stored_region != truncation.identity_fields():
                raise Refusal(
                    f"{_where} was not generated under this truncation region -- its identity records "
                    f"{'no region at all (an amortized run)' if _stored_region is None else 'a different region'}"
                    f". Resuming would train a 'truncated' round on rows drawn from another proposal "
                    f"while printing that it is restricted. A truncated round resumes only its own "
                    f"checkpoint; rename that directory or change the budget so this round starts one.")
            truncation.check_checkpoint_V(ckpt_resumed.get("V"), where=_where)
        log.info(f"[tsnpe] basis: reusing the PARENT posterior's rotation carried with the region "
                 f"({'V ' + truncate.rotation_digest(truncation.V) if V is not None else 'unrotated'}); "
                 f"the Fisher is NOT recomputed for a truncated round -- a fresh V would put the box on "
                 f"axes it was never measured on.")
        T_train = build_rotated_bijection(T, V) if V is not None else T
        train_prior = RotatedLatentPrior(latent_inferred_prior, V) if V is not None else latent_inferred_prior
    elif ckpt_resumed is not None and rotate:
        # Rehomed onto this run's device/dtype. The checkpoint stores V on the CPU so it is portable,
        # but build_latent_fisher_rotation returns it on cfg.hw.device -- and OrthogonalTransform does
        # `x @ M`, which is a hard device error, not a silent promotion. Without this the FIRST GPU
        # resume with rotation ON would crash, i.e. exactly the run this feature exists to rescue.
        # Same defect the bijection probe had; found by looking for its siblings after the smoke train
        # surfaced the first one.
        V = ckpt_resumed.get("V")
        if V is not None:
            V = V.to(device=cfg.hw.device, dtype=cfg.hw.dtype)
        _done = _st["batches_done"]
        log.info(f"Reusing the Fisher rotation stored with the training checkpoint "
                 f"({_done}/{n_runs} batches"
                 f"{' — COMPLETE, so generation will be skipped' if _st.get('complete') else ''}) — NOT "
                 f"recomputing it: the rotation's operating points are not reproducible across "
                 f"processes, so a fresh V would put the reused rows in a different coordinate than the "
                 f"targets stored beside them.")
        # The eigenvalues come from the header beside V. A header written before they were kept there
        # has no such key: the run still resumes, and the record says they are unknown. The prefix is
        # the checkpoint's, because no Fisher ran in this process. Their spread is recorded by the rule
        # the branch that computes the rotation uses, below: the first over the last when the last is
        # above zero, and nothing in the record unless that is finite. The stored values are the float64
        # eigenvalues that branch divides, so the spread is the very number it records.
        _stored = ckpt_resumed.get("fisher_eigenvalues")
        evals_rec = [float(v) for v in _stored] if _stored is not None and len(_stored) else None
        if evals_rec is not None:
            _spread = evals_rec[0] / evals_rec[-1] if evals_rec[-1] > 0 else float("inf")
            log.info(f"[checkpoint] the stored rotation's eigenvalues come with it (spread best/worst "
                     f"{_spread:.3g}); the Fisher settings stay unrecorded, since the Fisher did not "
                     f"run in this process.")
        else:
            log.info("[checkpoint] this checkpoint stores no rotation eigenvalues (it was written before "
                     "they were kept beside the rotation); the posterior records them as unknown.")
        T_train = build_rotated_bijection(T, V) if V is not None else T
        train_prior = RotatedLatentPrior(latent_inferred_prior, V) if V is not None else latent_inferred_prior
    elif rotate:
        log.info("Computing decorrelating Fisher rotation (REPARAM_ROTATE=True)...")
        # Average the Fisher over the prior (not just GT) so the linear rotation is valid prior-wide.
        # GT-free: the rotation anchors on the prior median with a representative drive (force_prior).
        V, fisher_evals = decorrelate.build_latent_fisher_rotation(
            cfg, T, latent_prior=latent_inferred_prior, force_prior=force_prior, with_values=True,
            m=fm, dz=fdz, n_points=fp)
        # The eigenvalues ride into the posterior's manifest with V (body.transform.fisher_eigenvalues).
        # Without them the saved rotation only says WHICH direction is least constrained, never BY
        # HOW MUCH -- and recovering them afterwards costs a full Fisher re-run. See
        # `python -m core identifiability rotation`.
        _spread = float(fisher_evals[0] / fisher_evals[-1]) if float(fisher_evals[-1]) > 0 else float("inf")
        log.info(f"[fisher] eigenvalue spread (best/worst direction): {_spread:.3g}")
        evals_rec = tensor_to_json(fisher_evals)
        T_train = build_rotated_bijection(T, V)
        train_prior = RotatedLatentPrior(latent_inferred_prior, V)
    else:
        V, T_train, train_prior = None, T, latent_inferred_prior

    # ── TSNPE ─────────────────────────────────────────────────────────────────────────────────────
    # ⚠ THE PROPOSAL IS THE TRUNCATED PRIOR, NEVER THE POSTERIOR. Wrapped around `train_prior`, which
    # is the ROTATED latent prior when the rotation is on -- so the region's axes are the flow's own
    # latent axes, i.e. V's columns, i.e. the Fisher directions. Wrapping the UNROTATED prior instead
    # would silently truncate along physical-ish axes and cut the flat directions on noise, which is
    # exactly what the eigenbasis rule exists to prevent: the region is cut in the rotation's leading
    # directions, flat ones left full width.
    #
    # No proposal correction is applied, and that is correct rather than an omission: truncation is a
    # RESTRICTION, not a reweighting, which is the property that distinguishes TSNPE from SNPE-A/B/C.
    _containment = None                          # per direction, only when a known truth is loaded
    if truncation is not None:
        _P = len(cfg.params_dict) + len(cfg.rescale_params)
        # The region's own guard: the bijection this round trains in must be the one the box was
        # measured in -- V compared directly (a probe cannot see a column permutation) and the probe
        # for the box. Refuses: a region drawn in one rotation and enforced in another deletes support
        # the parent never excluded.
        truncation.check_basis(T_train, dim=_P, device=cfg.hw.device)
        if cfg.has_ground_truth:
            # Inside AS WELL AS outside, one information record per truncated direction, and the same
            # answer on the child's record. The warning below speaks only when the truth is out, so a
            # round whose truth sat inside used to say nothing about it either way.
            with torch.no_grad():
                _z_truth = T_train.inv(cfg.ground_truth_tensor.reshape(1, -1))
            _containment = truncation.containment(_z_truth)
            for _c in _containment:
                if _c["value"] is None:
                    log.info(f"[tsnpe] truth direction {_c['direction']}: not a finite number, so not inside "
                             f"[{_c['lo']:.3g}, {_c['hi']:.3g}]")
                else:
                    log.info(f"[tsnpe] truth direction {_c['direction']}: {_c['value']:+.3g} "
                             f"{'inside' if _c['inside'] else 'outside'} [{_c['lo']:.3g}, {_c['hi']:.3g}]")
            # The generous-region rule's honest failure rate, per run: does the box even contain the
            # loaded cell's truth? Warn, never refuse -- an experimental observation has no truth, and a
            # simulated one's lying outside is a finding about the parent posterior, not a reason to
            # stop.
            # The per-direction wording is _truth_outside_region's, shared with simulated_inference:
            # one sentence for one fact, wherever the operator meets it.
            _bad = _truth_outside_region(T_train, truncation, cfg.ground_truth_tensor)
            if _bad:
                _msg = ("[tsnpe] WARNING: the loaded cell's GROUND TRUTH lies OUTSIDE the truncation "
                        "region -- " + "; ".join(_bad) + ". This round will never see a training row "
                        "near the truth. Continuing, because the truth is a simulated cell's, not the "
                        "data's -- but the parent posterior disagreed with it, and this round inherits "
                        "that.")
                # Said ONCE, as the warning: the print beside it existed only because a print
                # reached the window at info and a warning at warning. A PreflightWarning, whose
                # "always" filter says a repeated judgement every time; a bare UserWarning is shown once
                # per call site and text, so an identical second round in one session would be silent.
                warnings.warn(_msg, PreflightWarning, stacklevel=2, skip_file_prefixes=RUN_BOUNDARY_FILES)
        train_prior = truncate.TruncatedLatentPrior(train_prior, truncation)
        log.info(f"[tsnpe] training on the PRIOR RESTRICTED to {truncation!r}")
        log.info(f"[tsnpe] this artifact will be marked NON-AMORTIZED; it is valid only near the "
                 f"observation its region was drawn around (digest {x_obs_digest}).")

    training_params = pipeline.TrainingPlan(
        model=cfg.model,
        prior=train_prior,                         # <-- latent (rotated if REPARAM_ROTATE)
        t=cfg.t,
        run_size=run_size,
        num_runs=n_runs,
        steady_idx=cfg.steady_idx,
        dt_nd_min=cfg.dt_nd_min,
        dt_exp=cfg.dt_exp,
        t_min_exp=cfg.t_min_exp,
        t_max_exp=cfg.t_max_exp,
        t_scale_bounds=cfg.t_scale_bounds,
        state_dep_drift=cfg.state_dep_drift,
        spontaneous_only=not cfg.has_forcing,
        chi_mode=cfg.chi_mode,
        # No "chi_n_freqs" here on purpose. It is the count an OBSERVATION supplies; training draws K
        # per batch over [CHI_K_MIN_TRAIN, chi_k_pad] and subsets again per row, which is what makes
        # one posterior serve any probe count. It used to be threaded in and silently ignored -- an
        # invitation to "fix" gen_training_data into honouring it and destroy exactly that property.
        chi_f0=cfg.chi_f0,
        chi_freq_bounds=cfg.chi_freq_bounds,
        chi_k_pad=cfg.chi_k_pad,
        chi_max_cycles=cfg.chi_max_cycles,
        # _observation_inits, NOT cfg.inits_tensor: training is ground-truth-free, so a config built from
        # bounds alone (no cell loaded) has an empty inits_dict and cfg.inits_tensor would RAISE. The
        # fallback synthesizes the same model-default inits the training loop itself uses.
        n_vars=_observation_inits(cfg).shape[-1],
        # Tier 1. Both are None-safe downstream and are simply ignored by a box
        # that declares f_scale, so this costs pre-tier-1 runs nothing.
        nd_idx=cfg.tier1_args[0],
        k_b_cell=cfg.tier1_args[1],
        dtype=cfg.hw.dtype,
        device=cfg.hw.device,
    )
    if ckpt_dir is not None:
        # V, its eigenvalues and the probe go in AFTER the rotation, so a fresh run stores the V it
        # just computed and a resumed one stores nothing new (create() is not called on a resume).
        training_params.checkpoint = {
            "dir": ckpt_dir, "identity": ident,
            # device= is load-bearing: T_train holds the rotation V on cfg.hw.device, and a CPU grid
            # into a CUDA matmul is a hard RuntimeError inside build_posterior.
            "probe": training_checkpoint.bijection_probe(
                T_train, len(cfg.params_dict) + len(cfg.rescale_params), device=cfg.hw.device),
            "V": V, "fisher_eigenvalues": evals_rec, "every": ck_every, "resume": resume,
            "parents": {"prior": prior.id},
            "inputs": _inputs_from_cfg(cfg), "hw": cfg.hw,
        }

    # Conditioning layout is [S(x) | log(T) | forcing]. log(T) rides with the summary
    # pathway, so input_dim (the leading summary block) includes it; only the forcing
    # params form the separate forcing pathway.
    # chi-mode routes the padded probe SET through the EmbeddedNet's second pathway in place of the
    # single-frequency forcing block, as a permutation-invariant set encoder.
    forcing_dim = expected_forcing_dim(cfg)        # shared with the manifest + store.load_posterior's mode guard
    from .SBI.statistics import SUMMARY_WIDTH
    input_dim = SUMMARY_WIDTH + 1            # n_summary_stats + log(T); observation-independent

    embedded_net = build_embedding_net(cfg, input_dim, forcing_dim)

    sbi_prior = sbi_prior_wrapper.SBIPriorWrapper(train_prior)

    # Training is amortized (TRAINING_NUM_ROUNDS=1) and observation-independent: x_obs/theta_obs only
    # feed training-time diagnostics, so we pass None — no ground-truth observation needed to train.
    theta_obs_latent = None

    # THE FIT, SAVED AS IT GOES. With its rows in a kept simulation set, the fit is kept at the end of
    # every pass as a record of its own (core.SBI.fit_state), so a training stopped partway -- by a
    # Ctrl-C, a stop asked for in the window, a crash -- can be resumed in a new process instead of started again.
    # Its identity is made here, before the fit: the rows and their batches, the code and the libraries
    # this process loaded, and the constants; the fit adds its settings and the network's shape at its
    # first save. Without kept rows there is nothing to resume on (the run said so before its rotation).
    # A resumed training's session is the kept record's own, reopened as the first step of the fit below.
    session = None
    if kept is None and save_fit is not False and ckpt_dir is not None:
        fit_identity = {"simulation": ident, "batches": n_runs, "code": fit_state.loaded_code(),
                        "constants": fit_state.constants(), "libraries": fit_state.loaded_libraries()}
        # The kept trainings this one could have resumed instead, named before its fit: the settings
        # are the ones the fit itself records, as sbi will use them.
        _settings = pipeline.fit_settings(
            model=DENSITY_ESTIMATOR, hidden_features=hf, num_transforms=nt, num_bins=NSF_NUM_BINS,
            learning_rate=lr, stop_after_epochs=patience, max_num_epochs=max_ep,
            batch_size=TRAINING_BATCH_SIZE,
            z_score_x="none" if getattr(embedded_net, "owns_standardization", False) else "independent",
            device=cfg.hw.device, dtype=cfg.hw.dtype, num_rounds=TRAINING_NUM_ROUNDS)
        # The line only informs, and it comes after the rotation: a kept training's record that cannot be
        # read (a manifest damaged, or saved by hand in another encoding) is warned about, never a reason
        # to stop this training.
        try:
            _matches = fit_state.matching_kept_fits(store, {**fit_identity, "settings": _settings})
        except Exception as _e:                  # noqa: BLE001 -- see above
            _matches = []
            log.warning(f"[fit] the kept trainings could not be listed to name the ones that match these "
                        f"settings ({type(_e).__name__}: {_e}); this run starts a new one.")
        if _matches:
            log.info(f"[fit] {len(_matches)} kept training(s) match these settings and can be resumed: "
                     + ", ".join(f"{k.id} ({k.state}, after pass {k.passes})" for k in _matches)
                     + "; this run starts a new one.")
        _fit_parents = {"prior": prior.id, "simulation": ckpt_dir.name}
        if parent_posterior is not None:
            _fit_parents["parent_posterior"] = parent_posterior.id
        if observation is not None:
            _fit_parents["observation"] = observation.id
        session = fit_state.FitSession(
            store, identity=fit_identity,
            region=None if truncation is None else region_to_json(truncation),
            posterior_name=name, note=note, cfg=cfg,
            config={**config_from_cfg(cfg), "num_runs": n_runs, "run_size": run_size, "run_size_cap": size_cap,
                    "hidden_features": hf, "num_transforms": nt, "learning_rate": lr,
                    "stop_after_epochs": patience, "max_num_epochs": max_ep, "checkpoint_every": ck_every},
            parents=_fit_parents,
            fingerprints={"gmm": prior.fingerprint, "V": tensor_digest(rotation_of(T_train)),
                          "probe": tensor_digest(training_params.checkpoint["probe"])})

    # From the fit to the read-back, a training that stops is recorded on its kept fit, whose lock is
    # then let go: stopped during the fit, or after it with its posterior not written (a full disk after
    # days of training), it can be resumed, or deleted, without restarting the program.
    try:
        if kept is not None:
            # The kept record reopened, its lock taken: from here every way out lets it go -- a stop while
            # its simulation set is read back (minutes at full size, inside the training call), a check
            # that fails once the rows are read, a stop during the fit or the posterior's write, the end.
            session = fit_state.FitSession.reopen(store, kept, cfg=cfg)
            session.posterior_name = name        # the kept record's name, from the record's next write on
        # hf, nt, lr, patience and max_ep were resolved (and range-checked) above, before any spend -- not
        # inlined into this call -- so the manifest records what was actually used.
        posterior_latent, pos_diagnostics = pipeline.train_nn(
            training_params, model=DENSITY_ESTIMATOR, prior=sbi_prior,
            embedding_net=embedded_net, forcing_prior=force_prior,
            nd_dim=len(cfg.params_dict), forcing_idx=cfg.forcing_idx, rescale_idx=cfg.rescale_idx,
            x_obs=None, theta_obs=theta_obs_latent, num_rounds=TRAINING_NUM_ROUNDS,
            return_diagnostics=True,
            theta_transform=T_train,
            hidden_features=hf, num_transforms=nt, num_bins=NSF_NUM_BINS,
            learning_rate=lr, stop_after_epochs=patience,
            max_num_epochs=max_ep, show_train_summary=TRAINING_SHOW_SUMMARY,
            batch_size=TRAINING_BATCH_SIZE, device=cfg.hw.device, fit_saver=session,
            fit_resume=session.resume_pair if kept is not None else None,
        )
        if session is not None:
            session.finished()

        # The tsnpe kept-fraction lines stay exactly as they were (they are how the generous-region rule is
        # watched); they run before the write.
        _acc = _in = _tot = None
        if truncation is not None and hasattr(train_prior, "acceptance_rate"):
            # THE GENEROUS-REGION RULE: the fraction of prior mass this round threw away, measured rather
            # than assumed. Deleted support is a one-way ratchet -- no later round can recover it -- so the
            # number belongs in the run log next to the artifact it produced. TWO numbers, and they
            # differ: the rejection sampler's acceptance is P(A) of the draws BEFORE gen_training_data's
            # per-batch t_scale override; the recorded containment is what the training set holds after
            # it, and only the second says how much of the set actually lies in the region.
            _acc = float(train_prior.acceptance_rate)
            _in, _tot = getattr(train_prior, "recorded_counts", (0, 0))
            log.info(f"[tsnpe] the truncation accepted {_acc:.3%} of prior draws at the rejection sampler "
                     f"(P(A), PRE-override); {1 - _acc:.3%} of the prior's mass along the truncated "
                     f"directions is unavailable to later rounds.")
            log.info(f"[tsnpe] post-override containment of the recorded training targets: "
                     + ("not measured -- no rows were generated or loaded in this process"
                        if not _tot else f"{_in:,}/{_tot:,} = {_in / _tot:.3%}")
                     + " (this is the number that says how much of the training set lies in the region).")

        assert isinstance(posterior_latent, DirectPosterior)

        keys = list(cfg.params_dict) + list(cfg.rescale_params)
        V_rec = rotation_of(T_train)             # THE one decoder of the convention; None when unrotated
        probe = training_checkpoint.bijection_probe(T_train, len(keys), device=cfg.hw.device)
        diag = pos_diagnostics or {}
        _best = diag.get("best_validation_loss")
        with store.create("posterior", cfg, name=name, note=note, if_name_taken=if_name_taken) as w:
            if session is not None and session.resumed:
                w.log_prefix = session.log_before     # the earlier processes' records, then this one's
            file_manager.atomic_torch_save(posterior_latent, w.payload("posterior.pt"))
            if diag.get("validation_loss"):
                file_manager.atomic_savez(w.payload("loss.npz"), dict(
                    training_loss=np.asarray(diag.get("training_loss", []), dtype=float),
                    validation_loss=np.asarray(diag.get("validation_loss", []), dtype=float),
                    best_validation_loss=float(_best if _best is not None else float("nan")),
                    epochs_trained=int(diag.get("epochs_trained") or -1),
                    stop_after_epochs=int(diag.get("stop_after_epochs") or -1)))
                # A figure the posterior can be saved without, since loss.npz holds its curves: one that cannot
                # be drawn, saved or shown costs a warning, never the trained posterior. A stop still passes.
                loss_sink = w.fig_sink(fig_sink, optional=True)
                open_before = set(plt.get_fignums())
                try:
                    fig_loss = visualizers.plot_training_loss(diag)
                except Exception as _e:              # noqa: BLE001 -- the figure, never the training
                    # What the failed drawing opened reaches no sink, which is where a figure is closed: it is closed
                    # here, and only it, or pyplot would hold it until the process ends.
                    with contextlib.suppress(Exception):
                        for _number in set(plt.get_fignums()) - open_before:
                            plt.close(_number)
                    w.figure_lost("Training loss", "drawn", _e)
                else:
                    if fig_loss is not None:
                        loss_sink("Training loss", fig_loss)
            w.parents = {"prior": prior.id}
            if ckpt_dir is not None:
                w.parents["simulation"] = ckpt_dir.name
            if parent_posterior is not None:
                w.parents["parent_posterior"] = parent_posterior.id
            if observation is not None:
                w.parents["observation"] = observation.id
            w.fingerprints = {"gmm": prior.fingerprint, "V": tensor_digest(V_rec), "probe": tensor_digest(probe)}
            # The three Fisher settings are recorded only when the rotation RAN in this process, and
            # fisher_evals is its one witness (only the freshly-computed branch sets it). A
            # resumed run reuses the checkpoint's V -- whose header carries no m, dz or points -- a truncated
            # round reuses the region's, and an unrotated run has no Fisher at all: each records None, never
            # the settings of a Fisher nobody computed. When it ran, the values are the ones it was called
            # with, resolved at entry. The eigenvalues are another matter: they describe the rotation, not
            # the run that computed it, so they travel with V -- from the cache header on a resume, from
            # the parent posterior's record on a narrowing round -- and are recorded whenever known, while
            # the three settings are written only when the Fisher ran here.
            _fisher_ran = fisher_evals is not None
            w.config.update({"num_runs": n_runs, "run_size": run_size, "hidden_features": hf, "num_transforms": nt,
                             "learning_rate": lr, "stop_after_epochs": patience,
                             "fisher_m": fm if _fisher_ran else None,
                             "fisher_dz": fdz if _fisher_ran else None,
                             "fisher_points": fp if _fisher_ran else None,
                             "checkpoint_every": ck_every, "max_num_epochs": max_ep})
            w.body = {
                "mode": cfg.observation_mode,
                "conditioning": conditioning_block(cfg),
                "transform": {"param_keys": keys,
                              "log_params": list(resolved_log_params(cfg, log_params=_log_params_for(cfg))),
                              "nd_lows": [float(b[0]) for _, b in cfg.params_dict.values()],
                              "nd_highs": [float(b[1]) for _, b in cfg.params_dict.values()],
                              "rescale_lows": [float(b[0]) for _, b in cfg.rescale_params.values()],
                              "rescale_highs": [float(b[1]) for _, b in cfg.rescale_params.values()],
                              "V": tensor_to_json(V_rec), "V_orientation": "columns",
                              "fisher_eigenvalues": evals_rec, "V_digest": tensor_digest(V_rec)},
                "amortized": truncation is None,
                "truncation": None if truncation is None else region_to_json(truncation),
                "training": {"n_runs": n_runs, "run_size": run_size,
                             "resumed_from_batch": int(_st["batches_done"]) if ckpt_resumed is not None else None,
                             "hidden_features": hf, "num_transforms": nt, "learning_rate": lr,
                             "stop_after_epochs": patience,
                             "epochs_trained": diag.get("epochs_trained"),
                             "best_validation_loss": (float(_best) if _best is not None and math.isfinite(float(_best)) else None),
                             "fisher_spread": (_spread if _spread is not None and math.isfinite(_spread) else None),
                             "tsnpe_acceptance": _acc,
                             "tsnpe_containment": None if _tot is None else {"inside": int(_in), "total": int(_tot)},
                             "truth_containment": _containment,
                             # The acceptances the parent was loaded under, so a round drawn from a
                             # narrowed parent is marked as one; none without a parent.
                             "accepted": list(getattr(parent_posterior, "accepted", None) or []),
                             "wall_seconds": time.time() - _t0,
                             # The kept training this posterior's fit was saved as while it ran: None
                             # when it was not saved, and over how many processes and how long.
                             "resumed_fit": bool(session is not None and session.resumed),
                             "fit_id": session.id if session is not None else None,
                             "fit_processes": session.processes if session is not None else 1,
                             "fit_wall_seconds": (session.wall_seconds() if session is not None and session.id
                                                  else None)},
            }
        # Read back through the loader: the freshly written artifact is verified exactly as a later load
        # would verify it (box, width, the rotation against the pickled prior, the region's basis).
        loaded = store.load_posterior(cfg, w.id, accept=Accept(truncated=True))
    except (fit_state.FitMismatch, training_checkpoint.CheckpointMismatch) as e:
        if kept is None or session is None:
            # Not a resume: a new training meeting a cache that does not match fails as it always has.
            if session is not None:
                session.stopped(e)
                kept_note = session.kept_note()
                if kept_note is not None:
                    e.kept_fit = kept_note
            raise
        # A RESUME THAT CANNOT CONTINUE. Found once the rows were read back -- the simulation set no
        # longer matches its own record, or the split, the network or its standardisers rebuilt from
        # the rows are not the kept ones -- so it will not continue in this process or any other: the
        # record says why, and nothing else of it changes.
        reason = str(e).rstrip(".")
        session.mark_unresumable(reason)
        raise Refusal(f"The kept training {kept.id} cannot be resumed: {reason}.", field="resume_fit") from None
    except BaseException as e:
        if session is not None:
            session.stopped(e)
            # The kept training a stop or a failure leaves rides on the exception itself, re-raised as it is
            # (a ``raise ... from`` would hand on another exception, without it): whoever catches it -- the
            # window, to ask whether to keep the training and to offer to resume it -- has its id and its
            # passes, which otherwise only the run's lines and the store's listing say.
            kept_note = session.kept_note()
            if kept_note is not None:
                e.kept_fit = kept_note
        raise
    if session is not None:
        session.done(loaded.name or loaded.id)
    loaded.diagnostics = pos_diagnostics
    loaded.accepted = []                     # a round just trained is not an "accepted" load
    return loaded


def observation_digest(x_obs: torch.Tensor) -> str:
    """16-hex digest of a conditioning vector -- the store's tensor_digest, kept under this name."""
    from .artifacts.manifest import tensor_digest
    return tensor_digest(x_obs)


@public_entry
def build_truncation_region(posterior, observation, *,
                            n_directions: int = None, level: float = None,
                            t_scale_idx: int | None = None):
    """The TSNPE region for the NEXT round, drawn from ``posterior`` around ``observation``.

    THE OBSERVATION-DIGEST RULE (a round refuses unless the stored observation matches) is now
    structural: the observation is an artifact whose payload the loader hashed against its manifest,
    so the region can only ever be drawn around a recorded observation -- the digest check below is a
    second, cheap look at the same payload the loader already checked, not a substitute for it (an
    in-session ``LoadedObservation`` cannot have been tampered with in between).
    The region also records the parent's basis (its V and a probe of its whole training transform:
    the region-carries-its-basis rule) and the GMM fingerprint of the parent's TRAINING prior (the
    prior pickled inside the posterior) -- the base prior its box restricts -- so ``build_posterior``
    can refuse a round started with another prior loaded; ``check_basis`` sees V and the box, not the
    GMM.

    :param posterior: the parent LoadedPosterior. Its ``.posterior.T`` is the only carrier of the
                      latent basis the region is measured in, so a parent whose transform is missing
                      is refused: it cannot say which coordinate its samples are in.
    :param observation: the LoadedObservation the region is drawn around.
    :param t_scale_idx: t_scale's index in the latent, ``len(cfg.params_dict) + cfg.rescale_idx[
                        "t_scale"]``; taken from the observation's recorded parameter order when not
                        given. REQUIRED at this level: a direction that loads on t_scale is not
                        truncated, because the per-batch t_scale override would turn its box into a
                        reweighting.
    """
    x_obs = observation.x_obs
    if observation_digest(x_obs) != observation.digest:
        raise Refusal(
            f"Observation '{observation.name or observation.id}' does not hash to its own digest; "
            f"a region drawn from it would delete prior support on the strength of data nobody "
            f"recorded -- and truncation is one-way, so a later round cannot undo it.",
            field="observation")
    if t_scale_idx is None:
        keys = list(observation.manifest.config.get("param_keys") or [])
        if "t_scale" not in keys:
            raise Refusal(
                "build_truncation_region needs t_scale's latent index (t_scale_idx=len(cfg.params_dict) "
                "+ cfg.rescale_idx['t_scale']) -- a direction that loads on t_scale must not be "
                "truncated, since cutting it would turn the restriction into a reweighting -- and "
                + ("the observation carries no param_keys to derive it from." if not keys
                   else f"its recorded parameter order {keys} contains no t_scale."))
        t_scale_idx = keys.index("t_scale")
    # THE REGION-CARRIES-ITS-BASIS RULE: the region records the PARENT's basis -- its rotation V and
    # the bijection probe of its whole training transform -- so the retrain can reuse that V and refuse
    # any other. Without this the box's "direction j" is a number with no coordinate attached.
    T_parent = getattr(posterior.posterior, "T", None)
    if T_parent is None:
        raise Refusal(
            "build_truncation_region needs the parent's TransformedPosterior: its .T is the only "
            "carrier of the latent basis the region is measured in. A bare DirectPosterior cannot say "
            "which coordinate its samples are in, so a region drawn from it cannot be applied safely.",
            field="posterior")
    V = rotation_of(T_parent)
    latent = posterior.latent
    # Belt and braces against a rotation saved transposed: the parent's transform must rotate by the
    # rotation its own network was trained under (the one pickled in its prior). A posterior loaded
    # from the store has been checked already (loading refuses any disagreement); an in-session one is
    # consistent by construction; anything else would hand the whole round a self-consistent wrong
    # basis.
    _V_net = rotation_of_prior(getattr(latent, "prior", None))
    if _V_net is not None and (
            V is None or V.shape != _V_net.shape or not torch.allclose(
                V.detach().cpu().to(torch.float64), _V_net.detach().cpu().to(torch.float64), atol=1e-6)):
        raise Refusal(
            f"The parent posterior's transform "
            f"{'has no rotation' if V is None else 'does not rotate by the rotation'} "
            f"{'although' if V is None else 'that'} its network was trained under (the one inside its "
            f"training prior{'' if V is None else f', {tuple(_V_net.shape)} against {tuple(V.shape)}'}) "
            f"-- a transposed, missing or foreign rotation. Load the posterior from the store: loading "
            f"checks its recorded rotation against the one inside its training prior and refuses any "
            f"disagreement.", field="posterior")
    _box = next((p for p in T_parent.parts if isinstance(p, UnitToBoxTransform)), None)
    if _box is None:
        raise Refusal("The parent posterior's transform has no parameter box; the region's probe "
                      "cannot be sized from it.")
    probe = training_checkpoint.bijection_probe(T_parent, int(_box.lows.numel()),
                                                device=transform_device(T_parent))
    # The base prior the box restricts, by fingerprint; None when the parent carries no GMM (a
    # legacy or stand-in posterior), which build_posterior treats as unverifiable, not as wrong.
    # RECORDED from the prior pickled inside the parent, as it always has been -- not from
    # ``posterior.fingerprint`` -- with the two compared here: for every real wrapper they are the
    # same value by construction (store.py's load_posterior computes .fingerprint by this same walk),
    # so a mismatch means the artifact on disk is not what its own loader described.
    _walked_fp = _gmm_fingerprint(getattr(latent, "prior", None))
    _claimed_fp = posterior.fingerprint
    if _claimed_fp is not None and _walked_fp is not None and _claimed_fp != _walked_fp:
        raise Refusal(
            f"the parent wrapper claims training prior {_claimed_fp} but pickles {_walked_fp}: reload "
            f"the parent through the store (ArtifactStore.load_posterior, i.e. build_posterior's load "
            f"branch), which computes the fingerprint by this same walk. A wrapper whose fingerprint "
            f"disagrees with the prior it pickles is not a current PRISM artifact, and the region would "
            f"record the wrong base prior for the next round to be checked against.", field="posterior")
    return truncate.region_from_posterior(
        latent, x_obs.to(transform_device(T_parent)),
        n_directions=truncate.DEFAULT_N_DIRECTIONS if n_directions is None else int(n_directions),
        level=truncate.DEFAULT_HPD if level is None else float(level),
        V=V, probe=probe, x_obs_digest=observation.digest, t_scale_idx=int(t_scale_idx),
        prior_fingerprint=_walked_fp)


def expected_forcing_dim(cfg: SimConfig) -> int:
    """Width of the conditioning vector's forcing/chi block for this config. Single source of truth,
    shared by build_posterior's EmbeddedNet, the conditioning block every posterior and observation
    manifest records (``manifest.conditioning_block``) and the load-side checks in
    ``ArtifactStore.load_posterior`` and ``load_observation``.

    Under chi this is a function of the PAD, not of the probe count -- which is the one line that buys
    K-agnosticism. A posterior trained with K drawn over 2..K_PAD loads against a config declaring any
    other probe count with NO width guard loosened anywhere.
    """
    return chi.n_chi_features(cfg.chi_k_pad) if cfg.chi_mode else len(cfg.force_params_dict)


def build_embedding_net(cfg: SimConfig, input_dim: int = None, forcing_dim: int = None):
    """The ONE construction site for the conditioning network.

    The sizing arithmetic used to be duplicated in two scripts as well as here, so a layout change
    had three places to be wrong in. Under chi the forcing pathway's hidden dims are CONSTANTS
    (the set encoder's geometry is independent of the pad, or no two pads could share a checkpoint);
    everything else keeps the original forcing_dim-derived sizing byte-for-byte.
    """
    from .SBI.statistics import SUMMARY_WIDTH
    input_dim = (SUMMARY_WIDTH + 1) if input_dim is None else input_dim
    forcing_dim = expected_forcing_dim(cfg) if forcing_dim is None else forcing_dim
    if cfg.chi_mode:
        return embedded_network.EmbeddedNet(
            input_dim, 3 * input_dim // 2, (5 * input_dim // 2, 2 * input_dim),
            forcing_dim=forcing_dim,
            forcing_layer_dims=(config.CHI_PHI_DIM, config.CHI_SET_OUT),
            merge_layer_dim=2 * input_dim,
            chi_k_pad=cfg.chi_k_pad, chi_band=cfg.chi_freq_bounds,
        )
    return embedded_network.EmbeddedNet(
        input_dim, 3 * input_dim // 2, (5 * input_dim // 2, 2 * input_dim),
        forcing_dim=forcing_dim,
        forcing_layer_dims=(forcing_dim * 4, forcing_dim * 2),
        merge_layer_dim=2 * input_dim,
    )


def check_observation_in_distribution(cfg: SimConfig, inferred_prior, force_prior,
                                      n_samples: int = 2000,
                                      lo_pct: float = 1.0, hi_pct: float = 99.0) -> list:
    """Warn when the chosen ground truth / drive sits outside the region the network was TRAINED on.

    Bounds-checking is NOT enough, and this is the check that would have caught the 2026-07-27 retrain:
      * the ND prior is a stability-SCREENED GMM, so a value can sit inside the box yet in a near-empty
        corner the training data never visited; and
      * the forcing block is deliberately not range-checked at all, so a cell with amp=freq=0 was being
        conditioned against a log-uniform drive prior that *cannot produce 0* -- a point of zero
        probability under training, where the flow can only revert to the prior.

    SAMPLING-based on purpose: the latent prior is mixed-device (cpu rescale bijection + cuda ND GMM) and
    the pipeline rule is sample-only, never ``.log_prob``.

    :return: human-readable warnings; empty when everything is comfortably in-distribution.
    """
    if not cfg.has_ground_truth:
        return []
    msgs = []

    def _flag(kind, names, values, samples):
        if samples is None or samples.numel() == 0:
            return
        s = samples.detach().to("cpu", torch.float64)
        lo = torch.quantile(s, lo_pct / 100.0, dim=0)
        hi = torch.quantile(s, hi_pct / 100.0, dim=0)
        for i, name in enumerate(names):
            # PHASE is circular: its prior is uniform over a full turn, so 0 and 2*pi are the same point
            # and a percentile band says nothing about being in-distribution. Every phase is reachable.
            if name.split("_")[0] == "phase":
                continue
            v = float(values[i])
            if not (float(lo[i]) <= v <= float(hi[i])):
                msgs.append(
                    f"{kind} '{name}' = {v:g} lies outside the training prior's {lo_pct:g}-{hi_pct:g}% "
                    f"range [{float(lo[i]):g}, {float(hi[i]):g}]. The posterior will extrapolate here "
                    f"and may simply revert to the prior for this parameter.")

    with torch.no_grad():
        try:
            theta = inferred_prior.sample((n_samples,))
        except Exception:                              # noqa: BLE001 -- a diagnostic must never break a run
            theta = None
        _flag("Ground-truth parameter", list(cfg.params_dict) + list(cfg.rescale_params),
              cfg.ground_truth, theta)

        if cfg.has_forcing and not cfg.chi_mode:
            # chi-mode ignores the cell's own drive entirely, so it cannot be out-of-distribution there.
            try:
                drive = force_prior.sample((n_samples,)) if force_prior is not None else None
            except Exception:                          # noqa: BLE001
                drive = None
            _flag("Drive parameter", list(cfg.force_params_dict),
                  [v for v, _ in cfg.force_params_dict.values()], drive)
    return msgs


def _observation_inits(cfg: SimConfig) -> torch.Tensor:
    """
    (1, n_vars) initial conditions for observation-side simulation (PPC / eye-test): the loaded cell's
    inits when present (simulated branch), else the model-default the training loop synthesizes
    (experimental branch has no cell; the transient washes these out). A user model's declared starts
    give that row, a range drawn from the same seeded RandomState(0) the built-ins' row is, the global
    stream untouched.
    """
    if cfg.inits_dict:
        return cfg.inits_tensor
    from core import registry
    if registry.is_user_model(cfg.model):
        from core.SBI.Priors.user_prior import drawn_inits
        return drawn_inits(registry.get(cfg.model), 1, np.random.RandomState(0), dtype=cfg.hw.dtype,
                           device=cfg.hw.device)
    n_pos, n_prob = pipeline.INIT_SHAPES[cfg.model.lower()]
    rng = np.random.RandomState(0)
    arr = np.concatenate([rng.randint(0, 10, size=(1, n_pos)), np.zeros((1, n_prob))], axis=1)
    return torch.tensor(arr, dtype=cfg.hw.dtype, device=cfg.hw.device)


def _calibration_prior(cfg: SimConfig, posterior: LoadedPosterior, prior: LoadedPrior):
    """The proposal a calibration set must be drawn from, and the bijection it is drawn through:
    ``(val_latent_prior, T, truncation)``.

    Factored out so ``core.diagnostics.sbc_repeats`` draws through THE SAME code. The rotation wrap,
    the basis check and the truncation wrap ARE the calibrate-on-the-region rule, and a second copy of
    them is how a repeat-SBC run comes to draw theta* from the full prior while the flow was trained
    on the region.
    """
    post, inferred_prior = posterior.posterior, prior.prior
    truncation = post.truncation
    # Posterior's actual transform (rotated if REPARAM_ROTATE) so the cal prior + theta_transform match.
    T = (post.T if isinstance(post, TransformedPosterior)
         else build_inferred_bijection(cfg, log_params=_log_params_for(cfg)))

    # Critical: draw theta_star from the PRIOR (not the posterior) for valid SBC.
    val_latent_prior = _build_latent_prior_for_validation(cfg, inferred_prior)
    # If the posterior uses a decorrelating rotation, rotate the calibration prior to match it.
    # rotation_of is the ONE decoder of parts[0].M == V^T; reading the attribute here directly is
    # how the GUI's deferred save came to write V transposed.
    _V_post = rotation_of(T)
    if _V_post is not None:
        val_latent_prior = RotatedLatentPrior(val_latent_prior, _V_post)
    if truncation is not None:
        # AFTER the rotation wrap: the region's dims index the rotated latent w = z @ V, and its basis
        # must be the one this posterior evaluates in -- the same check a training round makes.
        truncation.check_basis(T, dim=len(cfg.params_dict) + len(cfg.rescale_params), device=cfg.hw.device)
        val_latent_prior = truncate.TruncatedLatentPrior(val_latent_prior, truncation)
        log.info(f"[tsnpe] calibration draws theta* from the PRIOR RESTRICTED to {truncation!r}: SBC and "
                 f"TARP certify calibration ON THE REGION -- they cannot tell whether the region cut real "
                 f"mass at x_obs.")
    return val_latent_prior, T, truncation


def _draw_calibration_set(cfg: SimConfig, val_latent_prior, T, force_prior, *, n_cal: int,
                          cal_n_scales: "int | None", chi_k_fixed: "int | None" = None):
    """Simulate the calibration set: ``(x_cal, theta_star)``, theta* PHYSICAL. ``T`` is always given
    here, and ``gen_cal_data`` applies it to the latent draw before returning --
    ``theta_transform(theta_star_latent)`` (``analysis.gen_cal_data``) -- so the caller must NOT
    push theta* through ``T`` again; a caller that trusted "latent" here would transform it twice.

    ``n_cal`` is already RESOLVED -- validate_calibration applies its SBC_N_CAL default before calling,
    and sbc_repeats has a default of its own -- so this helper never reads a module constant.

    ``chi_k_fixed`` stratifies the draw by probe count. None is the POOLED draw, over the same mixture
    of counts training saw, and is what validate_calibration always passes; ``core.diagnostics.sbc_repeats``
    passes a count to run one stratum at a time, because a pooled SBC over a mixture of counts can be
    flat while each count is miscalibrated in compensating directions.
    """
    return analysis.gen_cal_data(
        model=cfg.model, prior=val_latent_prior,
        forcing_prior=force_prior,
        t=cfg.t, steady_idx=cfg.steady_idx, dt_nd_min=cfg.dt_nd_min,
        n_cal=n_cal,
        cal_n_scales=cal_n_scales,
        nd_dim=len(cfg.params_dict), forcing_idx=cfg.forcing_idx, rescale_idx=cfg.rescale_idx,
        dt_exp=cfg.dt_exp, t_min_exp=cfg.t_min_exp, t_max_exp=cfg.t_max_exp,
        t_scale_bounds=cfg.t_scale_bounds,
        theta_transform=T,
        state_dep_drift=cfg.state_dep_drift,
        # _observation_inits: SBC/TARP draw theta from the PRIOR and need no ground truth, so this must
        # work on a cell-free config (cfg.inits_tensor would raise). See build_posterior.
        spontaneous_only=not cfg.has_forcing, chi_mode=cfg.chi_mode,
        chi_f0=cfg.chi_f0, chi_freq_bounds=cfg.chi_freq_bounds,
        chi_k_pad=cfg.chi_k_pad, chi_max_cycles=cfg.chi_max_cycles,
        chi_k_fixed=chi_k_fixed,
        n_vars=_observation_inits(cfg).shape[-1],
        nd_idx=cfg.tier1_args[0], k_b_cell=cfg.tier1_args[1],
        dtype=cfg.hw.dtype, device=cfg.hw.device,
    )


def _sbc_reference_sample(cfg: SimConfig, val_latent_prior, T, truncation, inferred_prior, theta_star):
    """check_sbc's reference sample: the draw its data-averaged-posterior test compares ranks against.

    It must come from the SAME proposal theta* did -- the data-averaged posterior converges to that
    proposal, and against the full prior c2st_dap reports a miscalibration that is not one. That
    proposal is the restricted prior mapped through the posterior's own bijection AND THEN the
    per-batch t_scale override theta* went through in gen_training_data: without mirroring it, a
    region that constrains a t_scale-loaded direction pins the reference's t_scale while theta*'s
    spans the whole schedule, and c2st_dap[t_scale] reads ~1 by construction. A permutation of
    theta*'s own t_scale column IS the schedule's marginal, drawn independently of the other
    coordinates -- exactly the override's effect.
    """
    if truncation is None:
        return inferred_prior.sample((theta_star.shape[0],)).cpu()
    with torch.no_grad():
        _z_ref = val_latent_prior.sample((theta_star.shape[0],)).to(device=cfg.hw.device, dtype=cfg.hw.dtype)
        _ref = T(_z_ref).detach().cpu()
    _i_t = len(cfg.params_dict) + cfg.rescale_idx["t_scale"]
    _ref[:, _i_t] = theta_star[torch.randperm(theta_star.shape[0]), _i_t].to(_ref)
    return _ref


_VERDICT_CAVEAT = ("t_scale's rank test rests on the calibration's (t_scale, T_obs) operating points, not "
                   "on its datasets, so it has less power than the other parameters' tests.")


def calibration_verdict(ks_pvals: Sequence[float], names: Sequence[str], assumed: Sequence[str],
                        tarp_ks_p: float, *, alpha: float = 0.05) -> dict:
    """Whether a calibration passes, by one fixed rule. PASS when both hold:

    - every parameter's rank-uniformity test has KS p >= ``alpha / len(names)``, so that all of them
      together keep one ``alpha`` false-alarm rate. An assumed input is judged like every other
      parameter: its test is valid, and a mis-modelled assumed value is a real flaw;
    - the joint coverage test (TARP) has KS p >= ``alpha``.

    A p exactly at its threshold passes. A None or non-finite p fails, and is recorded as None (a
    manifest refuses NaN). A FAIL is a result for the caller to record, never an exception.

    :param ks_pvals: the rank tests' KS p-values, one per name, in the same order.
    :param names: the parameter keys, ``list(params_dict) + list(rescale_params)``.
    :param assumed: the keys reported as assumed inputs (``SimConfig.assumed_params``); each entry of
                    ``parameters`` says whether its key is one.
    :param tarp_ks_p: the joint coverage test's KS p-value.
    :param alpha: the family-wise false-alarm rate.
    :return: ``{"passed", "alpha", "threshold", "parameters": [{"name", "ks_p", "passed", "assumed"}],
             "tarp": {"ks_p", "passed"}, "caveat"}``.
    :raises ValueError: when ``ks_pvals`` and ``names`` differ in length, or ``names`` is empty -- a
                    caller's programming error, not a refusal.
    """
    ks, names, assumed = list(ks_pvals), list(names), set(assumed)
    if not names or len(ks) != len(names):
        raise ValueError(f"calibration_verdict needs one rank-test p-value per parameter; got {len(ks)} "
                         f"p-values for {len(names)} parameters")
    threshold = alpha / len(names)
    parameters = []
    for name, p in zip(names, ks):
        p = _num(p)
        parameters.append({"name": name, "ks_p": p, "passed": p is not None and p >= threshold,
                           "assumed": name in assumed})
    t = _num(tarp_ks_p)
    tarp = {"ks_p": t, "passed": t is not None and t >= alpha}
    return {"passed": all(p["passed"] for p in parameters) and tarp["passed"], "alpha": alpha,
            "threshold": threshold, "parameters": parameters, "tarp": tarp, "caveat": _VERDICT_CAVEAT}


def _verdict_message(verdict: dict, seed: "int | None", n_scales: int, n_cal: int) -> str:
    """The verdict as one multi-line record: the rule and the result, one row per parameter (an
    assumed input marked), the joint coverage row, and the caveat with this calibration's counts."""
    head = (f"[verdict] {'PASS' if verdict['passed'] else 'FAIL'}: every parameter's rank test at KS p >= "
            f"{verdict['alpha']:g}/{len(verdict['parameters'])} = {verdict['threshold']:.4g} and the joint "
            f"coverage test at KS p >= {verdict['alpha']:g}"
            + ("" if seed is None else f" (calibration seed {seed})"))

    def row(label, p, ok):
        return f"  {label:<20s} KS p {'n/a' if p is None else f'{p:.4g}':<8s} {'pass' if ok else 'FAIL'}"

    lines = [head] + [row(p["name"] + (" (assumed input)" if p["assumed"] else ""), p["ks_p"], p["passed"])
                      for p in verdict["parameters"]]
    lines += [row("joint coverage", verdict["tarp"]["ks_p"], verdict["tarp"]["passed"]),
              f"  {verdict['caveat']} This calibration: {n_scales} operating points for {n_cal} datasets."]
    return "\n".join(lines)


# ── Step 4a: Calibration diagnostics (data-free — no chosen observation) ─────
@public_entry
def validate_calibration(cfg: SimConfig, posterior: LoadedPosterior, prior: LoadedPrior,
                         *, name: str = "", note: str = "", fig_sink=None, store=None,
                         n_cal: int | None = None, cal_n_scales: int | None = None,
                         num_posterior_samples: int = 1000, seed: int | None = None) -> LoadedCalibration:
    """
    Data-free posterior calibration: SBC (Talts 2018, marginals) + expected coverage (TARP, Lemos
    2023). Both draw their calibration set from the PRIOR (theta_star ~ prior, x_cal simulated), so
    this runs right after training with no chosen observation. WRITES a calibration artifact
    (results.json, ranks.npz, the three figures, a manifest naming the posterior and prior as
    parents) inside ``store.create``, so a failure partway through leaves no half-artifact.

    It ends on ONE verdict (``calibration_verdict``), recorded in ``results["verdict"]`` and said as
    the stage's last record: PASS when every parameter's rank test reaches KS p >= 0.05 / (their
    number), an assumed input included, and the joint coverage test reaches KS p >= 0.05. A FAIL is a
    result: the calibration is still written and returned.

    ⚠ FOR A TSNPE POSTERIOR THE PRIOR IS THE TRUNCATED ONE (the calibrate-on-the-region rule). With
    pt = p·1_A/P(A), NPE trained on pt(θ)p(x|θ) converges to pt(θ|x) = p(θ|x)·1_A(θ)/P(A|x) --
    exact, but equal to p(θ|x) only on the set of x whose posterior mass lies in A (which the round
    intends to contain x_obs and does not verify). The absence of a proposal correction is a property
    of the LOSS and holds for every x; what is x_obs-specific is only that P(A|x_obs) ≈ 1. So SBC/TARP
    must draw θ* from pt: drawn from the full prior they measure extrapolation where the flow saw no
    row, and check_sbc's data-averaged-posterior test reports a false miscalibration by construction.
    What a flat result then certifies is calibration ON THE REGION; it cannot tell whether the region
    cut real mass at x_obs. (The failure is NOT a pair of rank spikes: the ranks here are per PHYSICAL
    parameter, and a latent box is unbounded in the untruncated directions, so ranks pile up
    continuously toward the ends in proportion to Σ_{j<k} V[i,j]².)

    THE t_scale OVERRIDE. The calibration draws pass through gen_training_data's per-batch t_scale
    override exactly as the training rows did, so the calibration proposal IS the training proposal
    -- and that proposal is the truncated prior only along directions that carry no t_scale loading.
    Along a direction that does, the override carries θ* off the box (a restriction becomes a
    reweighting by P(A | θ_-t), or a no-op when the direction IS the t_scale axis, as it is for the
    round-0 rotation's direction 0). check_sbc's reference sample therefore mirrors the override --
    its t_scale column is a permutation of θ*'s own -- so it is the proposal the flow was trained on,
    not the pure region. region_from_posterior SKIPS any direction whose |V[t_scale, j]| exceeds
    truncate.t_scale_loading_max, so the residual tilt is bounded by the summed squared loadings it
    prints; the kept fraction below is the pure region's P(A) at the rejection sampler, and the
    containment of the recorded calibration targets printed beside it is what the override left.

    :param posterior / prior: the LoadedPosterior and the LoadedPrior it was trained from; the region
                     comes off the posterior, and the acceptances it was loaded under
                     (``posterior.accepted``) are recorded in ``results["accepted"]``.
    :param n_cal: calibration datasets for SBC/TARP; None = config.SBC_N_CAL.
    :param cal_n_scales: (t_scale, T_obs) operating points the calibration set is spread over; None =
                     config.CAL_N_SCALES.
                     ⚠ This is `t_scale`'s EFFECTIVE SAMPLE SIZE, not a speed dial. Lowering
                     it is a DIFFERENT measurement, not a faster one -- "SBC flat on all 13" is
                     strong for 11 of them and materially weaker for `t_scale` and anything the probe
                     design controls, and this number is why.
    :param num_posterior_samples: draws per calibration point for SBC and TARP (1000 = the historical
                     constant).
    :param seed: None (the default) seeds nothing: the calibration draws on in the caller's streams,
                     so a caller that seeded a whole chain of stages once covers its calibration too.
                     A whole number from 0 makes the calibration repeatable: every draw -- the set,
                     the rank test's posterior draws and reference sample, the coverage test's draws
                     and the informativeness estimate -- runs on a stream derived from it and a fixed
                     calibration tag (``core.rng.calibration_seed``), so on one device the same seed
                     repeats the calibration -- the same set and the same verdict bit for bit on the
                     CPU; on a CUDA card a kernel's reduction order is not fixed, so the numbers are
                     not bitwise and a verdict at its threshold can differ -- and it never replays the
                     stream a training run seeded with the same number started on. Refused before
                     anything is written when out of range; recorded in ``results["seed"]``.
    """
    store = resolve_store(store)
    store.assert_name_free("calibration", name)   # before the calibration set is simulated
    post, inferred_prior, force_prior = posterior.posterior, prior.prior, prior.force_prior
    # Resolved and refused before the calibration set is simulated: run_sbc only objects to zero draws
    # after all of it. cal_n_scales is REFUSED below 1 here, where gen_cal_data used to CLAMP it to 1:
    # it is t_scale's effective sample size, so a count nobody typed is a different
    # measurement, not a cheaper one. The resolved count is what the set is drawn over and what the
    # artifact records.
    n_cal_used = require_at_least("n_cal", SBC_N_CAL if n_cal is None else n_cal, 1)
    nps = require_at_least("num_posterior_samples", num_posterior_samples, 1)
    n_scales_used = require_at_least("cal_n_scales", CAL_N_SCALES if cal_n_scales is None else cal_n_scales, 1)
    seed_used = None if seed is None else require_seed(seed)
    assert_prior_used_matches_posterior(post, inferred_prior, "SBC/TARP calibration")
    with store.create("calibration", cfg, name=name, note=note) as w:
        device = cfg.hw.device
        dtype = cfg.hw.dtype
        # Everything that draws runs in ONE block: the set, the rank test's posterior draws and its
        # reference sample, the coverage test's draws and the informativeness estimate. With a seed it
        # is the calibration's own stream, so on one device the same seed gives the same set AND the
        # same verdict (bit for bit on the CPU, not bitwise on a CUDA card, where a verdict at its
        # threshold can differ); with none it is a no-op and the draws run on in the caller's streams.
        with (contextlib.nullcontext() if seed_used is None
              else seeded(calibration_seed(seed_used), cfg.hw.device)):
            # The draw is three helpers so that core.diagnostics.sbc_repeats runs through the same code --
            # the rotation wrap, the basis check, the truncation wrap and the reference sample's t_scale
            # mirror are the calibrate-on-the-region rule, and a second copy of them is how a repeat-SBC
            # run silently inverts it.
            val_latent_prior, T, truncation = _calibration_prior(cfg, posterior, prior)
            # chi_k_fixed stays None here: validate_calibration's SBC is the POOLED one, over the same
            # mixture of probe counts training saw. Stratifying by count is `python -m core sbc`'s
            # --chi-k-fixed (core.diagnostics.sbc_repeats), run per stratum -- a pooled SBC over a mixture
            # of counts can be flat while each count is miscalibrated in compensating directions.
            x_cal, theta_star = _draw_calibration_set(cfg, val_latent_prior, T, force_prior,
                                                      n_cal=n_cal_used, cal_n_scales=n_scales_used,
                                                      chi_k_fixed=None)
            x_cal_dev = x_cal.to(device)
            theta_star_dev = theta_star.to(device)

            # --- SBC (Talts 2018, marginals) via sbi.diagnostics ---
            ranks, dap_samples = run_sbc(
                thetas=theta_star_dev, xs=x_cal_dev, posterior=post,
                num_posterior_samples=nps, reduce_fns="marginals",
                use_batched_sampling=True, show_progress_bar=True,
            )
            prior_samples = _sbc_reference_sample(cfg, val_latent_prior, T, truncation, inferred_prior,
                                                  theta_star)
            sbc_stats = check_sbc(
                ranks=ranks.cpu(), prior_samples=prior_samples, dap_samples=dap_samples.cpu(),
                num_posterior_samples=nps,
            )
            log.info("SBC uniformity checks:")
            # Report labels: an assumed input stays in the table and is marked, with its unit.
            for j, label in enumerate(cfg.report_labels):
                log.info(f"  {label}: KS p={sbc_stats['ks_pvals'][j]:.3f}  "
                         f"c2st_ranks={sbc_stats['c2st_ranks'][j]:.3f}  "
                         f"c2st_dap={sbc_stats['c2st_dap'][j]:.3f}")
            if truncation is not None:
                _acc = val_latent_prior.acceptance_rate
                _rec = val_latent_prior.recorded_containment
                log.info(f"[tsnpe] kept fraction: the region accepted {_acc:.3%} of prior draws at the rejection "
                         f"sampler (P(A), before the per-batch t_scale override, which re-opens any t_scale-loaded "
                         f"direction); {'' if _rec is None else f'{_rec:.3%} of the recorded calibration targets lie inside it after the override. '}"
                         f"The JOINT KL in the informativeness block below is measured against the "
                         f"FULL prior, so for this truncated posterior it is inflated by -log P(A) = "
                         f"{-math.log(max(_acc, 1e-300)):.2f} nats; its per-parameter entropy reductions are "
                         f"against the full prior too, each by its own offset.")

            # Both SBC figures are grids of small panels, so give each ROW enough height for its own x-label --
            # at the previous 2.75 in/row the per-panel "posterior rank <param>" label was clipped by the row
            # beneath it -- and add explicit vertical spacing rather than relying on tight_layout alone.
            n_sbc_rows = math.ceil(len(cfg.inferred_labels) / 4)
            # sbc_rank_plot's own default is num_sbc_runs // 20 (Talts et al.'s recommendation) -- 0 for a
            # calibration set smaller than 20 (a tiny test run), which numpy/matplotlib then refuse outright.
            # Passed explicitly so it floors at 1 and is otherwise IDENTICAL to sbi's default at any
            # n_cal >= 20 (every real run: SBC_N_CAL defaults to 2000).
            num_bins = max(1, n_cal_used // 20)
            f_cdf, _ = sbc_rank_plot(ranks=ranks, num_posterior_samples=nps, plot_type="cdf", num_bins=num_bins,
                                     parameter_labels=cfg.report_labels, figsize=(16, 3.4 * n_sbc_rows))
            f_cdf.subplots_adjust(hspace=0.75, wspace=0.3)
            _thin_ticks(f_cdf, max_ticks=4, rotation=0)
            f_hist, _ = sbc_rank_plot(ranks=ranks, num_posterior_samples=nps, plot_type="hist", num_bins=num_bins,
                                      parameter_labels=cfg.report_labels, figsize=(16, 3.4 * n_sbc_rows))
            f_hist.subplots_adjust(hspace=0.75, wspace=0.3)
            _thin_ticks(f_hist, max_ticks=4, rotation=0)
            sink = w.fig_sink(fig_sink)
            sink("SBC ranks (CDF)", f_cdf)
            sink("SBC ranks (histogram)", f_hist)

            # --- Expected coverage (TARP, Lemos 2023) via sbi.diagnostics ---
            # The bin count is fixed (config.TARP_NUM_BINS): the KS p-value's strictness grows with the
            # number of bins, and the verdict's threshold must mean the same at every n_cal. Since sbi
            # 0.26 the reference points are scaled to the calibration set's parameter range like the
            # samples and the truths, so no parameter dominates by the size of its raw values, and ATC
            # is the signed area over the upper half of the coverage grid -- the old sum times the grid
            # spacing, at most a thirtieth of it at 30 bins -- hence 3 significant figures rather than
            # 3 decimals.
            ecp, alpha_grid = run_tarp(
                thetas=theta_star_dev, xs=x_cal_dev, posterior=post,
                num_posterior_samples=nps, num_bins=TARP_NUM_BINS, use_batched_sampling=True,
                z_score_theta=True, show_progress_bar=True,
            )
            atc, tarp_kspval = check_tarp(ecp.cpu(), alpha_grid.cpu())
            log.info(f"TARP: ATC={atc:.3g}  KS p={tarp_kspval:.3f}")
            plot_tarp(ecp.cpu(), alpha_grid.cpu(),
                      title=f"TARP (ATC={atc:.3g}, KS p={tarp_kspval:.3f})")
            sink("TARP coverage", plt.gcf())

            # --- Informativeness --------------------------------------------------------------------------
            # Everything above measures CALIBRATION, and a posterior that simply returns the prior passes all
            # of it. This is the scalar that says whether the run learned anything, on the calibration set
            # just simulated, so it costs nothing extra. Reported alongside rather than instead: a run wants
            # both numbers, and the pair is what distinguishes "honest and useful" from "honest and vacuous".
            try:
                info = analysis.informativeness(
                    post, theta_star_dev, x_cal_dev, inferred_prior,
                    param_names=list(cfg.params_dict) + list(cfg.rescale_params))
                log.info(analysis.describe_informativeness(info, assumed=cfg.assumed_params))
            except Exception as _e:                      # noqa: BLE001 -- a diagnostic must never lose a multi-day run's other results
                # A diagnostic must never be the thing that loses a multi-day run's other results. The
                # sample-based decomposition in particular reaches into the posterior's transform stack.
                warnings.warn(f"informativeness could not be computed ({type(_e).__name__}: {_e}); the "
                              f"calibration results above are unaffected.", stacklevel=2,
                              skip_file_prefixes=RUN_BOUNDARY_FILES)
                info = None

        file_manager.atomic_savez(w.payload("ranks.npz"), {
            "ranks": ranks.detach().cpu().numpy(), "theta_star": theta_star.detach().cpu().numpy(),
            "ecp": ecp.detach().cpu().numpy(), "alpha_grid": alpha_grid.detach().cpu().numpy()})
        keys = list(cfg.params_dict) + list(cfg.rescale_params)
        verdict = calibration_verdict(sbc_stats["ks_pvals"], keys, cfg.assumed_params, tarp_kspval)
        results = {
            "sbc": {"per_param": [{"name": k, "ks_p": _num(sbc_stats["ks_pvals"][j]),
                                   "c2st_ranks": _num(sbc_stats["c2st_ranks"][j]),
                                   "c2st_dap": _num(sbc_stats["c2st_dap"][j])} for j, k in enumerate(keys)]},
            "tarp": {"atc": _num(atc), "ks_p": _num(tarp_kspval), "num_bins": TARP_NUM_BINS},
            "informativeness": None if info is None else {
                "total_nats": _num(info["total_nats"]), "sem_nats": _num(info["sem_nats"]),
                "per_param": None if info["per_param"] is None else [_num(v) for v in info["per_param"]],
                "per_direction": None if info["per_direction"] is None else [_num(v) for v in info["per_direction"]],
                "n_used": int(info["n_used"]), "n_dropped": int(info["n_dropped"]),
                "description": analysis.describe_informativeness(info, assumed=cfg.assumed_params)},
            "kept_fraction": None if truncation is None else {
                "acceptance": _num(val_latent_prior.acceptance_rate),
                "containment": _num(val_latent_prior.recorded_containment)},
            "n_cal": int(n_cal_used), "cal_n_scales": n_scales_used,
            "num_posterior_samples": nps,
            "verdict": verdict, "seed": seed_used,
            # The acceptances the posterior was loaded under, as an inference records them, so a
            # calibration of a narrowed posterior is marked as one.
            "accepted": list(getattr(posterior, "accepted", None) or []),
        }
        # The stage's LAST record, so the window's log ends on the verdict.
        log.info(_verdict_message(verdict, seed_used, n_scales_used, n_cal_used))
        _write_results_json(w.payload("results.json"), results)
        w.parents = {"posterior": posterior.id, "prior": prior.id}
        w.fingerprints["gmm"] = prior.fingerprint
        w.config.update({"n_cal": int(n_cal_used), "cal_n_scales": results["cal_n_scales"], "num_posterior_samples": nps})
        w.body = {"results": results}
    return store.load_calibration(w.id)


def _write_results_json(path, payload: dict) -> None:
    """The human-readable copy of a calibration/inference body, written ATOMICALLY.

    Through file_manager's one mechanism like every other write in the store: a plain write_text can
    leave a truncated file if the process dies mid-write, and the writer would then hash that
    truncation into the manifest as the payload's sha256 -- an artifact that is permanently,
    verifiably inconsistent with itself.
    """
    text = json.dumps(payload, indent=2, allow_nan=False).encode("utf-8")
    file_manager._atomic_write(path, lambda fh: fh.write(text))


def _num(x):
    """A finite float, or None -- manifests refuse NaN/inf and a diagnostic may legitimately produce one."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _posterior_summary(samples: torch.Tensor, keys: list[str], assumed: Sequence[str]) -> list[dict]:
    """An inference's ``posterior_summary``: per parameter, in ``keys`` order, the 5 %, 50 % and 95 %
    quantiles of ``samples`` (float64 on the CPU, each through ``_num``) and whether the parameter is
    an assumed input (``SimConfig.assumed_params``).

    :param samples: (n, P) posterior draws, columns in ``keys`` order.
    :param keys: the P parameter keys, ``list(params_dict) + list(rescale_params)``.
    :param assumed: the keys reported as assumed inputs.
    """
    q = torch.quantile(samples.detach().cpu().to(torch.float64),
                       torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64), dim=0)
    return [{"name": k, "q05": _num(q[0, i]), "median": _num(q[1, i]), "q95": _num(q[2, i]),
             "assumed": k in assumed}
            for i, k in enumerate(keys)]


def _describe_posterior_summary(entries: list[dict]) -> str:
    """The text of one ``posterior_summary``, for the inference's log: a head line, then one row per
    entry named by its key, with "(assumed input, K)" after an assumed parameter's name (temperature,
    the only one, is in kelvin). A quantile ``_num`` turned into None prints "-"."""
    def fmt(v):
        return "-" if v is None else f"{v:.4g}"
    names = [e["name"] + (" (assumed input, K)" if e["assumed"] else "") for e in entries]
    width = max((len(n) for n in names), default=0)
    rows = [f"  {n:<{width}s}  {fmt(e['q05'])} / {fmt(e['median'])} / {fmt(e['q95'])}"
            for n, e in zip(names, entries)]
    return "\n".join(["[infer] posterior summary (5 % / median / 95 %):", *rows])


# ── Step 4b: Inference visualization (requires a chosen observation) ─────────
@public_entry
def infer_and_visualize(cfg: SimConfig, posterior: LoadedPosterior, observation: LoadedObservation,
                        *, name: str = "", note: str = "", fig_sink=None, store=None, accept=None,
                        n_samples: int = 1000) -> LoadedInference:
    """
    Observation-dependent posterior plots for a chosen observation (a simulated ground-truth cell or
    experimental data): corner plot, posterior-predictive check (PPC), and the eye test. WRITES an
    inference artifact (samples.pt, results.json, every figure) inside ``store.create``, so a failure
    partway through leaves no half-artifact, naming the posterior and observation as parents.

    :param posterior / observation: the wrappers; the observation's context (T_obs, n_obs, the drive,
                     a simulated cell's truth) is put back on cfg by observation.install, so this runs
                     in a fresh session too. show_truth = the observation is a simulated cell.
    :param accept: Accept(other_observation=True) lets a NON-AMORTIZED posterior run on an observation
                     other than its region's. The artifact's ``results["accepted"]`` holds the
                     acceptances the posterior was loaded under (``posterior.accepted``) plus this
                     inference's own ``other_observation`` use.
    :param n_samples: posterior draws for the corner, the PPC and the summary (1000 = the historical
                     constant).
    :param fig_sink: Optional (title, fig) -> None display callback (a GUI embeds the figures). Every
                     front end passes one; a stage given None closes what it draws, after the
                     artifact's writer has saved the PNG.
    """
    from .artifacts import Accept
    store = resolve_store(store)
    store.assert_name_free("inference", name)     # before the PPC's simulations
    _refuse_no_samples(n_samples)
    accept = accept or Accept()
    post = posterior.posterior
    # NOT installed yet: both refusals below come first. show_truth reads the MANIFEST, so it does not
    # need the install either.
    show_truth = observation.manifest.body["source"]["kind"] == "simulated"
    p_body = posterior.manifest.body
    if observation.mode != p_body["mode"] or observation.width != int(p_body["conditioning"]["width"]):
        raise Refusal(
            f"Observation '{observation.name or observation.id}' is {observation.mode} / {observation.width} wide, "
            f"but posterior '{posterior.name or posterior.id}' conditions on {p_body['mode']} / "
            f"{p_body['conditioning']['width']}. They do not describe the same measurement.",
            field="observation")
    # THE NARROWED-MODEL RULE at the one place every inference passes through -- a REFUSAL now, not a
    # warning: outside its region a truncated flow extrapolates confidently.
    # Accept(other_observation=True) is the recorded exception (a simulated cell re-drawn with new
    # noise is the legitimate case).
    _want, used = post.x_obs_digest, False
    if _want is not None and observation.digest != _want:
        _msg = _another_observation_text(_want, observation.digest)
        if not accept.other_observation:
            raise Refusal(_msg + _ANOTHER_OBSERVATION_FIX, field="accept_other_observation")
        # Said ONCE, as the warning, with the sentence the operator reads in the pane.
        # A PreflightWarning for the same reason as build_posterior's GROUND TRUTH judgement: the same
        # posterior on the same foreign observation twice in one session must be told twice.
        warnings.warn(_msg + " Running anyway (accepted).", PreflightWarning, stacklevel=2,
                      skip_file_prefixes=RUN_BOUNDARY_FILES)
        used = True
    # The record: the acceptances the posterior was loaded under, plus this inference's own use of
    # other_observation. So an inference on a narrowed posterior's own observation is marked as one too.
    load = list(getattr(posterior, "accepted", None) or [])
    accepted = [a for a in ("truncated", "other_observation")
                if a in load or (a == "other_observation" and used)]
    # ONLY NOW: a refused inference must not leave the rejected observation's T_obs, probe frequencies
    # or ground truth on the session's cfg, where the next stage would silently run against them.
    observation.install(cfg)
    t, device, dtype, T_obs = cfg.t, cfg.hw.device, cfg.hw.dtype, cfg.T_obs
    inits = _observation_inits(cfg)
    # obs_stats stays on the CPU: it is a conditioning row, and statistics.conditioning_rows builds
    # every row on the CPU by contract -- the PPC below (analysis.posterior_predictive_check) and the
    # overlay ranking (overlay.rank_by_stats) compare it against sim_stats assembled there. Only the
    # flow's sample() needs it on the device, and it gets its own copy. Binding a device copy here put
    # a CUDA row against CPU rows in the PPC; no CPU suite can see that (the 2026-09-11 GPU gate did,
    # and tests/test_gpu_paths.py now pins it).
    obs_stats, obs_data, t_dim = observation.x_obs, observation.obs_data, observation.t_dim
    keys = list(cfg.params_dict) + list(cfg.rescale_params)
    with store.create("inference", cfg, name=name, note=note) as w:
        sink = w.fig_sink(fig_sink)
        samples = post.sample((int(n_samples),), x=obs_stats.to(device))
        # Corner plot
        # Size the corner by the PARAMETER COUNT: a 13x13 grid at pairplot's default is cramped enough that
        # tick labels overlap and axis titles clip. Thin the ticks for the same reason.
        n_p = len(cfg.inferred_labels)
        fig, ax = pairplot(
            samples.cpu().numpy(),
            points=(np.array([cfg.ground_truth]) if show_truth else None),
            labels=cfg.report_labels,
            figsize=(min(24, max(8, 1.35 * n_p)), min(24, max(8, 1.35 * n_p))),
        )
        _thin_ticks(fig)
        sink("Posterior corner", fig)

        # PPC - Option B: sort posterior samples by t_scale, process in mini-batches
        # Each bin shares one stride, from its smallest t_scale, and each sample keeps its own step (the
        # record clock's rows_clock); all samples share physical duration T_obs at dt_exp sampling
        # (matching the observation).
        nd_dim = len(cfg.params_dict)
        samples_nd = samples[:, :nd_dim]
        samples_rescale = samples[:, nd_dim:]
        # TIER 1 (a box that declares T instead of f_scale): substitute the DERIVED f_scale into T's column before anything
        # simulates. A no-op for a box that declares f_scale. `sim_rescale_idx` is what the force
        # builders and gen_chi_raw must then be given -- handed the INFERRED index, which names T and
        # no f_scale, each raises RuntimeError (core.forcing.require_simulator_index) before it
        # builds a drive or simulates anything.
        samples_rescale = derived.to_sim_rescale(samples_nd, samples_rescale, cfg.rescale_idx,
                                                *cfg.tier1_args)
        n_drawn = samples.shape[0]
        # Same for all samples. Prefer the length generate_observations actually resolved (post
        # cost-ceiling clip); fall back to the formula only on the experimental paths, which never call
        # generate_observations and take their length from the recording itself.
        N_points_obs = cfg.n_obs if cfg.n_obs is not None else int(cfg.T_obs / cfg.dt_exp)

        forcing_gt = torch.tensor([[val for val, _ in cfg.force_params_dict.values()]], dtype=dtype, device=device)
        forcing_gt_expanded = forcing_gt.expand(n_drawn, -1)  # (n_drawn, n_forcing); empty if no forcing
        n_vars = inits.shape[-1]
        n_force_ch = forcing.n_force_channels(cfg.model, cfg.forcing_idx, n_vars)

        (x_dim_sorted, x_spont_sorted, chi_block_sorted,
         inv_sort_idx) = ppc.simulate_ppc_bins(cfg, t, inits, samples_nd, samples_rescale,
                                               forcing_gt, N_points_obs, expected_forcing_dim(cfg),
                                               dtype, device)

        # Restore original sample order
        x_spont = x_spont_sorted[inv_sort_idx]
        # Layout [S | log(T) | forcing|chi] — must match the observation in generate_observations.
        if cfg.chi_mode:
            x_dim = x_spont                                 # PPC "sample trajectories" = passive spontaneous trace
            sim_stats = pipeline.gen_stats(x_spont, None, cfg.dt_exp, None, None, None,
                                           device=device, spontaneous_only=True)
            sim_stats = statistics.conditioning_rows(sim_stats, T_obs, chi_block_sorted[inv_sort_idx].cpu())
        elif cfg.has_forcing:
            x_dim = x_dim_sorted[inv_sort_idx]
            n_drive = x_dim.shape[0]
            sim_stats = pipeline.gen_stats(
                x_spont, x_dim, cfg.dt_exp,
                forcing_gt[:, cfg.forcing_idx["amp"]].expand(n_drive),
                forcing_gt[:, cfg.forcing_idx["freq"]].expand(n_drive),
                forcing_gt[:, cfg.forcing_idx["phase"]].expand(n_drive),
                device=device,
            )
            sim_stats = statistics.conditioning_rows(sim_stats, T_obs, forcing_gt_expanded.cpu())
        else:
            x_dim = x_spont                                 # the PPC "sample trajectories" are spontaneous
            sim_stats = pipeline.gen_stats(x_spont, None, cfg.dt_exp, None, None, None,
                                           device=device, spontaneous_only=True)
            sim_stats = statistics.conditioning_rows(sim_stats, T_obs)
        # Conditioning layout, so the zero-variance count can be split by origin rather than reported as
        # one number. See analysis.invalid_breakdown: most of a big "invalid" count is normally empty chi
        # probe slots, which is a fact about the run's K, not a defect.
        from .SBI.statistics import SUMMARY_WIDTH
        ppc_layout = {"input_dim": SUMMARY_WIDTH + 1,
                      "chi_k_pad": cfg.chi_k_pad if cfg.chi_mode else None,
                      "chi_elem_w": config.CHI_ELEM_W if cfg.chi_mode else None,
                      "chi_n_freqs": cfg.chi_n_freqs if cfg.chi_mode else None}
        results = analysis.posterior_predictive_check(obs_stats.squeeze(), sim_stats, layout=ppc_layout)
        _note = analysis.describe_invalid(results.get("invalid_breakdown"))
        if _note:
            # INFO, not warning: infer_and_visualize always passes a layout, so describe_invalid returns
            # a line on EVERY inference -- "0 zero-variance stats" included -- and it describes the
            # run's K and padding, not a defect (analysis.invalid_breakdown's own account).
            log.info(f"[ppc] {_note}")
        fig_ppc = visualizers.plot_ppc(
            results,
            ground_truth=(cfg.ground_truth if show_truth else None),
            param_names=cfg.report_labels,          # an assumed input's truth is marked as one
            n_samples=n_drawn,
        )
        sink("Posterior predictive check", fig_ppc)

        # Eye test: central-estimate trajectories (posterior mean & median) vs ground truth.
        # The MAP (argmax-log-prob sample) is a poor summary of a wide posterior, so instead we
        # simulate the trajectories of the posterior MEAN and MEDIAN parameter vectors. Averaging
        # the sample trajectories pointwise would destructively cancel the oscillation (samples
        # differ in freq/phase), so we simulate the central PARAMETERS and keep a coherent drive
        # response. Each central vector is simulated on the same physical grid as the observation
        # (T_obs at dt_exp), mirroring one row of the per-sample PPC path above.
        def _simulate_central_trajectory(theta_central: torch.Tensor) -> np.ndarray:
            """Forced-run trajectory of a single (nd + rescale) param vector, on the obs grid."""
            theta_central = theta_central.unsqueeze(0)                       # (1, n_inferred)
            central_nd = theta_central[:, :nd_dim]
            central_rescale = theta_central[:, nd_dim:]
            central_rescale = derived.to_sim_rescale(central_nd, central_rescale, cfg.rescale_idx,
                                                    *cfg.tier1_args)              # tier 1, as above
            t_scale_c = central_rescale[0, cfg.rescale_idx["t_scale"]].item()
            # its own record clock, as the observation's: the cell at its own t_scale, on the obs's frames
            clock_c = _clock.frame_clock(cfg.dt_exp, t_scale_c, N_points_obs, cfg.dt_nd_min, cfg.steady_idx,
                                         CHUNK_LEN)
            t_fine_c = clock_c.grid(dtype, device)
            if cfg.has_forcing and not cfg.chi_mode:
                force_c = pipeline.build_nondim_sin_force_tensor(
                    forcing_gt, None, central_rescale, cfg.forcing_idx, cfg.sim_rescale_idx,
                    t_dim=clock_c.drive_times(dtype, device))
            else:
                force_c = torch.zeros((1, n_force_ch, clock_c.n_fine), dtype=dtype, device=device)
            x_nd_c = pipeline.gen_obs(
                model=cfg.model, params=central_nd, t=t_fine_c, inits=inits,
                force=force_c, n_segs=clock_c.n_segments, steady_idx=clock_c.n_transient,
                state_dep_drift=cfg.state_dep_drift, var_idx=0, dtype=dtype, device=device, clock=clock_c,
            )[0, :, :]                                                       # (1, n_fine_c - steady_idx)
            x_nd_c_ds = clock_c.frames(x_nd_c)                               # (1, N_points_obs)
            x_scale_c = central_rescale[:, cfg.rescale_idx["x_scale"]].unsqueeze(1)
            x_offset_c = central_rescale[:, cfg.rescale_idx["x_offset"]].unsqueeze(1) if "x_offset" in cfg.rescale_idx else 0.0
            return (x_scale_c * x_nd_c_ds + x_offset_c)[0].cpu().numpy()     # (N_points_obs,)

        with torch.no_grad():
            x_mean = _simulate_central_trajectory(samples.mean(dim=0))
            x_median = _simulate_central_trajectory(samples.median(dim=0).values)

        # ── Posterior-overlay figures ────────────────────────────────────────────────────────────────
        # Phase is set by the noise realisation, not by theta, so a draw can never match the observation
        # pointwise; these figures either align that away explicitly or avoid depending on it. See
        # core/SBI/overlay.py.
        _emit_overlay_figures(cfg, obs_data, x_dim, sim_stats, obs_stats, samples, show_truth, sink)

        t_plot = t_dim.squeeze(0).cpu().numpy()
        fig = visualizers.plot_posterior_vs_truth(
            t=t_plot,
            x_true=obs_data[0, :].cpu().numpy(),
            x_mean=x_mean,
            x_median=x_median,
            x_samples=x_dim.cpu().numpy(),
            n_show=10,
            xlabel=labels.axis_label("t", "s"),
            ylabel=labels.axis_label("x", cfg.length_unit),
        )
        sink("Eye test", fig)

        file_manager.atomic_torch_save(samples.detach().cpu(), w.payload("samples.pt"))
        summary = _posterior_summary(samples, keys, cfg.assumed_params)
        log.info(_describe_posterior_summary(summary))
        out = {
            "ppc": {"mean_abs_z": _num(results["mean_abs_z"]), "max_abs_z": _num(results["max_abs_z"]),
                    "coverage_90": _num(results["coverage_90"]), "num_outside": int(results["num_outside"]),
                    "num_invalid": int(results["num_invalid"]),
                    "invalid_breakdown": results.get("invalid_breakdown"), "note": _note or ""},
            # A LIST of records, not a dict keyed by name: manifest JSON sorts keys, so a dict would lose
            # the parameter order (the same rule as sbc.per_param).
            "posterior_summary": summary,
            # _num like every other float in this body: the manifest refuses a non-finite number, and
            # a cell file is hand-edited -- a bare float() would make the WRITE the place that fails.
            "ground_truth": {k: _num(v) for k, v in zip(keys, cfg.ground_truth)} if show_truth else None,
            "n_samples": int(n_drawn), "accepted": accepted,
        }
        _write_results_json(w.payload("results.json"), out)
        w.parents = {"posterior": posterior.id, "observation": observation.id}
        w.fingerprints["x_obs"] = observation.digest
        w.config.update({"n_samples": int(n_drawn)})
        w.body = {"results": out}
    return store.load_inference(w.id)


def _build_latent_prior_for_validation(cfg, inferred_prior):
    """Mirror of the latent-prior construction in build_posterior, for gen_cal_data in validate."""
    nd_prior_physical = inferred_prior.distributions[0]
    if not isinstance(nd_prior_physical, torch.distributions.TransformedDistribution):
        raise Refusal(
            "Loaded ND prior is not a TransformedDistribution — it was saved with the pre-reparameterization "
            "pipeline. Regenerate the prior with the current `gen_prior` before running validate.",
            field="prior")
    latent_nd = nd_prior_physical.base_dist
    T_rescale = build_rescale_bijection(cfg)
    latent_rescale = torch.distributions.TransformedDistribution(inferred_prior.distributions[1],
                                                                 kept_inverse(T_rescale))
    return ProductPrior(
        distributions=[latent_nd, latent_rescale],
        dims=[len(cfg.params_dict), len(cfg.rescale_params)],
    )


# ── The compositions: ONE flow, two front ends ──────────────────────────────
# Defined HERE, in the module the stages live in, so that generate_observations, infer_and_visualize
# and cli.* resolve through the module globals at CALL time -- which is what the suites patch
# (tests/_fixtures.py, tests/test_nav_and_gating.py, tests/test_user_sbi.py). A re-export from another
# module would be a second binding and every one of those patches would miss it.
def _refuse_no_samples(n_samples) -> None:
    """Zero posterior draws, refused before the observation is simulated or written: otherwise the
    inference fails at samples.median after the spend, leaving an observation nothing names. None is
    "not given" (infer_and_visualize's own default applies), never a blank to refuse."""
    if n_samples is not None:
        require_at_least("n_samples", n_samples, 1)


def _t_obs_outside_training(T_obs_s: float) -> "str | None":
    """The observation length against the range training drew T from, as the judgement's sentence, or
    None inside it. A judgement, so the compositions WARN with it (a PreflightWarning) and never
    refuse. One wording for both paths: once only the simulated path said it, though a bench recording
    outside the range extrapolates exactly as a simulated cell does. Returns the sentence rather than
    warning, so _preflight_warn's stacklevel is unchanged."""
    if T_obs_s < T_MIN_EXP_S:
        return (f"T_obs={T_obs_s:.2f}s is below the training range minimum T_MIN_EXP_S="
                f"{T_MIN_EXP_S:.2f}s; the posterior may extrapolate poorly.")
    if T_obs_s > T_MAX_EXP_S:
        return (f"T_obs={T_obs_s:.2f}s exceeds the training range maximum T_MAX_EXP_S="
                f"{T_MAX_EXP_S:.2f}s; the posterior may extrapolate poorly.")
    return None


def _refuse_a_taken_observation_name(store, name: str) -> None:
    """Refuse the name of the observation an inference makes as the store refuses a bad or a taken name, but with the
    observation's name as the field: the inference's own name is ``name``, and a front end must point at the right
    one. A blank name is free. Both compositions call it right after the inference's own name, before anything is
    read, simulated or written, so a name taken before the run costs nothing."""
    try:
        store.assert_name_free("observation", name)
    except Refusal as exc:
        raise Refusal(str(exc), field="observation_name") from None


@contextlib.contextmanager
def _under_the_observations_name():
    """The observation stage an inference composes, its refusal of a bad or taken name said under the observation's
    own name: the store refuses at the observation's write a name another record took while the observation was
    made, under the name's field, and a front end must point at the observation's name, not the inference's."""
    try:
        yield
    except Refusal as exc:
        if exc.field != "name":
            raise
        raise Refusal(str(exc), field="observation_name") from None


@public_entry
def simulated_inference(cfg: SimConfig, posterior: LoadedPosterior, T_obs_s: float, *,
                        cell=None, gt_values=None, prior: "LoadedPrior | None" = None,
                        accept=None, n_samples: int | None = None,
                        name: str = "", note: str = "", observation_name: str = "", fig_sink=None, store=None,
                        if_name_taken: str = "refuse"):
    """Simulate a ground-truth observation for a cell and infer on it: the whole simulated path.

    Every check that used to live in one front end only lives here now, and every one of them runs
    BEFORE the simulation -- so a refusal costs nothing and leaves no orphan observation behind.

    :param cell: the cell file to take the truth from. Give EXACTLY one of ``cell`` and ``gt_values``.
    :param gt_values: hand-entered values in parse_values_file's ``(inits, params, rescale, forcing)``
                      shape, validated against the bounds exactly as a file's are.
    :param prior: the LoadedPrior the posterior was trained with. When given, the truth is checked
                      against the distribution the network actually saw; omitted, the check is skipped
                      silently (a stand-in prior cannot answer the question).
    :param accept: an ``artifacts.Accept``. ``other_observation=True`` is REQUIRED for a NON-AMORTIZED
                      posterior: a cell simulated now draws new noise, so it can never be the
                      observation that posterior's region was drawn around.
    :param n_samples: posterior draws; None leaves infer_and_visualize's own default, so that number
                      stays written down in exactly one place.
    :param observation_name: names the observation this inference makes; it is checked before anything is
                      spent, right after the inference's own ``name``, and handed to the observation stage as
                      its ``name``. Blank leaves the observation unnamed; the observation keeps no note.
    :param if_name_taken: the observation's (``generate_observations``'s own), handed on only when it
                      is given, and checked here before anything is simulated. The inference's own name
                      is checked again once the observation is written, and refused there as before.
    :return: ``(observation, inference)`` -- the payload shape the Inference step unpacks.
    """
    from .artifacts import Accept
    store = resolve_store(store)
    # THE PRE-SPEND BLOCK, in the order the "refused before any spend" pins rely on: the numeric
    # knobs, then the two names (the inference's, then its observation's), then the files -- all
    # before the cell is parsed, its truth injected or anything simulated.
    _refuse_no_samples(n_samples)
    # A blank or zero length used to pass here, simulate, write the observation and then die in
    # math.log(0.0) inside the conditioning row: after the spend, with an orphan left behind.
    T_obs_s = require_positive("t_obs", T_obs_s)
    # Before the simulation, not inside infer_and_visualize: that check used to run after the
    # observation had been simulated AND written, so a taken name cost a simulation and left an
    # observation artifact nothing would ever name.
    store.assert_name_free("inference", name)
    _refuse_a_taken_observation_name(store, observation_name)
    check_if_name_taken(if_name_taken)
    if (cell is None) == (gt_values is None):
        raise Refusal("simulated_inference takes exactly one of cell= (a cell file) and gt_values= "
                      "(hand-entered values in parse_values_file's shape).")
    if cell is not None:
        # The file, last: a missing cell surfaced as file_manager's bare FileNotFoundError from inside the
        # parse. _read_lines keeps that raise for a race; this is the refusal.
        require_file("cell", cell, "cell")
    accept = accept or Accept()
    # THE NARROWED-MODEL RULE, hoisted ahead of the spend. x_obs_digest, truncation and
    # amortized=False are written together by build_posterior and never set independently, so this
    # predicate, the Inference step's question and the store's load refusal all pick out the same
    # posteriors.
    if posterior.posterior.x_obs_digest is not None and not accept.other_observation:
        raise Refusal(
            f"[tsnpe] this posterior is NOT AMORTIZED: it was trained on a prior restricted to a region "
            f"drawn around the observation with digest {posterior.posterior.x_obs_digest}. A cell "
            f"simulated now draws NEW noise, so it can never be that observation. Use an amortized "
            f"posterior. To run anyway, pass Accept(other_observation=True); the inference will "
            f"record it.", field="accept_other_observation")
    ignored = (cli.load_and_validate_gt(cfg, cell) if cell is not None
               else cfg.inject_ground_truth(*gt_values))
    if gt_values is not None:
        # inject_ground_truth never touches cfg.sources, so without this the provenance of a
        # hand-entered truth would name -- and content-hash -- whatever cell was loaded before it.
        cfg.sources.pop("cell", None)
    if ignored:
        _preflight_warn(f"the bounds file does not declare {', '.join(ignored)}; those cell values were "
                        f"ignored (the bounds file defines the inferred set)")
    cfg.T_obs = T_obs_s * cfg.get_unit_conversion_factor("s")
    _outside = _t_obs_outside_training(T_obs_s)
    if _outside:
        _preflight_warn(_outside)
    if prior is not None:
        # Bounds-checking cannot answer this: the ND prior is a stability-SCREENED GMM, so a value can
        # sit inside the box and in a corner the training data never visited.
        for msg in check_observation_in_distribution(cfg, prior.prior, prior.force_prior):
            _preflight_warn(msg)
    region = posterior.posterior.truncation
    if region is not None:
        # Reachable only past an ACCEPTED refusal above. check_observation_in_distribution samples the
        # FULL base prior, while a non-amortized flow was trained on that prior restricted to this box:
        # being in-distribution there says nothing about being inside the region.
        for msg in _truth_outside_region(posterior.posterior.T, region, cfg.ground_truth_tensor):
            _preflight_warn("this truth lies outside the region the NON-AMORTIZED posterior was trained "
                            "on; the flow extrapolates there: " + msg)
    # The choice for a taken name is the observation's alone, handed on only when it is given, so the
    # observation stage's own default stays the one place it is written down.
    taken = {} if if_name_taken == "refuse" else {"if_name_taken": if_name_taken}
    with _under_the_observations_name():
        obs = generate_observations(cfg, name=observation_name, fig_sink=fig_sink, store=store, **taken)
    inf = infer_and_visualize(cfg, posterior, obs, name=name, note=note, fig_sink=fig_sink, store=store,
                              accept=accept,
                              **({"n_samples": n_samples} if n_samples is not None else {}))
    return obs, inf


@public_entry
def experimental_inference(cfg: SimConfig, posterior: LoadedPosterior, rec: "RecordingSet", *,
                           accept=None, n_samples: int | None = None,
                           name: str = "", note: str = "", observation_name: str = "", fig_sink=None, store=None,
                           if_name_taken: str = "refuse"):
    """Any bench recording set (passive, driven, chi) -> the observation artifact -> the inference.

    Its own checks are the inputs' alone, before any compute: the sample count, the observation length
    (a Refusal at or below 0; outside the training range the same PreflightWarning the simulated path
    gives) and the two names, the inference's and then its observation's: ``observation_name`` names the
    observation this inference makes, and is handed to the observation stage as its ``name``, as in
    ``simulated_inference``. The recordings are checked by build_experiment_observation's file
    loop and the drive by the builder, so ``rec`` is forwarded unchecked. A recording carries no truth,
    so there is nothing to compare against the training distribution. And rebuilding the same
    recordings reproduces a region's digest, which is the LEGITIMATE match -- so the non-amortized
    rule is judged on what the recordings build: by the observation stage, once they are built and
    before their observation is written (its ``drawn_around``), and again by infer_and_visualize.
    ``if_name_taken`` is the observation's, as in ``simulated_inference``.
    """
    from .artifacts import Accept
    store = resolve_store(store)
    # The pre-spend block, in the simulated path's order: the numeric knobs, then the two names.
    _refuse_no_samples(n_samples)
    T_obs_s = require_positive("t_obs", rec.T_obs_s)
    store.assert_name_free("inference", name)   # with the recordings' own file checks, before any compute
    _refuse_a_taken_observation_name(store, observation_name)
    check_if_name_taken(if_name_taken)
    _outside = _t_obs_outside_training(T_obs_s)
    if _outside:
        _preflight_warn(_outside)
    taken = {} if if_name_taken == "refuse" else {"if_name_taken": if_name_taken}
    # A narrowed posterior refuses any observation but the one its region was drawn around, unless told to accept
    # another: handed on only then, so that every other call reaches the observation stage as it always did.
    _want = posterior.posterior.x_obs_digest
    if _want is not None and not (accept or Accept()).other_observation:
        taken["drawn_around"] = _want
    with _under_the_observations_name():
        obs = build_experiment_observation(cfg, rec, name=observation_name, fig_sink=fig_sink, store=store,
                                           **taken)
    inf = infer_and_visualize(cfg, posterior, obs, name=name, note=note, fig_sink=fig_sink, store=store,
                              accept=accept,
                              **({"n_samples": n_samples} if n_samples is not None else {}))
    return obs, inf


@public_entry
def tsnpe_round(cfg: SimConfig, posterior: LoadedPosterior, prior: LoadedPrior,
                observation: LoadedObservation, *,
                n_directions: int | None = None, level: float | None = None,
                num_runs: int | None = None, run_size_cap: int | None = None,
                hidden_features: int | None = None, num_transforms: int | None = None,
                learning_rate: float | None = None, stop_after_epochs: int | None = None,
                max_num_epochs: int | None = None, checkpoint_every: int | None = None,
                resume: str = "auto", new_run: bool = False, save_fit: bool | None = None,
                resume_fit: str | None = None, if_name_taken: str = "refuse",
                name: str = "", note: str = "", fig_sink=None, store=None) -> LoadedPosterior:
    """One TSNPE round: the region drawn from ``posterior`` around ``observation``, then the PRIOR
    RESTRICTED to it, simulated and retrained.

    ⚠ THE PROPOSAL IS THE TRUNCATED PRIOR, NEVER THE POSTERIOR. Nothing here reimplements that rule:
    the region travels as ``truncation=``, and build_posterior is what wraps the latent prior in a
    TruncatedLatentPrior. This function only carries a front end's choices into the stages, and refuses
    before any of them is spent.

    ⚠ NO FISHER KNOBS, BY DESIGN. With a region, build_posterior reuses the region's own V and never
    reaches the Fisher at all: the box is measured in the parent's basis and is meaningless in any
    other (the region-carries-its-basis rule).

    :param posterior: the parent LoadedPosterior the region is drawn from.
    :param prior: the parent's own base prior. The region records that prior's GMM fingerprint and
                      build_posterior refuses any other -- a box measured on one prior selects a slab
                      of another that nobody measured.
    :param observation: the LoadedObservation the region is drawn around. Its context is installed on
                      ``cfg`` before training, so the round's ground-truth check reads THIS
                      observation's truth, or none for a bench recording.
    :param n_directions / level: how many of the best-constrained directions to truncate, and the
                      per-direction interval; None = ``truncate.DEFAULT_N_DIRECTIONS`` / ``DEFAULT_HPD``.
    :param resume / new_run: the cache policy and the consent to start a new cache beside a near miss,
                      forwarded to build_posterior always.
    :param save_fit: whether the round's fit is saved as it goes (build_posterior's own); forwarded only
                      when given, like the budget and the flow settings.
    :param resume_fit: the id of a kept narrowing round's training to resume (build_posterior's own),
                      forwarded only when given. It resumes in the region it was trained in, read from its
                      record and never drawn again, so ``n_directions`` and ``level`` are refused beside it.
    :param if_name_taken: build_posterior's own, checked here before the region is drawn and forwarded
                      only when it is not the default, like the knobs.
    :return: the LoadedPosterior build_posterior wrote and read back. It carries its own region and
                      observation digest, so nothing here has to return them separately.
    """
    store = resolve_store(store)
    store.assert_name_free("posterior", name)      # before the region draw and before days of training
    check_if_name_taken(if_name_taken)
    kept = None
    if resume_fit is not None:
        # A kept round's region is the one its rows were drawn in: read from the record, never redrawn.
        kept = fit_state.kept_fit(store, resume_fit)
        if n_directions is not None or level is not None:
            # Under the setting given, which is the one to leave out: the kept training is named already.
            raise Refusal("A kept narrowing round resumes in the region it was trained in; the number of "
                          "directions and the HPD level are not given again.",
                          field="n_directions" if n_directions is not None else "hpd_level")
        if kept.region is None:
            raise Refusal(f"The kept training {kept.id} is not a narrowing round's.", field="resume_fit")
    # region_from_posterior CLAMPS both ends silently (max(1, min(n, p))). Clamping a 0 up to 1 hides a
    # miskeyed setting; clamping down to P truncates EVERY direction, including the flat ones the
    # eigenbasis rule leaves at full width. Both are refusals here instead, with the default in the
    # sentence; the width's is built here because only the stage knows the width (the Narrowing round
    # step checks the count against the model's parameters at the press, not against the posterior's
    # latent width). A resumed round draws nothing, so neither is
    # checked for it: its region is the kept one.
    if kept is None:
        n = require_at_least("n_directions",
                             truncate.DEFAULT_N_DIRECTIONS if n_directions is None else n_directions, 1)
        P = len(cfg.params_dict) + len(cfg.rescale_params)
        if n > P:
            raise Refusal(f"The number of directions to truncate must be at most {P}, this posterior's "
                          f"latent width; got {n} (default {truncate.DEFAULT_N_DIRECTIONS}). Truncating every "
                          f"direction deletes support along the flat ones too.", field="n_directions")
        q = require_between("hpd_level", truncate.DEFAULT_HPD if level is None else level, 0.0, 1.0,
                            open_lo=True, open_hi=True)
        if q < truncate.DEFAULT_HPD - 0.009:           # i.e. below 0.99
            # A judgement, so it warns rather than refuses -- but deleted support is a ONE-WAY ratchet,
            # and a region that is too TIGHT is the expensive mistake, not the cheap one.
            _preflight_warn(f"HPD {q:g} is tighter than the recommended {truncate.DEFAULT_HPD:g}. "
                            f"Truncation permanently deletes prior support; no later round can recover it.")
    # A NARROWED PARENT AROUND ANOTHER OBSERVATION IS REFUSED, WITH NO ESCAPE HATCH. A non-amortized
    # parent is valid only near its own observation, so a region drawn from it around another one is
    # drawn where the flow extrapolates rather than where it was trained. Reachable today by loading a
    # round's posterior and then picking another observation; build_truncation_region checks the
    # observation's digest against itself, not against the parent. It names the observation: the one
    # pick that answers it is the parent's own observation.
    parent_digest = posterior.posterior.x_obs_digest
    if parent_digest is not None and parent_digest != observation.digest:
        raise Refusal(
            f"[tsnpe] the parent posterior is itself NON-AMORTIZED: it is valid only near the "
            f"observation with digest {parent_digest}, and the observation supplied "
            f"('{observation.name or observation.id}') has digest {observation.digest}. A region drawn "
            f"from it around another observation would be drawn where the flow extrapolates. There is "
            f"no override: draw the round around the parent's own observation, or start from an "
            f"amortized posterior.", field="observation")
    # THIS observation's context, and only this one's: a simulated observation puts back its own truth,
    # an experimental one clears whatever an earlier inference left behind. Training reads nothing
    # install sets -- the simulation identity holds no T_obs, n_obs or chi_n_freqs.
    observation.install(cfg)
    # t_scale_idx: a direction that loads on t_scale is not truncated -- the per-batch t_scale override
    # would turn its box into a reweighting -- and the region records which ones were skipped.
    t_scale_idx = len(cfg.params_dict) + cfg.rescale_idx["t_scale"]
    if kept is not None:
        from .artifacts.manifest import region_from_json
        region = truncate.TruncationRegion.from_dict(region_from_json(kept.region))
        log.info(f"[tsnpe] region of the kept training {kept.id}: {region!r}")
    else:
        region = build_truncation_region(posterior, observation, n_directions=n, level=q,
                                         t_scale_idx=t_scale_idx)
        log.info(f"[tsnpe] region from observation {observation.name or observation.id}: {region!r}")
    # Forwarded only when set, so every stage default stays written down in exactly one place; resume
    # and new_run always travel, because their defaults are this function's own.
    knobs = {k: v for k, v in (("num_runs", num_runs), ("run_size_cap", run_size_cap),
                               ("hidden_features", hidden_features), ("num_transforms", num_transforms),
                               ("learning_rate", learning_rate), ("stop_after_epochs", stop_after_epochs),
                               ("max_num_epochs", max_num_epochs), ("checkpoint_every", checkpoint_every),
                               ("save_fit", save_fit), ("resume_fit", resume_fit),
                               ("if_name_taken", None if if_name_taken == "refuse" else if_name_taken))
             if v is not None}
    return build_posterior(cfg, prior, None, True, truncation=region, observation=observation,
                           parent_posterior=posterior, resume=resume, new_run=new_run,
                           name=name, note=note, fig_sink=fig_sink, store=store, **knobs)


# The experimental observation builders (and RecordingSet) live in SBI/observations.py; re-exported
# here because build_experiment_observation calls them through this module's globals at CALL time,
# which is where the suites patch them (orchestrator.build_experiment_obs_chi).
from .SBI.observations import (build_experiment_obs, build_experiment_obs_spontaneous,  # noqa: E402
                               build_experiment_obs_chi, RecordingSet)

# Last, once everything the named code needs has loaded: its digests are taken now and kept for the
# process, with the libraries, so a fit records the code and the libraries this process runs, even when
# a file is edited or a library reinstalled while the window stays open. Nothing may follow this line.
fit_state.remember_loaded_code()
