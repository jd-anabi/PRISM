"""End-to-end SBI test for a no-forcing user-defined model (v2).

Drives the WHOLE spontaneous inference path at tiny sizes: build a stability-screened UserPrior, train a
short NPE posterior, run SBC/TARP calibration, infer on a simulated observation, and infer on a passive
recording. The stability sweep's production constants (50 iterations x batch, n_max=175000 flood-fill)
are far too slow for a test, so ``pipeline.gen_prior`` is monkeypatched to a tiny UserPrior screen -- the
same construct_prior call, small sizes. Everything else runs for real.

Also pins the built-in (Nadrowski) forcing path: generate_observations still yields the full-width,
Group-G-populated conditioning vector, so the spontaneous-only branching did not perturb it.

Run:  pytest tests/test_user_sbi.py   (the chi pipeline test is marked slow; pytest -m "not slow" skips it)
"""
import ast
import math
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib                                                 # noqa: E402
matplotlib.use("Agg")

import numpy as np                                                # noqa: E402
import pytest  # noqa: E402
import torch                                                      # noqa: E402

from core import config, registry, orchestrator, cli, forcing    # noqa: E402
from core.Helpers import model_store                             # noqa: E402
from core.SBI import chi as chi_mod, pipeline as pipeline_mod    # noqa: E402
from core.Solvers import sdeint as _sdeint_mod              # noqa: E402
from core.SBI.statistics import FEATURE_LABELS, SUMMARY_WIDTH    # noqa: E402
from core.config import VALID_MODELS, VALID_LABELS               # noqa: E402
from core.refusals import Refusal                                # noqa: E402
from tests._fixtures import _tiny_gen_prior, _tiny_nadrowski_gen_prior, code_only  # noqa: E402

_N_GROUP_G = 11
_N_SPONT = len(FEATURE_LABELS) - _N_GROUP_G   # 30


def test_no_forcing_user_model_full_sbi_pipeline(tmp_path):
    """build_prior -> build_posterior -> generate_observations -> infer -> validate -> passive-infer."""
    name = "SBITEST"
    doc = {"schema_version": 1, "name": name,
           "variables": [{"name": "x", "drift": "-k*x", "D": "d0", "init": 0.5, "forcing": None}],
           "params": {"k": 1.0, "d0": 0.05}, "rescale": {"x_scale": 10.0, "t_scale": 0.01}}
    saved_gen_prior = orchestrator.pipeline.gen_prior
    saved_runs, saved_ncal = orchestrator.TRAINING_NUM_RUNS, orchestrator.SBC_N_CAL
    import matplotlib.pyplot as plt
    sink = lambda title, fig: plt.close(fig)                      # noqa: E731 -- closing: no leaked figures
    try:
        model_store.save_user_model(doc)
        registry.load_user_models()
        assert registry.is_sbi_user_model(name) is True

        cfg = cli.make_sim_config(name, registry.get(name).labels, registry.state_dep_drift(name),
                                  str(config.bounds_folder(name.lower()) / "default.txt"))
        cli.load_and_validate_gt(cfg, str(config.cells_folder(name.lower()) / "default.txt"))
        cfg.hw = config.cpu_device()
        cfg.hw.batch_size = 8
        cfg.T_obs = 1.0
        assert cfg.has_forcing is False

        orchestrator.pipeline.gen_prior = _tiny_gen_prior
        orchestrator.TRAINING_NUM_RUNS = 2
        orchestrator.SBC_N_CAL = 60

        lp = orchestrator.build_prior(cfg, None, True, fig_sink=sink)
        inferred_prior, force_prior = lp.prior, lp.force_prior
        assert force_prior is None                               # no drive -> no forcing prior

        lp_post = orchestrator.build_posterior(cfg, lp, None, True, fig_sink=sink)

        obs = orchestrator.generate_observations(cfg, fig_sink=sink)
        x_dim, obs_stats, t_dim = obs.obs_data, obs.x_obs, obs.t_dim
        assert obs_stats.shape[-1] == SUMMARY_WIDTH + 1    # [S | log(T)], no forcing block
        assert torch.allclose(obs_stats[0, _N_SPONT:_N_SPONT + _N_GROUP_G], torch.zeros(_N_GROUP_G))
        assert torch.isfinite(obs_stats).all()

        orchestrator.infer_and_visualize(cfg, lp_post, obs, fig_sink=sink)
        orchestrator.validate_calibration(cfg, lp_post, lp, fig_sink=sink)

        # passive experimental path: a single unforced recording, no drive / force units
        from core.SBI.observations import RecordingSet
        rec_path = tmp_path / "passive.npy"   # (add tmp_path to the test's signature; pytest injects it)
        np.save(rec_path, x_dim[0].numpy())
        obs_e = orchestrator.build_experiment_observation(cfg, RecordingSet(spont=str(rec_path), T_obs_s=1.0), fig_sink=sink)
        assert obs_e.width == SUMMARY_WIDTH + 1
        orchestrator.infer_and_visualize(cfg, lp_post, obs_e, fig_sink=sink)
    finally:
        orchestrator.pipeline.gen_prior = saved_gen_prior
        orchestrator.TRAINING_NUM_RUNS, orchestrator.SBC_N_CAL = saved_runs, saved_ncal
        try:
            model_store.delete_user_model(name)
        except Exception:                                        # noqa: BLE001
            pass
        registry.unregister(name)


def test_a_failing_tiny_run_build_undoes_its_install(tmp_path, monkeypatch):
    """tests/_fixtures.build_tiny_run installs SBITEST's input files into the real Resources/ and swaps
    the gen_prior stub onto core.orchestrator BEFORE it builds, and the conftest fixture reaches its
    teardown only after the build returns. So a build that raised used to leave both behind for the rest
    of the single-process gate. Lives in this module because no module-scoped SBITEST install (tiny_run,
    tool_env) is active here to be removed by the undo under test."""
    from core import config as _config
    from core.artifacts import ArtifactStore, use_store
    from tests._fixtures import build_tiny_run
    own = _config.model_folder("SBITEST")
    assert not own.exists(), "SBITEST is already installed: the undo below would remove it"
    original = orchestrator.pipeline.gen_prior

    class _Boom(RuntimeError):
        """The injected prior-build failure."""

    def _raise(*a, **k):
        raise _Boom("the prior build failed")

    monkeypatch.setattr(orchestrator, "build_prior", _raise)
    try:
        with use_store(ArtifactStore(tmp_path / "Artifacts")) as s:
            with pytest.raises(_Boom):
                build_tiny_run(s)
        stub_left = orchestrator.pipeline.gen_prior is not original
        files_left = own.exists()
        model_left = registry.get("SBITEST") is not None
    finally:
        # never leave either behind, even when the fixture under test does
        orchestrator.pipeline.gen_prior = original
        if own.exists():
            model_store.delete_user_model("SBITEST")
        registry.unregister("SBITEST")
    assert not stub_left, "the gen_prior stub stayed installed on core.orchestrator"
    assert not files_left and not model_left, "SBITEST stayed installed in the real Resources/"


def test_builtin_forcing_path_unperturbed():
    """The spontaneous-only branching must leave the Nadrowski forcing path byte-compatible: a full-width
    conditioning vector [S(49) | log(T) | forcing] with Group G populated by the drive response."""
    labels = VALID_LABELS[VALID_MODELS.index("NADROWSKI")]
    cfg = cli.make_sim_config("NADROWSKI", labels, True,
                              str(config.bounds_folder("nadrowski") / "master.txt"))
    cli.load_and_validate_gt(cfg, str(config.cells_folder("nadrowski") / "master_weak.txt"))
    cfg.hw = config.cpu_device()
    cfg.T_obs = 1000.0                                            # ms units -> 1 s of data
    assert cfg.has_forcing is True
    obs_stats = orchestrator.generate_observations(cfg).x_obs
    n_forcing = len(cfg.force_params_dict)
    assert obs_stats.shape[-1] == SUMMARY_WIDTH + 1 + n_forcing
    assert not torch.allclose(obs_stats[0, _N_SPONT:_N_SPONT + _N_GROUP_G], torch.zeros(_N_GROUP_G))
    assert torch.isfinite(obs_stats).all()


def test_train_and_validate_without_a_loaded_cell():
    """Training + calibration are GROUND-TRUTH-FREE, so they must work on a config built from BOUNDS
    ALONE (no cell file). Pins the _observation_inits fallback: cfg.inits_tensor RAISES on an empty
    inits_dict, and the inference Simulate tab used to be the only pre-Posterior path that populated it,
    so this scenario was silently unreachable rather than supported. Seeded once for the whole chain, as the
    tool's smoke command seeds it, so that every run does the same work."""
    from core.rng import seeded
    labels = VALID_LABELS[VALID_MODELS.index("NADROWSKI")]
    saved_gen_prior = orchestrator.pipeline.gen_prior
    saved_runs, saved_ncal = orchestrator.TRAINING_NUM_RUNS, orchestrator.SBC_N_CAL
    import matplotlib.pyplot as plt
    sink = lambda title, fig: plt.close(fig)                      # noqa: E731 -- closing: no leaked figures
    try:
        cfg = cli.make_sim_config("NADROWSKI", labels, True,
                                  str(config.bounds_folder("nadrowski") / "master.txt"),
                                  reparam_rotate=False)           # the Fisher rotation is far too slow here
        cfg.hw = config.cpu_device()
        cfg.hw.batch_size = 8
        assert cfg.observation_mode == "forced"
        assert not cfg.inits_dict and not cfg.has_ground_truth     # a genuinely bounds-only config
        try:                                                       # the raise this fallback works around
            cfg.inits_tensor
            raise AssertionError("expected inits_tensor to raise on a cell-free config")
        except ValueError:
            pass

        orchestrator.pipeline.gen_prior = _tiny_nadrowski_gen_prior
        orchestrator.TRAINING_NUM_RUNS = 2
        orchestrator.SBC_N_CAL = 40

        with seeded(0, cfg.hw.device):
            lp = orchestrator.build_prior(cfg, None, True, fig_sink=sink)
            inferred_prior, force_prior = lp.prior, lp.force_prior
            lp_post = orchestrator.build_posterior(cfg, lp, None, True, fig_sink=sink)
            posterior = lp_post.posterior
            orchestrator.validate_calibration(cfg, lp_post, lp, fig_sink=sink)
    finally:
        orchestrator.pipeline.gen_prior = saved_gen_prior
        orchestrator.TRAINING_NUM_RUNS, orchestrator.SBC_N_CAL = saved_runs, saved_ncal


def test_out_of_distribution_drive_is_flagged():
    """The check that would have caught the 2026-07-27 retrain: a cell whose DRIVE the training prior
    cannot produce (freq=0 against a log-uniform freq prior) must be flagged, even though bounds-checking
    passes -- forcing is deliberately not range-checked. An in-distribution drive must NOT be flagged."""
    labels = VALID_LABELS[VALID_MODELS.index("NADROWSKI")]
    cfg = cli.make_sim_config("NADROWSKI", labels, True,
                              str(config.bounds_folder("nadrowski") / "master.txt"))
    cli.load_and_validate_gt(cfg, str(config.cells_folder("nadrowski") / "master_weak.txt"))
    cfg.hw = config.cpu_device()
    force_prior = orchestrator.build_forcing_prior(cfg)      # cheap: no simulation involved

    class _BoxPrior:                                          # stands in for the (expensive) ND prior
        def __init__(self, bounds):
            self.lo = torch.tensor([b[0] for b in bounds], dtype=torch.float64)
            self.hi = torch.tensor([b[1] for b in bounds], dtype=torch.float64)

        def sample(self, shape):
            n = shape[0] if isinstance(shape, (tuple, torch.Size)) else int(shape)
            return self.lo + torch.rand(n, self.lo.numel(), dtype=torch.float64) * (self.hi - self.lo)

    inf_prior = _BoxPrior([row[1] for row in cfg.params_dict.values()]
                          + [row[1] for row in cfg.rescale_params.values()])

    # master_weak carries an in-distribution DRIVE -> no drive warning
    msgs = orchestrator.check_observation_in_distribution(cfg, inf_prior, force_prior)
    assert not any("Drive" in m for m in msgs), msgs
    # ...and NO parameter sits on a box edge either. The archived cell_2 had tau_c=0 and temp=0 exactly
    # on their lower bounds, which is why those two marginals could only ever come out one-sided; the
    # master cells are built strictly interior, so a quantile flag here is now a real regression.
    assert not any("'tau_c'" in m for m in msgs), msgs
    assert not any("'temp'" in m for m in msgs), msgs
    # phase must NOT be flagged despite sitting at 0: it is circular, so every value is reachable.
    assert not any("'phase'" in m for m in msgs), msgs

    # The edge detector itself must still fire -- pin it by pushing a parameter onto its bound.
    lo_tau_c = cfg.params_dict["tau_c"][1][0]
    saved = cfg.params_dict["tau_c"]
    cfg.params_dict["tau_c"] = (lo_tau_c, saved[1])
    assert any("'tau_c'" in m for m in
               orchestrator.check_observation_in_distribution(cfg, inf_prior, force_prior))
    cfg.params_dict["tau_c"] = saved

    # zero it out the way it used to be -> the drive must be flagged
    for name in cfg.force_params_dict:
        cfg.force_params_dict[name] = (0.0, cfg.force_params_dict[name][1])
    msgs = orchestrator.check_observation_in_distribution(cfg, inf_prior, force_prior)
    assert any("freq" in m for m in msgs), msgs

    # ...but chi-mode ignores the cell's drive entirely, so it must NOT be flagged there
    cfg.chi_mode = True
    assert not any("Drive" in m for m in
                   orchestrator.check_observation_in_distribution(cfg, inf_prior, force_prior))


def test_observation_modes_and_conditioning_widths():
    """The three observation protocols must resolve from (chi_mode, has_forcing) and produce three
    DISTINCT conditioning widths, so a posterior trained in one mode cannot silently be used in another.
    Also pins that a forced cell can be paired with a spontaneous bounds file (extra cell values are
    ignored, not fatal) and that mode 1 carries no f_scale."""
    labels = VALID_LABELS[VALID_MODELS.index("NADROWSKI")]
    saved_mode, saved_k = config.CHI_MODE, config.CHI_N_FREQS
    S = SUMMARY_WIDTH
    try:
        config.CHI_N_FREQS = 3

        def build(bounds, cell, **kw):
            cfg = cli.make_sim_config("NADROWSKI", labels, True,
                                      str(config.bounds_folder("nadrowski") / f"{bounds}.txt"), **kw)
            cli.load_and_validate_gt(cfg, str(config.cells_folder("nadrowski") / f"{cell}.txt"))
            cfg.hw = config.cpu_device()
            cfg.T_obs = 500.0
            return cfg

        # mode 1 -- spontaneous: no drive, and f_scale is correctly absent (it could not act on anything)
        spont = build("master_spont", "master_spont")
        assert spont.observation_mode == "spontaneous"
        assert "f_scale" not in spont.rescale_params
        assert len(spont.params_dict) + len(spont.rescale_params) == 12
        assert orchestrator.generate_observations(spont).x_obs.shape[-1] == S + 1

        # mode 2 -- forced: the cell's own drive, f_scale identified through Group G's gain
        forced = build("master", "master_weak")
        assert forced.observation_mode == "forced" and "f_scale" in forced.rescale_params
        assert (orchestrator.generate_observations(forced).x_obs.shape[-1]
                == S + 1 + len(forced.force_params_dict))

        # mode 3 -- chi: K probes; the cell's own drive is ignored
        chi_cfg = build("master", "master_weak", chi_mode=True, chi_n_freqs=3)
        assert chi_cfg.observation_mode == "chi"
        # Width is a function of the PAD, not the probe count -- that is what lets one posterior
        # serve any number of probes. Asserted via the shared rule, never a fresh literal.
        assert (orchestrator.generate_observations(chi_cfg).x_obs.shape[-1]
                == S + 1 + orchestrator.expected_forcing_dim(chi_cfg))
        assert orchestrator.expected_forcing_dim(chi_cfg) == config.CHI_ELEM_W * chi_cfg.chi_k_pad

        # a FORCING-BEARING cell against SPONTANEOUS bounds: extras dropped, not an error.
        # This is what lets ONE master cell serve every mode -- master_spont.txt carries f_scale and a
        # zeroed Forcing section precisely so chi mode (which needs f_scale inferred) can use it too.
        mixed = cli.make_sim_config("NADROWSKI", labels, True,
                                    str(config.bounds_folder("nadrowski") / "master_spont.txt"))
        ignored = cli.load_and_validate_gt(mixed, str(config.cells_folder("nadrowski") / "master_weak.txt"))
        assert mixed.observation_mode == "spontaneous"
        assert "f_scale (rescale)" in ignored and any(n.endswith("(forcing)") for n in ignored)

        # ...but a genuinely MISSING parameter is still fatal. Every master cell deliberately carries
        # the full superset, so this is exercised at the guard rather than with a deficient file.
        vals = {k: v for k, v in ((n, r[0]) for n, r in forced.rescale_params.items())}
        vals.pop("f_scale")
        try:
            forced.inject_ground_truth(dict(forced.inits_dict),
                                       {n: r[0] for n, r in forced.params_dict.items()},
                                       vals,
                                       {n: r[0] for n, r in forced.force_params_dict.items()})
            raise AssertionError("expected a missing-parameter ValueError")
        except ValueError as e:
            assert "missing" in str(e).lower() and "f_scale" in str(e)
    finally:
        config.CHI_MODE, config.CHI_N_FREQS = saved_mode, saved_k


def test_chi_fisher_rotation_builds_over_the_chi_feature_set():
    """chi mode now gets a decorrelating rotation too, and its Fisher must be built over the features
    a chi posterior actually conditions on -- 41 summary + 3K chi, not the 41-feature single-frequency
    set.

    WHY THIS EXISTS. build_posterior used to skip the rotation entirely under chi, on the untested
    assumption that "chi already attacks the degeneracy the rotation targets". Measured on the master
    cell, chi leaves k~x_scale at 0.95 (0.98 forced), so that was wrong. Re-enabling it has two ways
    to fail SILENTLY, both pinned here: gen_chi_block never being called (a Fisher over the wrong
    experiment), and J being allocated at len(FEATURE_LABELS) rows, which would truncate the chi block
    out of the Jacobian without any error."""
    from core.SBI import decorrelate
    from core.SBI import pipeline as pipeline_mod
    from core.SBI.reparam import build_inferred_bijection
    labels = VALID_LABELS[VALID_MODELS.index("NADROWSKI")]
    K = 2
    cfg = cli.make_sim_config("NADROWSKI", labels, True,
                              str(config.bounds_folder("nadrowski") / "master.txt"),
                              chi_mode=True, chi_n_freqs=K)
    cli.load_and_validate_gt(cfg, str(config.cells_folder("nadrowski") / "master_weak.txt"))
    cfg.hw = config.cpu_device()
    cfg.T_obs = 100.0
    assert cfg.observation_mode == "chi"
    P = len(cfg.params_dict) + len(cfg.rescale_params)

    calls, saved = [], pipeline_mod.gen_chi_raw

    def _spy(*a, **kw):
        out = saved(*a, **kw)
        # (chi, u, logcyc, valid). Record the probe count and whether the resolution filter was off.
        calls.append((out[0].shape[-1], kw.get("resolution_filter", True)))
        return out

    pipeline_mod.gen_chi_raw = _spy
    try:
        V = decorrelate.build_latent_fisher_rotation(cfg, build_inferred_bijection(cfg),
                                                     m=2, n_points=1)
    finally:
        pipeline_mod.gen_chi_raw = saved

    assert calls, "the chi probes were never simulated: the Fisher was built over the wrong features"
    assert {c[0] for c in calls} == {K}, calls
    # The Fisher must use the RAW lock-ins, so its feature width is 3 per probe (log|chi|, cos, sin)
    # -- NOT the 6-channel conditioning block. `u`, `mask` and `logcyc` are all excluded because
    # fnoise is a DENOMINATOR: a channel that barely varies with theta is an amplifier, not a quiet
    # row. (`logcyc` left the Fisher channels on 2026-08-10 because it duplicates A3_log_fpeak -- an
    # exact duplicate with the ceiling clear, and floor() quantization of it with the ceiling binding.)
    assert chi_mod.CHI_FISHER_CHANNELS == ("logmag", "cos", "sin")
    for banned in ("u", "mask", "logcyc"):
        assert banned not in chi_mod.CHI_FISHER_CHANNELS, \
            f"`{banned}` is back: a near-constant channel inflates a standardised Jacobian"
    # The resolution filter MUST be off: it depends on f_peak, hence on theta, so a probe crossing
    # the cycle threshold between the +dz and -dz arms is a mask step of 1 over fnoise's 1e-9 floor.
    assert all(rf is False for _, rf in calls), "the Fisher must disable the resolution filter"
    # one baseline + a +dz/-dz pair per latent dimension, each evaluating the chi block
    assert len(calls) == 2 * P + 1, f"expected {2 * P + 1} chi evaluations, got {len(calls)}"
    assert V.shape == (P, P)
    assert float((V.T @ V - torch.eye(P, dtype=V.dtype)).abs().max()) < 1e-4


def test_spontaneous_fisher_rotation_is_orthogonal():
    """The decorrelating rotation used to require a drive to probe; it must now also work for a
    driveless (mode 1) config, where the Fisher is driven purely by Groups A-F."""
    from core.SBI import decorrelate
    from core.SBI.reparam import build_inferred_bijection
    labels = VALID_LABELS[VALID_MODELS.index("NADROWSKI")]
    cfg = cli.make_sim_config("NADROWSKI", labels, True,
                              str(config.bounds_folder("nadrowski") / "master_spont.txt"))
    cli.load_and_validate_gt(cfg, str(config.cells_folder("nadrowski") / "master_spont.txt"))
    cfg.hw = config.cpu_device()
    cfg.T_obs = 500.0
    assert cfg.observation_mode == "spontaneous"
    P = len(cfg.params_dict) + len(cfg.rescale_params)
    V = decorrelate.build_latent_fisher_rotation(cfg, build_inferred_bijection(cfg), m=4, n_points=1)
    assert V.shape == (P, P)
    assert float((V.T @ V - torch.eye(P, dtype=V.dtype)).abs().max()) < 1e-4


def test_chi_mode_observation_width():
    """CHI_MODE: generate_observations yields [S(49), Group G zeroed | log(T) | chi block], all finite.
    Uses the Nadrowski cell (which HAS a forcing section) to pin that chi-mode ignores it and uses the
    passive trajectory + the K-frequency chi block instead."""
    labels = VALID_LABELS[VALID_MODELS.index("NADROWSKI")]
    saved_mode, saved_k = config.CHI_MODE, config.CHI_N_FREQS
    try:
        config.CHI_MODE, config.CHI_N_FREQS = True, 3
        cfg = cli.make_sim_config("NADROWSKI", labels, True,
                                  str(config.bounds_folder("nadrowski") / "master.txt"))
        assert cfg.chi_mode is True
        cli.load_and_validate_gt(cfg, str(config.cells_folder("nadrowski") / "master_weak.txt"))
        cfg.hw = config.cpu_device()
        cfg.T_obs = 1000.0                                        # ms units -> 1 s of data
        obs_stats = orchestrator.generate_observations(cfg).x_obs
        assert obs_stats.shape[-1] == SUMMARY_WIDTH + 1 + orchestrator.expected_forcing_dim(cfg)
        assert torch.allclose(obs_stats[0, _N_SPONT:_N_SPONT + _N_GROUP_G], torch.zeros(_N_GROUP_G))
        assert torch.isfinite(obs_stats).all()
    finally:
        config.CHI_MODE, config.CHI_N_FREQS = saved_mode, saved_k


@pytest.mark.slow
def test_chi_mode_full_sbi_pipeline(tmp_path):
    """CHI_MODE end-to-end at tiny sizes: prior -> posterior -> observe -> infer -> validate, plus the
    experimental chi path. Pins the chi(omega) branch across gen_training_data / gen_cal_data / PPC."""
    labels = VALID_LABELS[VALID_MODELS.index("NADROWSKI")]
    saved_gen_prior = orchestrator.pipeline.gen_prior
    saved_runs, saved_ncal = orchestrator.TRAINING_NUM_RUNS, orchestrator.SBC_N_CAL
    saved_mode, saved_k = config.CHI_MODE, config.CHI_N_FREQS
    import matplotlib.pyplot as plt
    sink = lambda title, fig: plt.close(fig)                      # noqa: E731 -- closing: no leaked figures
    try:
        config.CHI_MODE, config.CHI_N_FREQS = True, 3
        cfg = cli.make_sim_config("NADROWSKI", labels, True,
                                  str(config.bounds_folder("nadrowski") / "master.txt"))
        cli.load_and_validate_gt(cfg, str(config.cells_folder("nadrowski") / "master_weak.txt"))
        cfg.hw = config.cpu_device()
        cfg.hw.batch_size = 8
        cfg.T_obs = 1000.0
        assert cfg.chi_mode is True

        orchestrator.pipeline.gen_prior = _tiny_nadrowski_gen_prior
        orchestrator.TRAINING_NUM_RUNS = 2
        orchestrator.SBC_N_CAL = 40

        lp = orchestrator.build_prior(cfg, None, True, fig_sink=sink)
        inferred_prior, force_prior = lp.prior, lp.force_prior
        lp_post = orchestrator.build_posterior(cfg, lp, None, True, fig_sink=sink)

        K3 = orchestrator.expected_forcing_dim(cfg)
        obs = orchestrator.generate_observations(cfg, fig_sink=sink)
        x_dim, obs_stats, t_dim = obs.obs_data, obs.x_obs, obs.t_dim
        assert obs_stats.shape[-1] == SUMMARY_WIDTH + 1 + K3
        assert torch.isfinite(obs_stats).all()

        orchestrator.infer_and_visualize(cfg, lp_post, obs, fig_sink=sink)
        orchestrator.validate_calibration(cfg, lp_post, lp, fig_sink=sink)

        # experimental chi path: 1 passive + K forced recordings (GT passive trace as stand-ins),
        # each written to disk so build_experiment_observation can check and hash them like real files.
        from core.SBI.observations import RecordingSet
        spont_path = tmp_path / "chi_passive.npy"
        np.save(spont_path, x_dim[0].numpy())
        forced_paths = []
        for i in range(config.CHI_N_FREQS):
            p = tmp_path / f"chi_forced_{i}.npy"
            np.save(p, x_dim[0].numpy())
            forced_paths.append(p)
        # Every driven chi recording states its drive frequency, in Hz. generate_observations recorded
        # the absolute probe frequencies it measured at in the OBSERVATION's manifest (`chi_obs_freqs`,
        # in CELL units); like every public stage it writes them on its private copy of cfg, never on
        # this one.
        # observations.py multiplies by freq_si_to_cell to get from Hz to cell units, so divide by it
        # here to undo that and recover Hz.
        measured = obs.manifest.body["chi_obs_freqs"]
        assert measured is not None and len(measured) == config.CHI_N_FREQS, measured
        rec = RecordingSet(spont=str(spont_path),
                           forced=tuple((str(p), float(f) / cfg.freq_si_to_cell)
                                        for p, f in zip(forced_paths, measured)),
                           T_obs_s=1.0, F0_si=1.0)
        obs_e = orchestrator.build_experiment_observation(cfg, rec, fig_sink=sink)
        assert obs_e.width == SUMMARY_WIDTH + 1 + K3
        assert torch.isfinite(obs_e.x_obs).all()
        orchestrator.infer_and_visualize(cfg, lp_post, obs_e, fig_sink=sink)
    finally:
        orchestrator.pipeline.gen_prior = saved_gen_prior
        orchestrator.TRAINING_NUM_RUNS, orchestrator.SBC_N_CAL = saved_runs, saved_ncal
        config.CHI_MODE, config.CHI_N_FREQS = saved_mode, saved_k


def _lock_in_reference(x, omega, F0, T_obs, dt):
    """The pre-chunking lock_in_batched, kept verbatim as the numerical reference."""
    x = x.to(torch.float64)
    x = x - x.mean(dim=-1, keepdim=True)
    n = x.shape[-1]
    t = torch.arange(n, device=x.device, dtype=torch.float64) * float(dt)
    phase = omega.to(torch.float64).reshape(-1, 1) * t.unsqueeze(0)
    e_iwt = torch.complex(torch.cos(phase), torch.sin(phase))
    F0 = F0.to(torch.float64).reshape(-1) if torch.is_tensor(F0) else float(F0)
    return (2.0 / (F0 * float(T_obs))) * (x.to(torch.complex128) * e_iwt).sum(dim=-1) * float(dt)


def test_lock_in_per_row_durations_match_locking_each_row_alone():
    """``n_samples`` must make ONE batched call equal B separate calls, each over its own prefix.

    WHY. Omega_0 spans ~4 decades inside a training batch, so a single
    shared lock-in duration has to be keyed on the FASTEST row to respect CHI_MAX_CYCLES -- which
    truncated the slow rows below CHI_MIN_CYCLES and masked them. ~48 % of training rows carried no
    live probe. Per-row durations are the fix, and the reference here is the only unambiguous one:
    lock each row in on its own, with no batching to get wrong.

    The subtle half is the MEAN. It has to be over each row's OWN prefix -- the samples that row
    actually contributes -- and the mask has to be applied AFTER demeaning. Zeroing first leaves
    ``-mean`` standing in every dead column, a step function at the prefix boundary whose energy
    lands at DC, which is exactly where a sub-resonance lock-in is most sensitive. Both wrong forms
    return finite, plausible numbers; the incommensurate omega below is what makes them differ.
    """
    torch.manual_seed(4)
    B, n, dt = 5, 3000, 0.011
    x = torch.randn(B, n, dtype=torch.float64) + torch.linspace(0, 3, n).unsqueeze(0)  # + a DC ramp
    omega = torch.tensor([0.31, 0.77, 1.19, 2.03, 3.47], dtype=torch.float64)          # incommensurate
    F0 = torch.tensor([1.0, 2.0, 0.5, 1.5, 3.0], dtype=torch.float64)
    n_samples = torch.tensor([n, 2500, 1200, 640, 137])                                # incl. full-length
    T_row = n_samples.to(torch.float64) * dt

    got = chi_mod.lock_in_batched(x, omega, F0, T_row, dt, n_samples=n_samples)
    for b in range(B):
        nb = int(n_samples[b])
        want = _lock_in_reference(x[b:b + 1, :nb], omega[b:b + 1], F0[b:b + 1], nb * dt, dt)
        assert torch.allclose(got[b], want[0], rtol=1e-9, atol=1e-12), (
            f"row {b} (n={nb}) got {got[b]} want {want[0]} -- one batched call must equal locking "
            f"that row alone over its own prefix")

    # The rows must not influence each other: re-run with a different row-0 length and every OTHER
    # row is unchanged. Without the mask this couples them through the shared mean and sum.
    other = n_samples.clone()
    other[0] = 900
    got2 = chi_mod.lock_in_batched(x, omega, F0, other.to(torch.float64) * dt, dt, n_samples=other)
    assert torch.allclose(got[1:], got2[1:], rtol=1e-12, atol=1e-14), \
        "changing one row's duration moved another row's chi -- the rows are coupled"
    assert not torch.allclose(got[0], got2[0]), "row 0's own chi did not respond to its length"


def test_lock_in_chunking_matches_full_batch():
    """chi.lock_in_batched accumulates over time chunks to keep the float64/complex128 working set off
    the full training batch. Pinned against the pre-chunking formula, on the case built to expose the
    two failure modes that are otherwise SILENT (finite, in-range, wrong):

      * demeaning per chunk instead of over the whole trace -- a high-pass filter that eats the LOW
        multipliers, which is exactly the part of chi(omega) the mode exists for;
      * using within-chunk times arange(0, e-s) instead of absolute arange(s, e).

    The trace therefore carries a large DC offset AND a slow trend, and omega is deliberately
    INCOMMENSURATE with chunk*dt (a commensurate omega hides the phase bug entirely).
    """
    torch.manual_seed(7)
    n, dt, L = 1234, 0.01, 256                      # n % L != 0 on purpose
    x = torch.randn(5, n) * 1e-3 + 40.0 + torch.linspace(0, 3, n).unsqueeze(0)
    omega = torch.full((5,), 2 * math.pi * 0.1 * 1.7)
    T_obs = n * dt

    for F0 in (1.0, torch.rand(5) + 0.5):
        ref = _lock_in_reference(x, omega, F0, T_obs, dt)
        got = chi_mod.lock_in_batched(x, omega, F0, T_obs, dt, chunk=L)
        rel = ((ref - got).abs() / ref.abs().clamp(min=1e-300)).max().item()
        assert rel < 1e-12, f"chunked lock-in drifted from the reference: max rel {rel:.3e}"

    # chunk length is a memory knob only -- every L must agree, including L=1 and L > n
    base = chi_mod.lock_in_batched(x, omega, 1.0, T_obs, dt, chunk=n)
    for L2 in (1, 7, 255, 4096, 99999):
        got = chi_mod.lock_in_batched(x, omega, 1.0, T_obs, dt, chunk=L2)
        rel = ((base - got).abs() / base.abs().clamp(min=1e-300)).max().item()
        assert rel < 1e-12, f"chunk={L2} changed the result (max rel {rel:.3e}); it must not"

    # A pure cosine of amplitude A driven at F0 has |chi| = A/F0, independent of chunking.
    n2, dt2, A, F0a, w = 100_000, 1e-3, 2.5, 0.7, 2 * math.pi * 13.0
    tt = torch.arange(n2, dtype=torch.float64) * dt2
    got = chi_mod.lock_in_batched((A * torch.cos(w * tt)).unsqueeze(0),
                                  torch.tensor([w]), F0a, n2 * dt2, dt2, chunk=8192)[0]
    assert abs(abs(got) - A / F0a) < 1e-6, f"analytic cosine: |chi|={abs(got)} expected {A / F0a}"


def test_peak_freq_sub_batching_is_bit_identical():
    """chi.peak_freq sub-batches its rfft over SAMPLES (rows are independent), so it must be
    bit-identical to the full-batch form -- including when the batch does not divide evenly."""
    torch.manual_seed(11)
    for B, n in ((700, 4001), (257, 4096), (1, 999), (5, 1), (300, 2)):
        x = torch.randn(B, n)
        full = chi_mod.peak_freq(x, 1e-3, batch=max(B, 1))
        subbed = chi_mod.peak_freq(x, 1e-3)          # default _PEAK_FREQ_BATCH
        assert full.shape == subbed.shape == (B,), f"B={B} n={n}: shape {full.shape}/{subbed.shape}"
        assert torch.equal(full, subbed), f"B={B} n={n}: sub-batching changed peak_freq"


def test_zero_force_tensor_channel_width():
    """The driveless runs in gen_training_data / generate_observations size their zero-force tensor with
    forcing.n_force_channels, not n_vars -- that is the single largest tensor in a training batch and
    n_vars over-allocates it 3x for Nadrowski and 5x for BP. The width must still be wide enough for
    every channel the model's DRIFT indexes, which is not the same as the cell's declared force params:
    HopfModel reads force_step[:, 1] unconditionally, so a driveless Hopf still needs 2."""
    assert forcing.n_force_channels("NADROWSKI", {"amp": 0, "freq": 1}, 3) == 1
    assert forcing.n_force_channels("NADROWSKI", {}, 3) == 1, "Nadrowski drift reads channel 0 only"
    assert forcing.n_force_channels("BP", {}, 5) == 1, "BP drift reads channel 0 only"
    assert forcing.n_force_channels("HOPF", {"amp": 0, "amp_y": 1}, 2) == 2
    assert forcing.n_force_channels("HOPF", {}, 2) == 2, "Hopf drift reads force_step[:, 1] regardless"

    # A width that is too NARROW is an IndexError inside the drift, so simulate for real (tiny).
    for model, sub, b_stem, c_stem in (("NADROWSKI", "nadrowski", "master", "master_weak"),
                                       ("HOPF", "hopf", "cell", "cell")):
        sdd = registry.state_dep_drift(model)
        cfg = cli.make_sim_config(model, VALID_LABELS[VALID_MODELS.index(model)], sdd,
                                  str(config.bounds_folder(sub) / f"{b_stem}.txt"))
        cli.load_and_validate_gt(cfg, str(config.cells_folder(sub) / f"{c_stem}.txt"))
        cfg.hw = config.cpu_device()
        n_vars = cfg.inits_tensor.shape[-1]
        n_ch = forcing.n_force_channels(model, cfg.forcing_idx, n_vars)
        assert n_ch <= n_vars, f"{model}: {n_ch} channels is not a saving over n_vars={n_vars}"
        t = torch.linspace(0, 1.0, 60, dtype=cfg.hw.dtype)
        try:
            pipeline_mod.gen_obs(model=model, params=cfg.params_tensor, t=t, inits=cfg.inits_tensor,
                                 force=torch.zeros((1, n_ch, 60), dtype=cfg.hw.dtype),
                                 n_segs=1, steady_idx=10, state_dep_drift=sdd, dt=1.0 / 59,
                                 dtype=cfg.hw.dtype, device=cfg.hw.device)
        except IndexError as e:
            raise AssertionError(f"{model}: {n_ch}-channel zero-force is too narrow for the drift ({e})")


def test_chi_mode_drives_every_channel_the_model_reads():
    """chi mode must hand the simulator as many force channels as the model's drift INDEXES.

    gen_chi_block builds its probe with the sinusoidal builder and a fidx that declares no "amp_y",
    so the builder emits ONE channel. HopfModel reads ``force_step[:, 1]`` unconditionally
    (hopf_model.py:15, :49) and a user model reads one channel per state variable, so chi mode used
    to die with an IndexError on anything but Nadrowski/BP. The probe drives channel 0 and leaves
    the rest at zero.
    """
    saved_k = config.CHI_N_FREQS
    try:
        config.CHI_N_FREQS = 3
        labels = VALID_LABELS[VALID_MODELS.index("HOPF")]
        cfg = cli.make_sim_config("HOPF", labels, registry.state_dep_drift("HOPF"),
                                  str(config.bounds_folder("hopf") / "cell.txt"),
                                  chi_mode=True, chi_n_freqs=3)
        cli.load_and_validate_gt(cfg, str(config.cells_folder("hopf") / "cell.txt"))
        cfg.hw = config.cpu_device()
        cfg.T_obs = 200.0
        assert cfg.observation_mode == "chi" and cfg.inits_tensor.shape[-1] == 2

        stats = orchestrator.generate_observations(cfg).x_obs
        assert stats.shape[-1] == SUMMARY_WIDTH + 1 + orchestrator.expected_forcing_dim(cfg), (
            f"hopf chi conditioning is the wrong width: {tuple(stats.shape)}")
        assert torch.isfinite(stats).all(), "hopf chi conditioning has non-finite entries"

        # The channel rule is what makes that work -- pin it, and pin that a 1-channel drive really
        # would break (so this test cannot pass for the wrong reason).
        fidx = {"amp": 0, "freq": 1, "phase": 2, "offset": 3}
        assert forcing.n_force_channels("HOPF", fidx, 2) == 2
        assert forcing.n_force_channels("NADROWSKI", fidx, 3) == 1, "Nadrowski must not be widened"
        from core.Simulator.simulator import SimulationError
        saved_rule = pipeline_mod._forcing.n_force_channels
        try:
            pipeline_mod._forcing.n_force_channels = lambda *a, **k: 1     # the pre-fix behaviour
            try:
                orchestrator.generate_observations(cfg)
                raise AssertionError("a 1-channel drive should have failed for Hopf; "
                                     "this test would pass even unfixed")
            except SimulationError as e:
                # The drift's IndexError, wrapped by Simulator.__sols and chained as __cause__.
                assert isinstance(e.__cause__, IndexError), (
                    f"expected the drift's out-of-bounds channel read, got {e.__cause__!r}")
        finally:
            pipeline_mod._forcing.n_force_channels = saved_rule
    finally:
        config.CHI_N_FREQS = saved_k


def test_chi_batch_never_outruns_the_nd_time_grid():
    """Every training batch must fit the ND grid it slices, so the chi block and the summary
    statistics describe the SAME trace.

    ``t_fine = t[:n_fine_total]`` clips silently. The spontaneous trace is then built by SLICING (so
    it comes back short) while gen_chi_block GATHERS to N_points with a clamp that replicates the
    last sample -- chi.peak_freq and chi.lock_in_batched end up seeing different lengths for the same
    batch, and log(T_k) records a duration neither has. The Sobol pre-filter used to bound only
    N_ND_MAX; it now also bounds len(t). Built-in bounds never tripped this (len(t) ~ 2.4M vs a 300k
    cap); model-builder bounds, where len(t) is SHORTER than N_ND_MAX, did.
    """
    from core.SBI import chi as chi_module

    model = "NADROWSKI"
    cfg = cli.make_sim_config(model, VALID_LABELS[VALID_MODELS.index(model)],
                              registry.state_dep_drift(model),
                              str(config.bounds_folder("nadrowski") / "master.txt"))
    cli.load_and_validate_gt(cfg, str(config.cells_folder("nadrowski") / "master_weak.txt"))
    cfg.hw = config.cpu_device()

    class _FixedPrior:                      # stands in for the trained prior
        def __init__(self, theta): self.theta = theta
        def sample(self, shape): return self.theta.expand(shape[0], -1).clone()

    n_grid, steady_idx = 12_000, 500        # deliberately SHORTER than N_ND_MAX
    t = torch.linspace(0, n_grid * cfg.dt_nd_min, n_grid, dtype=cfg.hw.dtype)

    # Key every lock-in to ITS batch explicitly. K is drawn per batch under the set layout, so
    # inferring it by dividing call counts (as this used to) is no longer even well-defined.
    seen = {"spont": [], "chi": []}
    real_peak, real_lock = chi_module.peak_freq, chi_module.lock_in_batched

    def _peak(x, dt, *a, **k):
        seen["spont"].append(x.shape[-1])
        return real_peak(x, dt, *a, **k)

    def _lock(x, *a, **k):
        seen["chi"].append((len(seen["spont"]) - 1, x.shape[-1]))
        return real_lock(x, *a, **k)

    chi_module.peak_freq, chi_module.lock_in_batched = _peak, _lock
    try:
        pipeline_mod.gen_training_data(
            model, _FixedPrior(cfg.ground_truth_tensor.reshape(1, -1)), None, t,
            run_size=2, n_runs=4, steady_idx=steady_idx, dt_nd_min=cfg.dt_nd_min,
            nd_dim=len(cfg.params_dict), forcing_idx=cfg.forcing_idx, rescale_idx=cfg.rescale_idx,
            dt_exp=cfg.dt_exp, t_min_exp=cfg.t_min_exp, t_max_exp=cfg.t_max_exp,
            t_scale_bounds=cfg.t_scale_bounds, state_dep_drift=cfg.state_dep_drift,
            chi_mode=True, chi_k_fixed=2, chi_f0=config.CHI_F0,
            chi_freq_bounds=config.CHI_FREQ_BOUNDS, n_vars=cfg.inits_tensor.shape[-1],
            dtype=cfg.hw.dtype, device=cfg.hw.device)
    finally:
        chi_module.peak_freq, chi_module.lock_in_batched = real_peak, real_lock

    assert seen["spont"], "the chi branch never ran"
    assert seen["chi"], "no probes were locked in"
    # A probe may see FEWER samples than the summary statistics -- per-probe durations are a
    # deliberate axis of the training distribution, and the count is recorded in the probe's own
    # logcyc channel so the encoder can discount a short one. It must never see MORE: that is the
    # 2026-07-28 defect, where the spontaneous trace was built by SLICING a clipped fine grid (so it
    # came back short) while the chi path GATHERED to N_points with a clamp replicating the last
    # sample -- the two then described different trace lengths and log(T) recorded a third.
    for batch_i, n_chi in seen["chi"]:
        n_spont = seen["spont"][batch_i]
        assert 0 < n_chi <= n_spont, (
            f"batch {batch_i}: a chi probe saw {n_chi} samples but the summary statistics saw "
            f"{n_spont} -- the fine grid was clipped and the conditioning row is inconsistent")


def test_chi_k_fixed_holds_the_probe_count_for_a_stratified_calibration():
    """``chi_k_fixed`` must pin the per-ROW live-probe count, and the default must NOT.

    WHY THIS EXISTS. SBC has to be stratifiable by probe count, because a pooled SBC over a mixture
    of counts can be flat while each count is miscalibrated in compensating directions. There was no
    lever: ``chi_n_freqs`` was accepted by gen_training_data and never read.

    TWO ways to get this wrong, both silent:
      * fixing k_b but leaving ``_subset_probe_rows`` on. The drive SET would then have K probes while
        individual ROWS kept a random prefix of them, so a "K = 3" stratum would quietly be a mixture
        over 1..3 -- exactly the pooled measurement the stratification exists to avoid.
      * honouring ``chi_n_freqs`` during TRAINING, which is the obvious "fix" for the dead parameter
        and would train a network that has only ever seen one probe count.

    Asserted against the PACKER's own mask rather than against a bare count, because after
    pack_probe_block a masked probe and a pad slot are bitwise identical (a dead slot is exactly 0.0
    in all six channels). Some probes ARE legitimately masked here -- the training draw includes short
    recordings where a 0.03x probe cannot complete two drive cycles -- so "the row has exactly K live
    slots" is not a true invariant at any K. What IS invariant: K probes are simulated, and the row
    keeps every probe the packer marked valid.
    """
    model = "NADROWSKI"
    cfg = cli.make_sim_config(model, VALID_LABELS[VALID_MODELS.index(model)],
                              registry.state_dep_drift(model),
                              str(config.bounds_folder("nadrowski") / "master.txt"))
    cli.load_and_validate_gt(cfg, str(config.cells_folder("nadrowski") / "master_weak.txt"))
    cfg.hw = config.cpu_device()

    class _FixedPrior:
        def __init__(self, theta): self.theta = theta
        def sample(self, shape): return self.theta.expand(shape[0], -1).clone()

    n_grid, steady_idx = 12_000, 500
    t = torch.linspace(0, n_grid * cfg.dt_nd_min, n_grid, dtype=cfg.hw.dtype)
    k_pad, k_fixed = 6, 3

    def _run(**kw):
        """-> (probes simulated per batch, packer-valid count per row, live slots per emitted row)."""
        simulated, valid_rows = [], []
        real_raw, real_block = pipeline_mod.gen_chi_raw, pipeline_mod.gen_chi_block

        def _spy_raw(*a, **k):
            out = real_raw(*a, **k)
            simulated.append(out[0].shape[-1])              # (B, K) chi stack -> K probes simulated
            return out

        def _spy_block(*a, **k):
            block, mask = real_block(*a, **k)
            valid_rows.append(mask.sum(dim=1).clone())      # (B,) live probes BEFORE any subsetting
            return block, mask

        pipeline_mod.gen_chi_raw, pipeline_mod.gen_chi_block = _spy_raw, _spy_block
        try:
            data, _ = pipeline_mod.gen_training_data(
                model, _FixedPrior(cfg.ground_truth_tensor.reshape(1, -1)), None, t,
                run_size=4, n_runs=4, steady_idx=steady_idx, dt_nd_min=cfg.dt_nd_min,
                nd_dim=len(cfg.params_dict), forcing_idx=cfg.forcing_idx, rescale_idx=cfg.rescale_idx,
                dt_exp=cfg.dt_exp, t_min_exp=cfg.t_min_exp, t_max_exp=cfg.t_max_exp,
                t_scale_bounds=cfg.t_scale_bounds, state_dep_drift=cfg.state_dep_drift,
                chi_mode=True, chi_f0=config.CHI_F0, chi_freq_bounds=config.CHI_FREQ_BOUNDS,
                chi_k_pad=k_pad, n_vars=cfg.inits_tensor.shape[-1],
                dtype=cfg.hw.dtype, device=cfg.hw.device, **kw)
        finally:
            pipeline_mod.gen_chi_raw, pipeline_mod.gen_chi_block = real_raw, real_block
        block = data[:, -k_pad * config.CHI_ELEM_W:].reshape(-1, k_pad, config.CHI_ELEM_W)
        live = (block != 0).any(dim=-1).sum(dim=-1)                      # (rows,)
        # Batches are appended in order and concatenated, so these line up row-for-row.
        return simulated, torch.cat(valid_rows), live

    simulated, valid, live = _run(chi_k_fixed=k_fixed)
    assert live.numel(), "no training rows were produced"
    assert int(valid.sum()) > 0, (
        "every probe was masked, so the equality below holds trivially -- this test's geometry is "
        "wrong, not the code's")
    assert set(simulated) == {k_fixed}, (
        f"chi_k_fixed={k_fixed} simulated {sorted(set(simulated))} probes per batch. The count must "
        f"not be drawn: a calibration stratum is the whole point of the flag.")
    assert torch.equal(live, valid), (
        f"chi_k_fixed dropped probes the packer had marked valid: live={live.tolist()} vs "
        f"valid={valid.tolist()}. The per-row subsetting is still running, so a 'K = {k_fixed}' "
        f"stratum is silently a mixture over 1..{k_fixed} -- the pooled measurement it exists to avoid.")

    simulated_p, valid_p, live_p = _run()
    assert len(set(simulated_p)) > 1, (
        "the DEFAULT path simulated one probe count for every batch. K must vary across the training "
        "set -- a fixed count would leave the encoder's K-agnosticism untrained rather than merely "
        "untested.")
    assert not torch.equal(live_p, valid_p), (
        "the DEFAULT path kept every valid probe in every row, so _subset_probe_rows did nothing. "
        "Per-row subsetting is what decouples the probe count from the batch's (t_scale, T) stratum.")

    for bad in (0, k_pad + 1):
        try:
            _run(chi_k_fixed=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"chi_k_fixed={bad} was accepted. Out of 1..chi_k_pad it either asks for more probes "
                f"than the network has slots or for an all-masked observation.")


def test_lock_in_duration_is_capped_at_chi_max_cycles():
    """No probe may be locked in over more than ``chi_max_cycles`` drive cycles -- in the SIMULATED
    path and in the EXPERIMENTAL one, which must agree or the network is fed an observable it was
    not trained on.

    WHY THIS EXISTS. Every instinct about integration says a longer lock-in is a better one; measured
    (measured), |chi| CV runs 0.03 -> 0.63 and driven/undriven SNR 26 -> 2.3 as the
    window grows past ~30 cycles, and re-locking the SAME trace over a shorter prefix reverses it.
    The ceiling is therefore part of the measurement's definition, and it is silent when missing:
    nothing errors, the run simply reproduces posterior_chi_08042026's uninformative failure.

    Asserted on ``logcyc``, the probe's own record of the cycles it saw, because that is both the
    thing the ceiling changes and the channel the encoder uses to weigh a probe -- so a cap that
    failed to move it would be a cap the network cannot see. ``absolute_freqs`` pins the probe
    frequency instead of deriving it from a measured Omega_0, so "cycles" here is arithmetic rather
    than an estimate.
    """
    model = "NADROWSKI"
    cfg = cli.make_sim_config(model, VALID_LABELS[VALID_MODELS.index(model)],
                              registry.state_dep_drift(model),
                              str(config.bounds_folder("nadrowski") / "master.txt"))
    cli.load_and_validate_gt(cfg, str(config.cells_folder("nadrowski") / "master_weak.txt"))
    cfg.hw = config.cpu_device()
    dtype = cfg.hw.dtype

    B, N_points, cap = 2, 4000, 20.0
    steady_idx = 200
    from core.SBI import clock
    t_scale = float(cfg.rescale_params["t_scale"][0])
    clk = clock.frame_clock(cfg.dt_exp, t_scale, N_points, cfg.dt_nd_min, steady_idx, config.CHUNK_LEN)
    nd = cfg.params_tensor[0].reshape(1, -1).expand(B, -1).contiguous()
    rescale = torch.tensor([[v for v, _ in cfg.rescale_params.values()]],
                           dtype=dtype).expand(B, -1).contiguous()
    inits = cfg.inits_tensor.reshape(1, -1).expand(B, -1).contiguous()
    # A DETERMINISTIC Omega_0. peak_freq is the argmax of the rfft, so a pure tone on a bin centre
    # pins it; torch.randn would make Omega_0 the argmax of NOISE -- a different value every run, and
    # the experimental leg below (which checks the probe is in band, a band defined relative to
    # Omega_0) would then pass or fail by coin flip. It did: this test passed standalone and took the
    # suite down on the next full run.
    tt = torch.arange(N_points, dtype=dtype) * cfg.dt_exp
    f0_cell = 668.0 / (N_points * cfg.dt_exp)                    # exactly on rfft bin 668
    x_spont = torch.sin(2 * math.pi * f0_cell * tt).unsqueeze(0).expand(B, -1).contiguous()
    # Half a BIN, not an epsilon: the claim is "peak_freq landed on the intended bin", and the
    # frequency axis is float32, so an exact comparison fails on representation alone.
    assert abs(float(chi_mod.peak_freq(x_spont, cfg.dt_exp)[0]) - f0_cell) < 0.5 / (N_points * cfg.dt_exp), \
        "the synthetic passive trace must pin Omega_0, or the band below is not what it says"
    # Probe at the band's TOP edge: in band by construction, and the most cycles available in band,
    # so the ceiling binds hard (200 cycles at full length, far above the ceiling).
    f_abs = float(cfg.chi_freq_bounds[1]) * f0_cell
    assert f_abs < 0.9 * (0.5 / cfg.dt_exp), "the test probe must stay under Nyquist"

    def _cycles(max_cycles):
        _chi, _u, logcyc, _valid = pipeline_mod.gen_chi_raw(
            model=model, params_nd=nd, rescale=rescale, x_spont_dim=x_spont,
            inits=inits, rescale_idx=cfg.rescale_idx, clock=clk,
            multipliers=torch.tensor([f_abs], dtype=dtype), f0_nd=cfg.chi_f0,
            absolute_freqs=True, resolution_filter=False, max_cycles=max_cycles,
            state_dep_drift=cfg.state_dep_drift, dtype=dtype, device=cfg.hw.device)
        return float(torch.exp(logcyc).max())

    uncapped = _cycles(math.inf)
    assert uncapped > cap, (
        f"the test geometry gives only {uncapped:.1f} cycles uncapped, at or below the {cap:g} "
        f"ceiling -- the assertion below would hold with no cap at all")
    capped = _cycles(cap)
    assert capped <= cap + 1e-6, (
        f"a probe was locked in over {capped:.2f} cycles against a {cap:g}-cycle ceiling. The "
        f"duration ceiling is not being applied in gen_chi_raw, so every caller past it -- training, "
        f"the Fisher rotation, the PPC -- measures a different observable than the ceiling defines.")

    # The EXPERIMENTAL path must apply the same ceiling to a supplied recording, and say that it did:
    # a bench recording is routinely far longer than the ceiling, and silently using a prefix would
    # leave the experimenter believing the whole recording was measured.
    cfg.T_obs = N_points * cfg.dt_exp
    hz = cfg.freq_si_to_cell
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        obs_stats, _data, _t = orchestrator.build_experiment_obs_chi(
            cfg, x_spont[0].clone(), [(x_spont[0].clone(), f_abs / hz)],
            float(cfg.T_obs / cfg.get_unit_conversion_factor("s")), 1.0)
    assert torch.isfinite(obs_stats).all()
    assert any("ceiling" in str(c.message) for c in caught), \
        f"the experimental path truncated silently, or not at all: {[str(c.message) for c in caught]}"


def test_chi_max_cycles_must_clear_the_min_cycles_floor():
    """The floor MASKS a probe and the ceiling SHORTENS it, so a ceiling at or under the floor
    truncates every probe to below the floor and masks the entire set.

    The natural failure without this is `build_experiment_obs_chi` refusing with "none of the
    supplied recordings produced a usable probe" -- true, unhelpful, and pointing at the recordings
    rather than at the two constants that closed on each other. In training it is worse: nothing
    refuses, every chi block is all-pad, and the run trains happily on no susceptibility at all.
    """
    import dataclasses
    model = "NADROWSKI"
    cfg = cli.make_sim_config(model, VALID_LABELS[VALID_MODELS.index(model)],
                              registry.state_dep_drift(model),
                              str(config.bounds_folder("nadrowski") / "master.txt"),
                              chi_mode=True)
    for bad in (config.CHI_MIN_CYCLES, config.CHI_MIN_CYCLES / 2):
        try:
            dataclasses.replace(cfg, chi_max_cycles=bad)
        except ValueError as e:
            assert "CHI_MIN_CYCLES" in str(e), f"the message must name both constants, got: {e}"
        else:
            raise AssertionError(
                f"chi_max_cycles={bad} was accepted against CHI_MIN_CYCLES="
                f"{config.CHI_MIN_CYCLES}: every probe would be masked in every observation.")
    dataclasses.replace(cfg, chi_max_cycles=config.CHI_MIN_CYCLES * 2)      # must not raise


def test_solver_failure_raises_instead_of_killing_the_process():
    """A solver failure must raise SimulationError, not hard-exit.

    ``Simulator.__sols`` used to answer every failure with ``print(...); exit()``. That killed the
    interpreter outright: a CUDA OOM arrived with no traceback, and every caller -- these test
    runners, the GUI's QThreadPool worker, the scripts -- died mid-run with nothing reported.

    Two properties, and the second is the subtle one: an ORDINARY failure must be wrapped (with the
    original preserved as __cause__ so the real traceback survives), while a cooperative cancel must
    still sail straight through. streams.WorkerCancelled derives from BaseException exactly so it
    skips handlers like this one; widening the except would turn every GUI cancel into a spurious
    simulation failure. See
    tests/test_worker_dispatch.py::test_worker_cancelled_passes_through_except_exception for the
    generic version of that contract.
    """
    from core.Solvers import sdeint
    from core.Simulator.simulator import SimulationError
    from core.gui.streams import WorkerCancelled

    model = "NADROWSKI"
    sdd = registry.state_dep_drift(model)
    cfg = cli.make_sim_config(model, VALID_LABELS[VALID_MODELS.index(model)], sdd,
                              str(config.bounds_folder("nadrowski") / "master.txt"))
    cli.load_and_validate_gt(cfg, str(config.cells_folder("nadrowski") / "master_weak.txt"))
    cfg.hw = config.cpu_device()
    n_ch = forcing.n_force_channels(model, cfg.forcing_idx, cfg.inits_tensor.shape[-1])

    def run():
        return pipeline_mod.gen_obs(
            model=model, params=cfg.params_tensor, t=torch.linspace(0, 1.0, 50, dtype=cfg.hw.dtype),
            inits=cfg.inits_tensor, force=torch.zeros((1, n_ch, 50), dtype=cfg.hw.dtype),
            n_segs=1, steady_idx=5, state_dep_drift=sdd, var_idx=0, dt=1.0 / 49,
            dtype=cfg.hw.dtype, device=cfg.hw.device)

    def solver_raising(exc):
        """Stand-in for sdeint.Solver whose methods all raise. The real solver builds its methods as
        closures in __init__, so they are instance attributes -- patch the CLASS, not the function."""
        class _Stub:
            def euler(self, *a, **k): raise exc
            def euler_compiled(self, *a, **k): raise exc
            def heun(self, *a, **k): raise exc
            def heun_compiled(self, *a, **k): raise exc
        return _Stub

    assert run().shape == (1, 1, 45), "the unpatched path must still simulate normally"

    saved = sdeint.Solver
    try:
        sdeint.Solver = solver_raising(torch.OutOfMemoryError("CUDA error: out of memory"))
        try:
            run()
            raise AssertionError("a solver failure must raise, but gen_obs returned normally")
        except SimulationError as e:
            assert isinstance(e.__cause__, torch.OutOfMemoryError), (
                f"the original error must survive as __cause__, got {e.__cause__!r}")
            for token in ("NadrowskiModel", "batch=", "device=", "out of memory"):
                assert token in str(e), f"SimulationError message is missing {token!r}: {e}"

        # ...and a cancel must NOT be converted into one.
        sdeint.Solver = solver_raising(WorkerCancelled())
        try:
            run()
            raise AssertionError("WorkerCancelled was swallowed; the GUI cancel path is broken")
        except WorkerCancelled:
            pass
        except SimulationError as e:
            raise AssertionError(f"a cancel was mis-reported as a simulation failure: {e}")
    finally:
        sdeint.Solver = saved

    # The same wart lived in the built-in subclasses' _set_up_model, which answered a bad cell with
    # print + exit(). The GUI's Simulate panel used to carry an `except SystemExit` translation for
    # exactly that; it has been retired, so construction must raise on its own.
    from core.Simulator.nadrowski_simulator import NadrowskiSimulator
    try:
        NadrowskiSimulator(torch.zeros((1, 3)),              # far too few params -> unbind mismatch
                           torch.zeros((1, n_ch, 2)), cfg.inits_tensor,
                           torch.zeros(2, dtype=cfg.hw.dtype), segs=1, batch_size=1)
        raise AssertionError("a bad simulator construction must raise, not exit()")
    except SimulationError as e:
        assert e.__cause__ is not None, "construction failure must chain the original error"
        assert "construction failed" in str(e), f"unexpected message: {e}"


@pytest.mark.gpu
def test_sim_batch_planning():
    """pipeline._max_sim_batch decides whether a simulation batch has to be split. It is pure
    arithmetic and it is where the subtle bugs live, so pin the behaviour directly."""
    plan = pipeline_mod._max_sim_batch
    cpu, cuda = torch.device("cpu"), torch.device("cuda")
    f32 = torch.float32
    kw = dict(n_fine=300_000, steady_idx=4_000, n_vars=3, n_ch=1, n_out=1, dtype=f32)

    # CPU (and a batch of one) never splits -- the guard is a CUDA memory guard.
    assert plan(batch_size=2048, device=cpu, **kw) == 2048
    assert plan(batch_size=1, device=cpu, **kw) == 1
    if not torch.cuda.is_available():
        return

    got = plan(batch_size=2048, device=cuda, **kw)
    assert 1 <= got <= 2048, f"planned chunk {got} out of range"
    assert got == 2048 or (got & (got - 1)) == 0, (
        f"a split chunk must be a power of two so the solver reuses shapes, got {got}")
    assert got == 2048 or got >= 256, f"a split chunk must not go below the floor, got {got}"

    # A geometry that cannot possibly fit must NOT be ground down to a sliver: splitting cannot
    # rescue it, so the planner hands the batch back unchanged and lets it fail loudly.
    huge = plan(batch_size=2048, device=cuda, n_fine=300_000, steady_idx=0,
                n_vars=64, n_ch=64, n_out=64, dtype=f32)
    assert huge == 2048, f"an unfittable geometry must be returned unsplit, got {huge}"

    # A tiny geometry always fits whole -- the guard must be invisible in the common case.
    assert plan(batch_size=2048, device=cuda, n_fine=1_000, steady_idx=100,
                n_vars=3, n_ch=1, n_out=1, dtype=f32) == 2048


def _oom_gen_obs_setup():
    """(kwargs for gen_obs at batch 8) -- the same CPU config the split test uses."""
    model, B, n = "NADROWSKI", 8, 80
    sdd = registry.state_dep_drift(model)
    cfg = cli.make_sim_config(model, VALID_LABELS[VALID_MODELS.index(model)], sdd,
                              str(config.bounds_folder("nadrowski") / "master.txt"))
    cli.load_and_validate_gt(cfg, str(config.cells_folder("nadrowski") / "master_weak.txt"))
    cfg.hw = config.cpu_device()
    inits = cfg.inits_tensor.expand(B, -1).contiguous()
    n_ch = forcing.n_force_channels(model, cfg.forcing_idx, inits.shape[-1])
    return dict(model=model, params=cfg.params_tensor.expand(B, -1).contiguous(),
                t=torch.linspace(0, 1.0, n, dtype=cfg.hw.dtype), inits=inits,
                force=torch.zeros((B, n_ch, n), dtype=cfg.hw.dtype),
                n_segs=1, steady_idx=10, state_dep_drift=sdd, batch_size=B, dt=1.0 / (n - 1),
                var_idx=0, dtype=cfg.hw.dtype, device=cfg.hw.device)


def _flaky_gen_obs_one(fail_at_or_above, widths):
    """Stand-in for _gen_obs_one that raises a REALISTIC OOM above a width and delegates below it.

    Reports the width it was asked for via params.shape[0] rather than the positional batch_size arg:
    gen_obs' own contract is that dim 0 of params IS the batch, so this cannot drift with the
    signature. The raised error is shaped exactly like the real one -- a torch.AcceleratorError (the
    RAW DRIVER form, which is what the 2026-08 retrain actually died with) wrapped in SimulationError
    by Simulator.__sols -- so the test exercises _is_oom's chain walk, not a convenient stub.
    """
    from core.Simulator.simulator import SimulationError
    real = pipeline_mod._gen_obs_one

    def stub(*a, **k):
        b = a[1].shape[0]
        widths.append(b)
        if b >= fail_at_or_above:
            try:
                raise torch.AcceleratorError("CUDA error: out of memory")
            except RuntimeError as e:
                raise SimulationError(
                    f"NadrowskiModel euler_compiled failed after 50 steps (batch={b}, segs=1, "
                    f"device=cpu, dtype=torch.float32): AcceleratorError: CUDA error: out of memory"
                ) from e
        return real(*a, **k)
    return stub


def test_gen_obs_halves_the_batch_on_an_oom_instead_of_dying():
    """A CUDA OOM must be answered by RE-RUNNING that chunk at half the batch, not by killing a run.

    The predictive guard cannot prevent this on a shared card: it budgets from
    torch.cuda.mem_get_info(), and on Windows/WDDM that reports other processes' EVICTABLE surfaces as
    free -- measured 15037 MiB against nvidia-smi's 5814 MiB at one instant on the 2026-08 box, an
    overstatement of 9.2 GiB. The plan is a hint; this retry is the mechanism. Forced on CPU by
    patching _gen_obs_one, so halving, stitching and reporting are all exercised without a GPU.
    """
    widths, saved, floor = [], pipeline_mod._gen_obs_one, pipeline_mod._MIN_SIM_CHUNK
    try:
        pipeline_mod._MIN_SIM_CHUNK = 1              # module-level, so _gen_obs_retry re-reads it
        pipeline_mod._gen_obs_one = _flaky_gen_obs_one(4, widths)     # 8 and 4 fail; 2 succeeds
        out = pipeline_mod.gen_obs(**_oom_gen_obs_setup())
    finally:
        pipeline_mod._gen_obs_one, pipeline_mod._MIN_SIM_CHUNK = saved, floor

    assert out.shape == (1, 8, 70), f"retried gen_obs returned {tuple(out.shape)}"
    assert torch.isfinite(out).all(), "retried gen_obs produced non-finite values"
    # Depth-first halving, and chunks that ALREADY SUCCEEDED are never recomputed.
    assert widths == [8, 4, 2, 2, 4, 2, 2], f"unexpected retry ladder {widths}"


def test_gen_obs_stops_halving_at_the_floor_and_re_raises_the_original():
    """The retry is BOUNDED. At the floor it must give up and re-raise the real SimulationError with
    its __cause__ intact -- grinding a 5000-batch round out a few rows at a time takes days, and a
    CUDA context that a sticky error has already killed must cost a few fast failures, not a hang."""
    from core.Simulator.simulator import SimulationError
    widths, saved, floor = [], pipeline_mod._gen_obs_one, pipeline_mod._MIN_SIM_CHUNK
    try:
        pipeline_mod._MIN_SIM_CHUNK = 2
        pipeline_mod._gen_obs_one = _flaky_gen_obs_one(0, widths)     # every width OOMs
        try:
            pipeline_mod.gen_obs(**_oom_gen_obs_setup())
            raise AssertionError("an unrecoverable OOM must still raise")
        except SimulationError as e:
            assert isinstance(e.__cause__, torch.AcceleratorError), \
                f"the driver error must survive as __cause__, got {e.__cause__!r}"
    finally:
        pipeline_mod._gen_obs_one, pipeline_mod._MIN_SIM_CHUNK = saved, floor
    assert widths == [8, 4, 2], f"halving must stop at the floor, got {widths}"


def test_oom_detection_covers_the_allocator_and_the_raw_driver_form():
    """torch.OutOfMemoryError and torch.AcceleratorError both derive DIRECTLY from RuntimeError and
    NEITHER subclasses the other, so no single isinstance() covers both. The 2026-07-28 cuFFT leak and
    the 2026-08 chi retrain BOTH produced the driver form -- a predicate that only knew
    torch.OutOfMemoryError would have retried on neither."""
    from core.Simulator.simulator import SimulationError
    is_oom = pipeline_mod._is_oom
    assert is_oom(torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert is_oom(torch.AcceleratorError("CUDA error: out of memory"))
    try:                                              # how it actually arrives: wrapped by the solver
        try:
            raise torch.AcceleratorError("CUDA error: out of memory")
        except RuntimeError as e:
            raise SimulationError("NadrowskiModel euler_compiled failed after 81616 steps") from e
    except SimulationError as e:
        assert is_oom(e), "an OOM wrapped by Simulator.__sols must still be recognised"
    # ...and must NOT fire on ordinary failures, or a real bug becomes a silent retry loop.
    assert not is_oom(RuntimeError("shape '[2, 3]' is invalid for input of size 5"))
    assert not is_oom(ValueError("bounds are out of order"))


def test_a_cancel_is_not_mistaken_for_an_oom_and_retried():
    """A cooperative cancel must reach Worker.run untouched -- not be read as a resource problem and
    re-run at ever-smaller widths. WorkerCancelled derives from BaseException exactly so it slips
    past `except RuntimeError`; this pins that the RETRY layer honours that, not just __sols."""
    from core.gui.streams import WorkerCancelled
    calls, saved = [], pipeline_mod._gen_obs_one

    def cancelling(*a, **k):
        calls.append(a[1].shape[0])
        raise WorkerCancelled()
    try:
        pipeline_mod._gen_obs_one = cancelling
        try:
            pipeline_mod.gen_obs(**_oom_gen_obs_setup())
            raise AssertionError("WorkerCancelled was swallowed; the GUI cancel path is broken")
        except WorkerCancelled:
            pass
    finally:
        pipeline_mod._gen_obs_one = saved
    assert calls == [8], f"a cancel must not be retried, but the batch was re-run: {calls}"


def test_the_memory_budget_learns_from_an_oom_and_recovers():
    """The learned cap is the fix for a free-memory reading that Windows overstates by the size of the
    desktop. It must tighten below what just failed, and must climb back afterwards -- a card that was
    busy when the first OOM landed may be idle an hour later, and a run throttled to that one moment
    for days would be the wrong kind of safe."""
    saved_cap, saved_clean = pipeline_mod._BUDGET_CAP_ELEMENTS, pipeline_mod._budget_clean_runs
    try:
        pipeline_mod._BUDGET_CAP_ELEMENTS, pipeline_mod._budget_clean_runs = None, 0
        assert pipeline_mod._budget_cap() == math.inf, "no cap until something has actually failed"

        pipeline_mod._budget_note_oom(1_000_000)
        assert pipeline_mod._budget_cap() == 800_000, pipeline_mod._budget_cap()
        pipeline_mod._budget_note_oom(2_000_000)      # a LARGER failure must not loosen the cap
        assert pipeline_mod._budget_cap() == 800_000, "the cap must be a running minimum"
        pipeline_mod._budget_note_oom(500_000)
        assert pipeline_mod._budget_cap() == 400_000, "a smaller failure must tighten it further"

        for _ in range(pipeline_mod._BUDGET_RECOVER_AFTER - 1):
            pipeline_mod._budget_note_ok()
        assert pipeline_mod._budget_cap() == 400_000, "must not probe upward before the run of successes"
        pipeline_mod._budget_note_ok()
        assert pipeline_mod._budget_cap() > 400_000, "the cap must recover once the card settles"

        pipeline_mod._budget_note_oom(100_000)        # a fresh OOM resets the success counter
        assert pipeline_mod._budget_clean_runs == 0

        # A batch that SPLIT must still count as clean, and this is the deadlock the first cut had:
        # once an OOM tightens the cap, the tighter cap makes _max_sim_batch split every subsequent
        # batch, so if recovery were keyed on un-split batches no batch would ever count and the cap
        # could never climb back for the remaining days of the run.
        saved_planner = pipeline_mod._max_sim_batch
        try:
            pipeline_mod._max_sim_batch = lambda batch_size, *a, **k: 3      # force a split on CPU
            pipeline_mod._budget_clean_runs = 0
            pipeline_mod.gen_obs(**_oom_gen_obs_setup())
            assert pipeline_mod._budget_clean_runs == 1, \
                "a split batch must count toward recovery, or the cap deadlocks once it tightens"
        finally:
            pipeline_mod._max_sim_batch = saved_planner
    finally:
        pipeline_mod._BUDGET_CAP_ELEMENTS, pipeline_mod._budget_clean_runs = saved_cap, saved_clean


def _oom_at(width, seen):
    """A fake `fn(lo, hi)` for _rows_with_oom_retry: OOMs at or above `width`, else returns its rows.

    Raises the realistic shape -- a torch.AcceleratorError (the RAW DRIVER form, which is what both
    the 2026-08-10 and 2026-08-11 retrains actually produced) wrapped in SimulationError -- so the
    chain walk in _is_oom is exercised rather than a convenient stub.
    """
    from core.Simulator.simulator import SimulationError

    def fn(lo, hi):
        seen.append((lo, hi))
        if hi - lo >= width:
            try:
                raise torch.AcceleratorError("CUDA error: out of memory")
            except RuntimeError as e:
                raise SimulationError("chi batch failed: AcceleratorError: CUDA error: out of "
                                      "memory") from e
        return torch.arange(lo, hi, dtype=torch.float32).unsqueeze(1).repeat(1, 3)
    return fn


def test_batch_level_retry_halves_the_rows_and_reconstructs_the_batch():
    """The OUTER retry, for OOMs that never reach the simulator-level one.

    This is the gap that killed the 2026-08-11 retrain: a bare "CUDA error: out of memory" right
    after gen_chi_block's mask warning -- inside the batch, outside _gen_obs_one. Everything in a chi
    batch that is NOT the solver is unguarded and linear in rows (the zero-drive tensor, the per-probe
    force rebuilt K times, the (rows, N_points) int64 gather index, x_spont_dim, gen_stats), so
    halving the ROWS is what sheds them.

    Reconstruction is the load-bearing assertion, not the ladder: a retried batch must be the batch
    that would have been produced, in the same order, or the training set silently acquires a
    duplicated or reordered stratum.
    """
    seen = []
    saved = pipeline_mod._MIN_SIM_CHUNK
    try:
        pipeline_mod._MIN_SIM_CHUNK = 1
        out = pipeline_mod._rows_with_oom_retry(
            _oom_at(4, seen), 0, 8, per_row_elements=10, device=torch.device("cpu"))
    finally:
        pipeline_mod._MIN_SIM_CHUNK = saved
    assert seen == [(0, 8), (0, 4), (0, 2), (2, 4), (4, 8), (4, 6), (6, 8)], seen
    assert torch.equal(out, torch.arange(0, 8, dtype=torch.float32).unsqueeze(1).repeat(1, 3)), \
        "a retried batch must reconstruct the unsplit batch exactly, in order"


def test_batch_level_retry_stops_at_the_floor_and_lets_a_cancel_through():
    """Bounded, and narrow. Two failure modes in one test because they share a harness.

    FLOOR: at _MIN_SIM_CHUNK it must re-raise the real error with __cause__ intact rather than grind
    a multi-thousand-batch round out a handful of rows at a time.

    CANCEL: WorkerCancelled derives from BaseException precisely so it slips past `except
    RuntimeError`. If the outer retry swallowed it, a GUI cancel would become a retry storm that
    re-runs the batch at ever-smaller widths instead of stopping.
    """
    from core.Simulator.simulator import SimulationError
    from core.gui.streams import WorkerCancelled

    seen, saved = [], pipeline_mod._MIN_SIM_CHUNK
    try:
        pipeline_mod._MIN_SIM_CHUNK = 2
        try:
            pipeline_mod._rows_with_oom_retry(_oom_at(0, seen), 0, 8, per_row_elements=10,
                                              device=torch.device("cpu"))
            raise AssertionError("an unrecoverable OOM must still raise")
        except SimulationError as e:
            assert isinstance(e.__cause__, torch.AcceleratorError), repr(e.__cause__)
    finally:
        pipeline_mod._MIN_SIM_CHUNK = saved
    assert seen == [(0, 8), (0, 4), (0, 2)], f"halving must stop at the floor, got {seen}"

    calls = []

    def cancelling(lo, hi):
        calls.append((lo, hi))
        raise WorkerCancelled()
    try:
        pipeline_mod._rows_with_oom_retry(cancelling, 0, 8, per_row_elements=10,
                                          device=torch.device("cpu"))
        raise AssertionError("WorkerCancelled was swallowed; the GUI cancel path is broken")
    except WorkerCancelled:
        pass
    assert calls == [(0, 8)], f"a cancel must not be retried, but the batch was re-run: {calls}"


def test_gen_training_data_recovers_from_an_oom_outside_the_simulator():
    """The WIRING of the batch-level retry, end to end through a real gen_training_data call.

    The driver is tested separately with a fake fn; this is the half where a bug would actually live,
    because the closure has to slice ~30 batch-level names down to its row range and any one of them
    left at full width breaks the batch. That is not hypothetical: `inits` is passed POSITIONALLY to
    gen_chi_block, so it survived the keyword-based slicing sweep and surfaced here as "Batch size: 2
    cannot differ from dim 0 of parameters tensor" -- loudly, but only because the simulator happens
    to cross-validate those two. A name that broadcast instead would have produced plausible, wrong
    training rows.

    gen_stats is the thing patched to fail because it sits INSIDE the closure and OUTSIDE
    _gen_obs_one, which is precisely the gap the 2026-08-11 retrain died in.
    """
    from core.Simulator.simulator import SimulationError
    model = "NADROWSKI"
    cfg = cli.make_sim_config(model, VALID_LABELS[VALID_MODELS.index(model)],
                              registry.state_dep_drift(model),
                              str(config.bounds_folder("nadrowski") / "master.txt"))
    cli.load_and_validate_gt(cfg, str(config.cells_folder("nadrowski") / "master_weak.txt"))
    cfg.hw = config.cpu_device()

    class _FixedPrior:
        def __init__(self, theta): self.theta = theta
        def sample(self, shape): return self.theta.expand(shape[0], -1).clone()

    n_grid, steady_idx, run_size = 12_000, 500, 4
    t = torch.linspace(0, n_grid * cfg.dt_nd_min, n_grid, dtype=cfg.hw.dtype)
    real_stats, saved_floor = pipeline_mod.gen_stats, pipeline_mod._MIN_SIM_CHUNK

    def flaky(x_spont, *a, **k):
        if x_spont.shape[0] > run_size // 2:
            try:
                raise torch.AcceleratorError("CUDA error: out of memory")
            except RuntimeError as e:
                raise SimulationError("gen_stats: AcceleratorError: CUDA error: out of memory") from e
        return real_stats(x_spont, *a, **k)

    try:
        pipeline_mod.gen_stats, pipeline_mod._MIN_SIM_CHUNK = flaky, 1
        # Seeded AND forked: _batch_schedule draws its Sobol schedule from the global RNG and raises
        # when a 6-candidate draw fits none of the fine-grid ceiling. Which draw that is depends on
        # every test that ran before, so under pytest's definition order this failed deterministically
        # where the old sorted-order runner happened to pass. Any seed whose draws fit works;
        # fork_rng leaves the global stream as it found it for the tests after this one.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            data, thetas = pipeline_mod.gen_training_data(
                model, _FixedPrior(cfg.ground_truth_tensor.reshape(1, -1)), None, t,
                run_size=run_size, n_runs=2, steady_idx=steady_idx, dt_nd_min=cfg.dt_nd_min,
                nd_dim=len(cfg.params_dict), forcing_idx=cfg.forcing_idx, rescale_idx=cfg.rescale_idx,
                dt_exp=cfg.dt_exp, t_min_exp=cfg.t_min_exp, t_max_exp=cfg.t_max_exp,
                t_scale_bounds=cfg.t_scale_bounds, state_dep_drift=cfg.state_dep_drift,
                chi_mode=True, chi_f0=config.CHI_F0, chi_freq_bounds=config.CHI_FREQ_BOUNDS,
                chi_k_pad=4, chi_max_cycles=config.CHI_MAX_CYCLES,
                n_vars=cfg.inits_tensor.shape[-1], dtype=cfg.hw.dtype, device=cfg.hw.device)
    finally:
        pipeline_mod.gen_stats, pipeline_mod._MIN_SIM_CHUNK = real_stats, saved_floor

    assert data.shape[0] == 2 * run_size, f"the retry lost or duplicated rows: {tuple(data.shape)}"
    assert thetas.shape[0] == 2 * run_size, tuple(thetas.shape)
    assert torch.isfinite(data).all(), "a retried batch produced non-finite conditioning"


def _zscore_recorder(monkeypatch):
    """Stand a recorder in for sbi's z-scoring check in every place the cap looks for it: sbiutils,
    npe_base's own binding and the train module's import-time resolution. All three, because the cap
    finds its targets by IDENTITY against that resolution, so a recorder in only some of them would
    make the test fail for its own reasons rather than the code's."""
    import sbi.utils.sbiutils as sbiutils
    from sbi.inference.trainers.npe import npe_base
    from core.SBI import train as train_mod

    name = train_mod._ZSCORE_CHECK_NAME
    assert getattr(npe_base, name) is getattr(sbiutils, name) is train_mod._ZSCORE_CHECK, \
        "npe_base no longer holds its own binding of the check; re-check how the cap must reach it"
    seen = []

    def recorder(x, *args, **kwargs):
        seen.append((x.shape[0], args, kwargs))

    for mod in (sbiutils, npe_base):
        monkeypatch.setattr(mod, name, recorder)
    monkeypatch.setattr(train_mod, "_ZSCORE_CHECK", recorder)
    return npe_base, name, seen


def test_zscore_check_is_capped_and_reaches_sbis_own_binding(monkeypatch):
    """sbi calls its z-scoring check UNCONDITIONALLY on the full training tensor.

    In sbi 0.26 it is ``warn_if_invalid_for_zscoring``: a per-column standard deviation, then
    ``torch.quantile`` over the whole table and a full boolean outlier mask. At the retrain's size
    (20.48M x 122) that is a sorted copy of the table on a host already holding the training data,
    and torch refuses the quantile outright beyond 2**24 rows, after the whole generation. A strided
    subsample keeps the check at a fraction of the cost.

    The cap has to reach npe_base's OWN binding: it imports the function by name, so its call resolves
    against npe_base's globals and patching sbiutils alone would change nothing. It must also pass on
    exactly what sbi passed: a positional default forwarded by mistake would land in the check's
    outlier factor and flag almost every column.
    """
    npe_base, name, seen = _zscore_recorder(monkeypatch)
    recorder = getattr(npe_base, name)
    with pipeline_mod._capped_zscore_check(max_rows=1000):
        assert getattr(npe_base, name) is not recorder, \
            "the cap did not reach npe_base's binding -- it would be a no-op in the real call"
        getattr(npe_base, name)(torch.zeros(10_000, 4))
        getattr(npe_base, name)(torch.zeros(10_000, 4), outlier_iqr_factor=5.0)
    assert seen == [(1000, (), {}), (1000, (), {"outlier_iqr_factor": 5.0})], seen
    # Restored even when the block raises -- otherwise one failed run leaves sbi monkeypatched for
    # every later panel and script in the process.
    with pytest.raises(RuntimeError):
        with pipeline_mod._capped_zscore_check(max_rows=1000):
            raise RuntimeError("boom")
    assert getattr(npe_base, name) is recorder


def test_zscore_check_is_skipped_when_the_embedding_owns_its_standardization(monkeypatch):
    """In chi mode the embedding standardizes its own input and sbi z-scores nothing
    (``z_score_x="none"``), so sbi's check is inapplicable there: its constant-column and outlier
    warnings would describe a scaling that never happens. The retrain trains in chi mode."""
    npe_base, name, seen = _zscore_recorder(monkeypatch)
    with pipeline_mod._capped_zscore_check(skip=True):
        getattr(npe_base, name)(torch.zeros(10_000, 4))
    assert seen == [], seen


def test_zscore_check_is_resolved_when_the_pipeline_is_imported():
    """The check's name is looked up when ``core.SBI.train`` is imported, so an sbi that renamed it
    again fails when the pipeline loads, before any simulation, not at the end of a generation."""
    import sbi.utils.sbiutils as sbiutils
    from core.SBI import train as train_mod
    assert train_mod._ZSCORE_CHECK_NAME == "warn_if_invalid_for_zscoring"
    assert train_mod._ZSCORE_CHECK is getattr(sbiutils, train_mod._ZSCORE_CHECK_NAME)
    assert train_mod._ZSCORE_CHECK_MAX_ROWS <= 2 ** 24


def test_zscore_check_refuses_to_load_without_the_function_it_caps():
    """Run in a FRESH interpreter, with the check deleted from sbi before ``core.SBI.train`` loads:
    the import must fail at once, naming the function and sbi's version. Without the guard the cap's
    scan would find nothing to patch and the full-size check would run, and fail, after a generation."""
    import subprocess
    code = ("import sbi, sbi.utils.sbiutils as s\n"
            "del s.warn_if_invalid_for_zscoring\n"
            "import core.SBI.pipeline\n")
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(Path(__file__).resolve().parents[1]),
                       env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0, "core.SBI.train loaded without the check it caps"
    assert "ImportError" in r.stderr and "warn_if_invalid_for_zscoring" in r.stderr, r.stderr[-2000:]
    import sbi
    assert sbi.__version__ in r.stderr, r.stderr[-2000:]


def test_zscore_check_never_hands_sbi_more_than_two_to_the_24_rows(monkeypatch):
    """torch.quantile refuses a reduced dimension longer than 2**24 rows, so the cap clamps any larger
    ``max_rows`` to that. A zero-width tensor carries the row count at no memory cost."""
    npe_base, name, seen = _zscore_recorder(monkeypatch)
    with pipeline_mod._capped_zscore_check(max_rows=2 ** 30):
        getattr(npe_base, name)(torch.empty(2 ** 24 + 1, 0))
    assert len(seen) == 1 and seen[0][0] <= 2 ** 24, seen


class _OwnsStandardization(torch.nn.Identity):
    """An embedding that standardizes its own input, as the chi encoder does: sbi then z-scores
    nothing. One parameter, so sbi's device check has something to read."""
    owns_standardization = True
    standardization_fitted = True

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))


def test_train_nn_skips_the_zscore_check_exactly_when_the_embedding_owns_its_standardization(
        tmp_path, monkeypatch):
    """The skip is wired at train_nn's call, not only in the context manager: a plain embedding runs
    the check once, on the toy's 64 rows; an owning one, as in chi mode, never reaches it."""
    run = _toy_training(tmp_path, monkeypatch)
    _npe_base, _name, seen = _zscore_recorder(monkeypatch)
    run()
    assert [c[0] for c in seen] == [64], seen
    seen.clear()
    run(embedding=_OwnsStandardization())
    assert seen == [], seen


def test_train_nn_releases_its_own_copy_of_the_training_data_before_the_fit(tmp_path, monkeypatch):
    """sbi copies the training data when it is handed it, and keeps its copies through the fit. At the
    retrain's size each copy is about 9.3 GiB on a 63 GiB host, so train_nn drops its own reference as
    soon as sbi has the data: by the time the fit starts, the generated tensor must be gone."""
    import gc
    from sbi.inference import SNPE

    run = _toy_training(tmp_path, monkeypatch)
    alive_at_fit = []
    real_train = SNPE.train

    def watching_train(self, *args, **kwargs):
        gc.collect()
        alive_at_fit.append(any(ref() is not None for ref in run.generated))
        return real_train(self, *args, **kwargs)

    monkeypatch.setattr(SNPE, "train", watching_train)
    run()
    assert alive_at_fit == [False], "train_nn still holds the generated training data during the fit"


def test_split_gen_obs_concatenates_correctly():
    """When the guard does split, gen_obs must stitch the chunks back into one batch -- including a
    ragged final chunk. Forced on CPU (where the guard never fires on its own) by patching the
    planner, so the concatenation logic is exercised without needing a GPU."""
    saved = pipeline_mod._max_sim_batch
    try:
        pipeline_mod._max_sim_batch = lambda batch_size, *a, **k: 3      # 8 -> 3 + 3 + 2
        model, B, n = "NADROWSKI", 8, 80
        sdd = registry.state_dep_drift(model)
        cfg = cli.make_sim_config(model, VALID_LABELS[VALID_MODELS.index(model)], sdd,
                                  str(config.bounds_folder("nadrowski") / "master.txt"))
        cli.load_and_validate_gt(cfg, str(config.cells_folder("nadrowski") / "master_weak.txt"))
        cfg.hw = config.cpu_device()
        params = cfg.params_tensor.expand(B, -1).contiguous()
        inits = cfg.inits_tensor.expand(B, -1).contiguous()
        n_ch = forcing.n_force_channels(model, cfg.forcing_idx, inits.shape[-1])
        out = pipeline_mod.gen_obs(model=model, params=params,
                                   t=torch.linspace(0, 1.0, n, dtype=cfg.hw.dtype), inits=inits,
                                   force=torch.zeros((B, n_ch, n), dtype=cfg.hw.dtype),
                                   n_segs=1, steady_idx=10, state_dep_drift=sdd, batch_size=B, dt=1.0 / (n - 1),
                                   var_idx=0, dtype=cfg.hw.dtype, device=cfg.hw.device)
        assert out.shape == (1, B, n - 10), f"split gen_obs returned {tuple(out.shape)}"
        assert torch.isfinite(out).all(), "split gen_obs produced non-finite values"
    finally:
        pipeline_mod._max_sim_batch = saved


@pytest.mark.gpu
def test_cufft_plan_cache_is_cleared_between_training_batches():
    """cuFFT caches one plan per distinct transform SHAPE, allocated OUTSIDE PyTorch's caching
    allocator -- so torch.cuda.empty_cache() cannot reclaim it and exhaustion surfaces as a raw driver
    cudaErrorMemoryAllocation. N_points_k changes every training batch, so cross-batch reuse is zero
    and the default 4096-entry cache would accumulate ~2 MB apiece until it OOMs mid-run."""
    import ast as _ast, inspect as _inspect, textwrap as _textwrap

    # The clear moved into pipeline._release_device_memory (2026-08-27), so this asks the question
    # structurally rather than by grepping for a literal that a refactor can move: gen_training_data
    # must reach the release, and must NOT be the caller that turns the plan clear off. That flag
    # exists for the HOT loops -- gen_stats' sub-batches and gen_chi_raw's probes, where the whole
    # point is intra-batch plan reuse -- and using it here would silently reinstate the leak.
    fn = _ast.parse(_textwrap.dedent(_inspect.getsource(pipeline_mod.gen_training_data)))
    calls = [n for n in _ast.walk(fn)
             if isinstance(n, _ast.Call) and getattr(n.func, "id", None) == "_release_device_memory"]
    assert calls, ("gen_training_data must release device memory per batch through "
                   "_release_device_memory; empty_cache() alone does NOT free the cuFFT plans")
    assert any(not any(k.arg == "plans" and getattr(k.value, "value", None) is False
                       for k in c.keywords) for c in calls), (
        "gen_training_data's per-batch release passes plans=False, so the cuFFT plan cache is never "
        "cleared: N_points_k changes every batch, cross-batch reuse is zero, and ~2 MB per signature "
        "accumulates until the run dies on a raw driver cudaErrorMemoryAllocation")

    if not torch.cuda.is_available():
        return                                       # mechanism check below is CUDA-only
    cache = torch.backends.cuda.cufft_plan_cache
    cache.clear()
    for n in (4096, 4097, 5003, 6151):               # distinct lengths -> distinct plans
        chi_mod.peak_freq(torch.randn(8, n, device="cuda"), 1e-3)
    assert cache.size > 0, "expected distinct transform lengths to mint distinct cuFFT plans"
    # END TO END: the helper itself must really free them, which is the property the structural
    # check above can only point at. This is what the old literal-string assertion stood in for.
    pipeline_mod._release_device_memory(torch.device("cuda"))
    assert cache.size == 0, "_release_device_memory did not release the cached cuFFT plans"


def test_summary_statistics_rejects_a_non_uniform_dt():
    """A per-sample dt must be REFUSED, not silently averaged.

    Every frequency axis, ACF decay time and Group-G lock-in phase shares ONE grid built from a single
    scalar. `gen_stats` genuinely accepts and sub-batches a (B,) dt, so the feature looked supported
    while `SummaryStatistics` quietly took the mean -- a value correct for no row in the batch.
    A UNIFORM tensor is still accepted (that is what the live callers pass) and must be identical to
    passing the scalar.
    """
    from core.SBI.statistics import SummaryStatistics

    B, n, dt = 4, 256, 1e-3
    torch.manual_seed(0)
    x = torch.randn(B, n)
    zero = torch.zeros(B)

    scalar = SummaryStatistics(x, x, dt, zero, zero, zero)
    uniform = SummaryStatistics(x, x, torch.full((B,), dt), zero, zero, zero)
    # Approximate, not exact: a float32 tensor cannot hold 1e-3 exactly, so the tensor path yields
    # 0.0010000000474974513 where the Python scalar is 0.001. That gap is the dtype, not the logic
    # (the previous .mean().item() had it too).
    assert abs(uniform.dt - scalar.dt) <= 1e-7 * scalar.dt, \
        f"a uniform dt tensor must match the scalar: {uniform.dt!r} vs {scalar.dt!r}"

    bad = torch.full((B,), dt)
    bad[2] = dt * 2.0
    try:
        SummaryStatistics(x, x, bad, zero, zero, zero)
        raise AssertionError("a non-uniform per-sample dt must raise, but was accepted")
    except ValueError as e:
        assert "non-uniform" in str(e), f"unexpected message: {e}"


def test_nadrowski_compiled_step_matches_eager_and_keeps_its_arity():
    """The JIT fast path must stay in lockstep with the eager model.

    euler_compiled splats compiled_params() POSITIONALLY into compiled_step, and every entry is a
    same-shaped tensor -- so an inserted, dropped or reordered parameter mis-binds silently: wrong
    physics, no error. That path is selected only on CUDA in a real run, and the other CPU tests that
    call it (test_each_compiled_step_follows_its_models_registered_noise_flag here, and
    test_compiled_step_matches_eager in tests/test_user_models.py for user models) compare whole
    trajectories, not this arity, so a break here would ship straight into a multi-hour GPU run.
    torch.jit.script compiles on CPU, so the contract is checkable here.
    """
    import math as _math
    from core.Models.nadrowski_model import NadrowskiModel, _nadrowski_compiled_step

    B, d, T = 6, 3, 4
    col = lambda v: torch.full((B,), float(v))                     # noqa: E731
    m = NadrowskiModel(k=col(0.3), lam=col(10.0), f=col(0.5), tau=col(0.01), tau_c=col(0.001),
                       s=col(0.6), delta_e=col(1.0), beta=col(1.5), n=col(50.0), temp=col(1.2),
                       force=torch.zeros(B, 1, T), batch_size=B)

    # compiled_step(x, force_step, dW, *params, dt, sqrt_dt) -> 5 non-param inputs
    n_in = len(list(_nadrowski_compiled_step.graph.inputs()))
    assert len(m.compiled_params()) == n_in - 5, (
        f"compiled_params() has {len(m.compiled_params())} entries but compiled_step takes "
        f"{n_in - 5} between dW and dt -- the positional splat would mis-bind parameters")

    torch.manual_seed(1)
    x, dW = torch.randn(B, d), torch.randn(B, d)
    dt = 1e-4
    force_step = torch.zeros(B, 1)
    # the step and its root are (batch, 1) tensors, one value per row, each rounded once from the double
    dt_t, sq_t = torch.full((B, 1), dt), torch.full((B, 1), _math.sqrt(dt))
    got = _nadrowski_compiled_step(x, force_step, dW, *m.compiled_params(), dt_t, sq_t)
    want = x + m.f_pure(x, force_step) * dt_t + m.g(x) * dW * sq_t
    assert torch.equal(got, want), \
        f"compiled step diverged from eager by {(got - want).abs().max().item():g}"
    # the tensor step computes exactly what a step given as two floats computes
    assert torch.equal(want, x + m.f_pure(x, force_step) * dt + m.g(x) * dW * _math.sqrt(dt))


def test_each_compiled_step_follows_its_models_registered_noise_flag():
    """The registry's noise flag and each model's compiled step describe ONE noise law.

    The flag says whether a model's noise depends on its state. The step-by-step solver reads it to
    decide whether to evaluate the noise once or on every step; the compiled solver ignores it,
    because each model's compiled step computes its own noise inline. So the two could drift apart
    unseen: a card run would follow the compiled step and a CPU run the flag. Here both solvers run
    each built-in model with a compiled step, from one seed and with live noise, and must integrate
    the same trajectory."""
    from core.Models.hopf_model import HopfModel
    from core.Models.nadrowski_model import NadrowskiModel

    B, T = 6, 40
    col = lambda v: torch.full((B,), float(v))                     # noqa: E731
    makers = {
        "NADROWSKI": (lambda: NadrowskiModel(
            k=col(0.3), lam=col(10.0), f=col(0.5), tau=col(0.05), tau_c=col(0.5), s=col(0.6),
            delta_e=col(1.0), beta=col(1.5), n=col(50.0), temp=col(1.2),
            force=torch.zeros(B, 1, T), batch_size=B), 3),
        "HOPF": (lambda: HopfModel(col(0.2), col(0.5), col(0.3), col(0.4),
                                   torch.zeros(B, 2, T), batch_size=B), 2),
    }
    for name, (make, d) in makers.items():
        assert hasattr(make(), "compiled_step"), name
        flag = registry.state_dep_drift(name)
        x0 = torch.full((B, d), 0.1)
        torch.manual_seed(7)
        eager = _sdeint_mod.Solver().euler(make(), x0.clone(), 0.2 / (T - 1), T, state_dep_drift=flag)
        torch.manual_seed(7)
        comp = _sdeint_mod.Solver().euler_compiled(make(), x0.clone(), 0.2 / (T - 1), T,
                                                   state_dep_drift=flag)
        assert float((eager[-1] - eager[0]).abs().max()) > 1e-3, f"{name}: nothing moved"
        assert torch.allclose(eager, comp, rtol=1e-5, atol=1e-6), (
            f"{name}: the compiled step and the registry's noise flag disagree, max|diff| "
            f"{float((eager - comp).abs().max()):.3e}")


class _ClockSDE:
    """Drift 1, no noise: the state after its steps is the sum of the steps the solver took, so the
    solver's own clock reads off directly. Float64."""

    def __init__(self, B: int = 1, n_t: int = 1):
        self.device = torch.device("cpu")
        self.force = torch.zeros((B, 1, n_t), dtype=torch.float64)

    def f(self, x, i):
        return torch.ones_like(x)

    def g(self, x=None):
        return torch.zeros((1, 1), dtype=torch.float64)


def _clock_simulator():
    """A Simulator whose model is _ClockSDE: Simulator.simulate's segments and seams, read off its own clock."""
    from core.Simulator import simulator as _sim

    class ClockSim(_sim.Simulator):
        def _set_up_model(self):
            self.sde = _ClockSDE()
            self.sde.force = self._force

    return ClockSim


def test_the_solver_takes_its_step_and_never_derives_one_from_times():
    """The solver is handed its step; it no longer re-derives one from a float32 grid of the segment's end
    points, which made every later segment's step 0.1-0.4 % off (the grid's spacing far from zero is coarse).

    The step is one value per row, (batch, 1): rows at different steps each advance by their own, and a
    step given as one float computes exactly what the same step as a tensor computes. A time pair, the old
    argument, is refused."""
    import inspect
    sde = _ClockSDE(B=3)
    x0 = torch.zeros((3, 1), dtype=torch.float64)
    steps = torch.tensor([[0.01], [0.02], [0.03]], dtype=torch.float64)
    xs = _sdeint_mod.Solver().euler(sde, x0, steps, 11)
    assert xs.shape == (11, 3, 1)
    assert torch.allclose(xs[:, :, 0], torch.arange(11, dtype=torch.float64).unsqueeze(1) * steps.T,
                          rtol=0, atol=1e-12), xs[-1]
    with pytest.raises(TypeError):
        _sdeint_mod.Solver().euler(sde, x0, (0.0, 0.1), 11)
    assert "linspace" not in inspect.getsource(_sdeint_mod), "the solver derives a step from times again"

    from core.Models.nadrowski_model import NadrowskiModel
    B, T = 4, 30
    col = lambda v: torch.full((B,), float(v))                     # noqa: E731

    def run(dt):
        m = NadrowskiModel(k=col(0.3), lam=col(10.0), f=col(0.5), tau=col(0.05), tau_c=col(0.5), s=col(0.6),
                           delta_e=col(1.0), beta=col(1.5), n=col(50.0), temp=col(1.2),
                           force=torch.zeros(B, 1, T), batch_size=B)
        torch.manual_seed(11)
        return _sdeint_mod.Solver().euler(m, torch.full((B, 3), 0.1), dt, T, state_dep_drift=True)

    assert torch.equal(run(0.0243), run(torch.full((B, 1), 0.0243, dtype=torch.float64))), \
        "the step given as a float and as a tensor integrate differently"


def test_each_solver_method_counts_every_step_it_takes():
    """Each of the solver's four methods -- the plain step and the corrected one, on the step-by-step loop and on the
    compiled one -- adds every step it takes to the count of steps the window reads (``core.progress.SOLVER``): while a
    run is live, as the sign that a run printing nothing is still simulating, and at its end, as whether anything was
    spent before a refusal. A loop that took its steps without counting them would leave a simulating run said to be
    silent, and a refusal that came after the simulation told as one made before it."""
    from core.Models.hopf_model import HopfModel
    from core.progress import SOLVER
    B, T = 3, 40
    col = lambda v: torch.full((B,), float(v))                     # noqa: E731
    counted = {}
    for method in ("euler", "euler_compiled", "heun", "heun_compiled"):
        model = HopfModel(col(0.2), col(0.5), col(0.3), col(0.4), torch.zeros(B, 2, T), batch_size=B)
        before = SOLVER.steps
        getattr(_sdeint_mod.Solver(), method)(model, torch.full((B, 2), 0.1), 0.01, T)
        counted[method] = SOLVER.steps - before
    assert counted == dict.fromkeys(counted, T - 1), f"steps counted by each method, of {T - 1} taken: {counted}"


def test_a_segmented_run_equals_one_long_run_bitwise():
    """Segment k starts from the state at the previous segment's last index and is handed the drive from
    that index through its last: index g holds the state after g steps in every segment, and the corrected
    step from g reads drive indices g and g + 1, the drive at a seam ending one segment's last step and
    starting the next one's first. So a run cut into many segments equals the same steps in two, bit for bit
    on the CPU, on the step-by-step loop and on the compiled one, with a drive that changes every step and the
    noise on. (Each seam used to repeat a sample, and the drive's index then led the state's by one.)"""
    from core.Simulator.nadrowski_simulator import NadrowskiSimulator
    B, n, n_tr = 3, 241, 40
    p = torch.tensor([[0.8, 3.57, 1.32, 0.027, 0.268, 0.95, 10.0, 14.1, 50.0, 1.5]]).repeat(B, 1)
    force = (0.2 * torch.sin(torch.arange(n, dtype=torch.float32) * 0.37)).reshape(1, 1, n).repeat(B, 1, 1)
    inits = torch.tensor([[-0.11, -1.32, 0.5]]).repeat(B, 1)
    two = [(0, n_tr, 0.025), (n_tr, n - 1, 0.0231)]
    many = [(0, n_tr, 0.025), (n_tr, 41, 0.0231), (41, 97, 0.0231), (97, 98, 0.0231), (98, 200, 0.0231),
            (200, n - 1, 0.0231)]

    def run(plan, use_compile):
        sim = NadrowskiSimulator(p, force, inits, torch.zeros(n), segs=len(plan), batch_size=B,
                                 use_compile=use_compile)
        assert sim.sde.admits_corrected_step, "the Nadrowski cell takes the corrected step"
        torch.manual_seed(5)
        return sim.simulate(state_dep_drift=True, plan=plan)[:, 0]

    for use_compile in (False, True):
        a, b = run(two, use_compile), run(many, use_compile)
        assert torch.equal(a, b), (f"a segmented run differs from one long run (compiled: {use_compile}), "
                                   f"max|diff| {float((a - b).abs().max()):.3e}")
        assert torch.equal(a[:, :, 0], inits.T), "index 0 must be the initial state"
        assert bool((a[:, :, 1:] != a[:, :, :-1]).any(dim=(0, 1)).all()), "a seam repeated a sample"


class _DriveSDE:
    """Drift equal to the drive's first channel, no noise: the state after g steps is the sum of the drive at the
    steps taken, so where the state first moves says which drive index served which step. Float64."""

    def __init__(self):
        self.device = torch.device("cpu")
        self.force = torch.zeros((1, 1, 1), dtype=torch.float64)

    def f(self, x, i):
        return self.force[:, 0:1, i]

    def g(self, x=None):
        return torch.zeros((1, 1), dtype=torch.float64)


def test_the_drive_index_serves_the_step_after_it_across_seams():
    """On the plain step (the step of a model that declares nothing, as this one), drive index m serves step
    m -> m+1 in every segment: a drive that switches on at fine index K first moves the state at index K + 1,
    wherever K falls against the seams -- the transient's last step, a segment's first, one a single step long,
    the middle of one, the run's last -- with the noise off. A drive handed to a segment one index ahead (or
    behind) would move it at K (or K + 2): a phase of one fine step that depends on the stride."""
    from core.Simulator import simulator as _sim

    class DriveSim(_sim.Simulator):
        def _set_up_model(self):
            self.sde = _DriveSDE()
            self.sde.force = self._force

    n, n_tr = 241, 40
    plan = [(0, n_tr, 0.025), (n_tr, 41, 0.0231), (41, 97, 0.0231), (97, 98, 0.0231), (98, 200, 0.0231),
            (200, n - 1, 0.0231)]
    for K in (39, 40, 41, 97, 98, 150, 239):
        force = torch.zeros((1, 1, n), dtype=torch.float64)
        force[..., K:] = 1.0
        sim = DriveSim(torch.zeros((1, 1)), force, torch.zeros((1, 1), dtype=torch.float64),
                       torch.zeros(n, dtype=torch.float64), segs=len(plan), batch_size=1)
        x = sim.simulate(plan=plan)[0, 0, 0, :]
        moved = torch.nonzero(x).flatten()
        assert len(moved) and int(moved[0]) == K + 1, (K, moved[:3].tolist())


def test_the_clock_holds_its_steps_across_every_seam():
    """The solver's own clock, through Simulator.simulate: the transient's steps at its step, then the
    recorded steps at theirs, the step switching once, at the transient's end; across every seam the clock
    holds g * dt1 through the transient and n_tr * dt1 + (g - n_tr) * dt2 after it, at every index, to 1e-12.
    (On the old grid it ended 783 fine steps behind over 300,000.)"""
    n, n_tr, dt1, dt2 = 1201, 100, 0.025, 0.0231
    plan = [(0, n_tr, dt1)] + [(a, min(a + 137, n - 1), dt2) for a in range(n_tr, n - 1, 137)]
    sim = _clock_simulator()(torch.zeros((1, 1)), torch.zeros((1, 1, n), dtype=torch.float64),
                             torch.zeros((1, 1), dtype=torch.float64), torch.zeros(n, dtype=torch.float64),
                             segs=len(plan), batch_size=1)
    clock = sim.simulate(plan=plan)[0, 0, 0, :]
    g = torch.arange(n, dtype=torch.float64)
    want = torch.where(g <= n_tr, g * dt1, n_tr * dt1 + (g - n_tr) * dt2)
    assert len(plan) > 5
    assert float((clock - want).abs().max()) < 1e-12, float((clock - want).abs().max())


def test_a_plan_less_simulation_keeps_its_first_interval_in_every_segment():
    """With no plan (the prior's screens hand none), Simulator.simulate reads the step ONCE, from the
    grid's first interval exactly as its first segment always has, and keeps it in every segment: no later
    segment re-derives a coarser one from the float32 grid far from zero, and no seam repeats a sample."""
    t = torch.linspace(0, 1000, 40_001)[:3000]                      # float32, as the config's grid is built
    sim = _clock_simulator()(torch.zeros((1, 1)), torch.zeros((1, 1, t.shape[0]), dtype=torch.float64),
                             torch.zeros((1, 1), dtype=torch.float64), t, segs=3, batch_size=1)
    clock = sim.simulate()[0, 0, 0, :].double()                    # stored in the grid's float32
    first = torch.linspace(t[0], t[999], 1000)
    dt0 = first[1].item() - first[0].item()
    want = torch.arange(t.shape[0], dtype=torch.float64) * dt0
    # two float32 rounding steps of the stored clock at its largest value (about 75): 1.5e-5. The old
    # segments' own steps put the clock 1e-3 off by the last index, and each seam repeated a sample.
    assert float((clock - want).abs().max()) < 1.6e-5, float((clock - want).abs().max())
    assert float((clock[1:] - clock[:-1]).min()) > 0.02, "a seam repeated a sample"


def test_gen_obs_carries_a_per_row_step_through_its_splits():
    """A per-row step travels with its rows: gen_obs' predictive split and the out-of-memory halving
    slice it with params, inits and the drive, so a split batch equals the whole one (the noise off), and
    every row equals that row simulated alone."""
    from core.Simulator.simulator import SimulationError
    B, n = 8, 61
    params = torch.tensor([[0.2, 0.5, 0.0, 0.0]]).repeat(B, 1)              # Hopf: mu, beta, no noise
    params[:, 0] = torch.linspace(-0.3, 0.4, B)
    inits = torch.stack([torch.linspace(0.1, 0.8, B), torch.linspace(-0.2, 0.3, B)], dim=1)
    force = (0.1 * torch.cos(torch.arange(n) * 0.3)).reshape(1, 1, n).repeat(B, 2, 1)
    steps = torch.linspace(0.01, 0.03, B, dtype=torch.float64)

    def run(**kw):
        return pipeline_mod.gen_obs(model="HOPF", params=params, t=torch.zeros(n), inits=inits, force=force,
                                    n_segs=2, steady_idx=5, batch_size=B, dt=steps, **kw)

    whole = run()
    saved_plan, saved_one = pipeline_mod._max_sim_batch, pipeline_mod._gen_obs_one
    try:
        pipeline_mod._max_sim_batch = lambda *a, **k: 3
        split = run()
        pipeline_mod._max_sim_batch = saved_plan

        def oom_above_two(*a, **k):
            if a[1].shape[0] > 2:
                try:
                    raise torch.OutOfMemoryError("CUDA error: out of memory")
                except RuntimeError as e:
                    raise SimulationError("HopfModel euler failed (batch, out of memory)") from e
            return saved_one(*a, **k)
        pipeline_mod._gen_obs_one = oom_above_two
        floor, pipeline_mod._MIN_SIM_CHUNK = pipeline_mod._MIN_SIM_CHUNK, 1
        try:
            halved = run()
        finally:
            pipeline_mod._MIN_SIM_CHUNK = floor
    finally:
        pipeline_mod._max_sim_batch, pipeline_mod._gen_obs_one = saved_plan, saved_one
    assert torch.equal(whole, split), "the predictive split lost the per-row step"
    assert torch.equal(whole, halved), "the out-of-memory halving lost the per-row step"
    for r in (0, 5):
        alone = pipeline_mod.gen_obs(model="HOPF", params=params[r:r + 1], t=torch.zeros(n), inits=inits[r:r + 1],
                                     force=force[r:r + 1], n_segs=2, steady_idx=5, batch_size=1, dt=steps[r:r + 1])
        assert torch.equal(alone[:, 0], whole[:, r]), f"row {r} simulated alone differs"
    assert not torch.equal(whole[:, 0], whole[:, 1]) and float((whole[:, -1] - whole[:, 0]).abs().max()) > 1e-3


def _quiet_nadrowski(corrected: bool):
    """A Nadrowski simulator with every noise channel off (the bundle's and the motor's amplitudes zeroed, the
    channel's by tau_c = 0), so a run is the step's own arithmetic alone; ``corrected`` False makes its model
    declare nothing, so it keeps the plain step."""
    from core.Simulator.nadrowski_simulator import NadrowskiSimulator

    class Quiet(NadrowskiSimulator):
        def _set_up_model(self):
            super()._set_up_model()
            self.sde._x_noise_const = torch.zeros_like(self.sde._x_noise_const)
            self.sde._y_noise_const = torch.zeros_like(self.sde._y_noise_const)
            if not corrected:
                self.sde.admits_corrected_step = False

    return Quiet


def _quiet_run(corrected: bool, m: int, use_compile: bool, B: int = 3) -> torch.Tensor:
    """The noise-off cell, float64, driven by a sinusoid, through Simulator.simulate's plan: a settling of 20 steps
    of 0.02, then 400 recorded steps of 0.01 in three segments, every step made ``m`` times finer. Variable 0 at
    the coarse grid's points, (B, 421)."""
    n_tr, n_rec = 20 * m, 400 * m
    n = n_tr + n_rec + 1
    h_tr, h = 0.02 / m, 0.01 / m
    plan = [(0, n_tr, h_tr), (n_tr, n_tr + 150 * m, h), (n_tr + 150 * m, n_tr + 300 * m, h),
            (n_tr + 300 * m, n - 1, h)]
    g = torch.arange(n, dtype=torch.float64)
    t = torch.where(g <= n_tr, g * h_tr, n_tr * h_tr + (g - n_tr) * h)
    force = (0.5 * torch.sin(2.0 * t)).reshape(1, 1, n).repeat(B, 1, 1)
    p = torch.tensor([[0.8, 3.57, 1.32, 0.1, 0.0, 0.95, 10.0, 14.1, 50.0, 0.0]], dtype=torch.float64).repeat(B, 1)
    p[:, 0] = torch.linspace(0.6, 1.0, B, dtype=torch.float64)
    inits = torch.tensor([[-0.11, -1.32, 0.5]], dtype=torch.float64).repeat(B, 1)
    sim = _quiet_nadrowski(corrected)(p, force, inits, torch.zeros(n, dtype=torch.float64), segs=len(plan),
                                      batch_size=B, use_compile=use_compile)
    return sim.simulate(state_dep_drift=True, plan=plan)[0, 0][:, ::m]


def test_the_corrected_step_converges_at_order_two_with_the_noise_off():
    """The corrected step, as Simulator.simulate takes it for the Nadrowski cell, with the noise off and a drive
    that changes every step: its error against the same rule at a step 32 times finer falls fourfold each time
    the step halves (order two), on the step-by-step loop and on the compiled one, where the plain step's
    falls twofold (order one) on the same plan -- so the test tells the two apart. A corrector that read the
    drive at the step's start twice, or no corrector at all, would fall twofold."""
    for use_compile in (False, True):
        for corrected, order in ((True, 4.0), (False, 2.0)):
            ref = _quiet_run(corrected, 32, use_compile)
            err = [float((_quiet_run(corrected, m, use_compile) - ref).abs().max()) for m in (1, 2, 4)]
            ratios = [err[0] / err[1], err[1] / err[2]]
            assert all(0.8 * order < r < 1.2 * order for r in ratios), \
                f"compiled {use_compile}, corrected {corrected}: errors {err}, ratios {ratios} (order {order})"


def test_the_corrected_steps_prediction_is_the_plain_step_bit_for_bit():
    """The corrected step takes the plain step as its prediction, and that prediction IS the plain step, bit for
    bit on the CPU: from the same state, under the same draw and the same drive index, the state the corrected
    step evaluates its drift at second equals one plain step. Its compiled form equals its step-by-step form bit
    for bit over a run with live noise and a changing drive, for each built-in model with a compiled step, and
    takes the plain compiled step's parameters with the drive at the step's end after its start."""
    from core.Models.hopf_model import HopfModel, _hopf_compiled_corrected_step
    from core.Models.nadrowski_model import NadrowskiModel, _nadrowski_compiled_corrected_step

    B, T, dt = 6, 40, 0.02
    col = lambda v: torch.full((B,), float(v))                     # noqa: E731
    drive = lambda ch: (0.3 * torch.sin(torch.arange(T) * 0.37)).reshape(1, 1, T).repeat(B, ch, 1)  # noqa: E731
    makers = {
        "NADROWSKI": (lambda: NadrowskiModel(
            k=col(0.3), lam=col(10.0), f=col(0.5), tau=col(0.05), tau_c=col(0.5), s=col(0.6), delta_e=col(1.0),
            beta=col(1.5), n=col(50.0), temp=col(1.2), force=drive(1), batch_size=B),
            3, True, _nadrowski_compiled_corrected_step),
        "HOPF": (lambda: HopfModel(col(0.2), col(0.5), col(0.3), col(0.4), drive(2), batch_size=B),
                 2, False, _hopf_compiled_corrected_step),
    }

    class Spy:
        """The model, its drift recording the state it is evaluated at."""

        def __init__(self, sde):
            self.sde, self.at = sde, []

        def __getattr__(self, name):
            return getattr(self.sde, name)

        def f(self, x, i):
            self.at.append(x.clone())
            return self.sde.f(x, i)

    solver = _sdeint_mod.Solver()
    for name, (make, d, sdd, step) in makers.items():
        model = make()
        assert model.admits_corrected_step, name
        assert len(model.compiled_params()) == len(list(step.graph.inputs())) - 6, \
            f"{name}: compiled_params() does not bind between the corrected step's dW and dt"
        x0 = torch.full((B, d), 0.1) + 0.02 * torch.arange(B, dtype=torch.float32).unsqueeze(1)
        torch.manual_seed(1)
        path = solver.euler(make(), x0.clone(), dt, T, state_dep_drift=sdd)
        for k in (0, 7, 19, 31, T - 2):
            starts_at = make()
            starts_at.force = starts_at.force[:, :, k:]
            spy = Spy(starts_at)
            torch.manual_seed(100 + k)
            solver.heun(spy, path[k].clone(), dt, 2, state_dep_drift=sdd)
            fresh = make()
            fresh.force = fresh.force[:, :, k:]
            torch.manual_seed(100 + k)
            plain = solver.euler(fresh, path[k].clone(), dt, 2, state_dep_drift=sdd)[1]
            assert len(spy.at) == 2 and torch.equal(spy.at[0], path[k]), (name, k)
            assert torch.equal(spy.at[1], plain), \
                f"{name}, step {k}: the prediction is not the plain step, max|diff| {(spy.at[1] - plain).abs().max():g}"
        torch.manual_seed(3)
        eager = solver.heun(make(), x0.clone(), dt, T, state_dep_drift=sdd)
        torch.manual_seed(3)
        comp = solver.heun_compiled(make(), x0.clone(), dt, T, state_dep_drift=sdd)
        assert float((eager[-1] - eager[0]).abs().max()) > 1e-3, f"{name}: nothing moved"
        assert torch.equal(eager, comp), \
            f"{name}: the compiled corrected step differs from the eager one, max|diff| {(eager - comp).abs().max():g}"


def test_the_corrected_steps_noise_is_the_mean_of_its_two_ends_on_one_increment(monkeypatch):
    """The corrected step averages the noise at the step's start and at its prediction, on the one increment both
    share: x' = x + (f(x) + f(x*)) dt / 2 + (g(x) + g(x*)) dW sqrt(dt) / 2, with x* = x + f(x) dt + g(x) dW sqrt(dt),
    checked against that formula computed here in float64 from each model's own drift and noise, on one fixed
    increment, in five places: the step-by-step loop, on a stand-in whose second variable's noise depends on the
    first, and on the Hopf model, whose noise takes no state (the loop's branch for a constant noise); the Nadrowski
    cell's compiled step, whose channel's noise depends on the bundle and the motor; the Hopf model's compiled step;
    and the generated step of a model of your own whose noise for v names x. A step whose noise is taken twice at
    the start, or not halved, is another rule, which the drift's checks (the noise off) and a comparison of two
    forms of one rule cannot see. Each place whose noise depends on the state must also move its noise across the
    step, and a constant noise must move the state, so that the check is not empty."""
    from core.Models.hopf_model import HopfModel, _hopf_compiled_corrected_step
    from core.Models.nadrowski_model import NadrowskiModel, _nadrowski_compiled_corrected_step
    from core.Models.user_model import UserModel, build_corrected_step, parse_user_model

    f64, cpu, B, dt = torch.float64, torch.device("cpu"), 4, 0.02
    sq = math.sqrt(dt)
    dt_t, sq_t = _sdeint_mod.step_tensors(dt, B, f64, cpu)
    bad = []

    def check(where, got, x, at_start, at_end, f, g, dW):
        xp = x + f(x, at_start) * dt + g(x) * dW * sq
        want = x + 0.5 * (f(x, at_start) + f(xp, at_end)) * dt + 0.5 * (g(x) + g(xp)) * dW * sq
        err, moved = float((got - want).abs().max()), float((g(xp) - g(x)).abs().max())
        if not (err < 1e-12 and moved > 1e-3):
            bad.append(f"{where}: {err:.3g} off the formula, its noise moving {moved:.3g} across the step")

    class CrossNoise:
        """No drift; the first variable's noise constant, the second's 1 + x0, which depends on the first variable
        and not on itself."""
        device = cpu

        def f(self, x, i):
            return torch.zeros_like(x)

        def g(self, x):
            return torch.stack([torch.full_like(x[:, 0], 0.5), 1.0 + x[:, 0]], dim=1)

    dW2 = torch.tensor([[0.7, -1.3], [-0.4, 0.9], [1.6, 0.2], [-1.1, -0.8]], dtype=f64)
    x2 = torch.tensor([[0.3, 0.0], [-0.2, 0.5], [0.8, -0.1], [0.0, 0.2]], dtype=f64)
    sde = CrossNoise()
    with monkeypatch.context() as m:                        # the one increment, in place of the step's own draw
        m.setattr(torch.Tensor, "normal_", lambda t, *a, **k: t.copy_(dW2))
        got = _sdeint_mod.Solver().heun(sde, x2.clone(), dt, 2, state_dep_drift=True)[1]
    check("the step-by-step loop", got, x2, 0, 1, sde.f, sde.g, dW2)

    col = lambda v: torch.full((B,), float(v), dtype=f64)  # noqa: E731
    nad = NadrowskiModel(k=col(0.3), lam=col(10.0), f=col(0.5), tau=col(0.05), tau_c=col(0.5), s=col(0.6),
                         delta_e=col(1.0), beta=col(14.1), n=col(50.0), temp=col(1.2),
                         force=torch.zeros((B, 1, 2), dtype=f64), batch_size=B, dtype=f64)
    bundle = torch.tensor([0.1, -0.3, 0.4, 0.0], dtype=f64)
    # About the channels' gating midpoint, so that their noise changes across the step
    motor = bundle - (1.0 + 14.1 / 2) / 14.1 + 0.5 * torch.tensor([-0.6, 0.2, 0.9, -1.4], dtype=f64) / 14.1
    x3 = torch.stack([bundle, motor, torch.tensor([0.2, 0.5, 0.7, 0.4], dtype=f64)], dim=1)
    dW3 = torch.tensor([[0.7, -1.3, 0.5], [-0.4, 0.9, -1.2], [1.6, 0.2, 0.8], [-1.1, -0.8, 1.5]], dtype=f64)
    F0 = torch.tensor([[0.10], [0.05], [-0.20], [0.30]], dtype=f64)
    F1 = F0 + 0.07
    got = _nadrowski_compiled_corrected_step(x3, F0, F1, dW3, *nad.compiled_params(), dt_t, sq_t)
    check("the Nadrowski cell's compiled step", got, x3, F0, F1, nad.f_pure, nad.g, dW3)

    cm = parse_user_model([{"name": "x", "drift": "v", "D": "d0"},
                           {"name": "v", "drift": "-k*x - c*v", "D": "d1*x^2 + d2"}])
    assert cm.state_dep_noise and not cm.self_dependent_noise
    value = {"d0": 0.05, "k": 1.0, "c": 0.2, "d1": 0.3, "d2": 0.01}
    params = tuple(torch.full((B,), value[p], dtype=f64) for p in cm.param_names)
    xu = torch.tensor([[0.3, 0.1], [-0.5, 0.4], [0.9, -0.2], [0.1, 0.0]], dtype=f64)
    Fu = torch.tensor([[0.02, -0.1], [0.0, 0.05], [0.1, 0.0], [-0.05, 0.2]], dtype=f64)
    drive = torch.stack([Fu, Fu + 0.03], dim=2)            # each variable's drive at the step's two ends
    um = UserModel(cm, params, drive, batch_size=B, dtype=f64)
    got = build_corrected_step(cm)(xu, drive[:, :, 0], drive[:, :, 1], dW2, *um.compiled_params(), dt_t, sq_t)
    check("the generated step of a model of your own", got, xu, 0, 1, um.f, um.g, dW2)

    # A noise that takes no state is the same at both ends, so its mean is itself: the loop's branch for it and the
    # Hopf model's compiled step, each against the formula, on the same increment.
    Fh = torch.stack([torch.cat([F0, -F0], dim=1), torch.cat([F1, -F1], dim=1)], dim=2)
    hopf = HopfModel(col(0.2), col(0.5), col(0.3), col(0.4), Fh, batch_size=B, dtype=f64)
    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "normal_", lambda t, *a, **k: t.copy_(dW2))
        loop = _sdeint_mod.Solver().heun(hopf, x2.clone(), dt, 2, state_dep_drift=False)[1]
    compiled = _hopf_compiled_corrected_step(x2, Fh[:, :, 0], Fh[:, :, 1], dW2, *hopf.compiled_params(), dt_t, sq_t)
    xp = x2 + hopf.f(x2, 0) * dt + hopf.g() * dW2 * sq
    want = x2 + 0.5 * (hopf.f(x2, 0) + hopf.f(xp, 1)) * dt + 0.5 * (hopf.g() + hopf.g()) * dW2 * sq
    moves = float((hopf.g() * dW2 * sq).abs().max())
    for where, got in (("the step-by-step loop's constant noise", loop), ("the Hopf model's compiled step", compiled)):
        err = float((got - want).abs().max())
        if not (err < 1e-12 and moves > 1e-3):
            bad.append(f"{where}: {err:.3g} off the formula, its noise moving the state {moves:.3g}")
    assert not bad, "; ".join(bad)


class _DeclaredDriveSDE(_DriveSDE):
    """_DriveSDE, declaring the corrected step: its drift is the drive, its noise none."""
    admits_corrected_step = True


def test_the_corrected_step_reads_the_drive_at_both_ends_across_seams():
    """The corrected step from fine index g reads the drive at g and at g + 1, in every segment and across every
    seam: with the drift equal to the drive and the noise off, the state is the trapezoid sum of the drive over
    the steps taken, to 1e-12, wherever a drive that switches on at K falls against the seams -- the settling's
    last step, a segment's first, one a single step long, the middle of one, the run's last -- so it first moves
    at K, by half a step. A drive read at the step's start twice would first move it at K + 1, and a segment
    handed its drive one point short would fail on its last step. A corrected run handed a drive with fewer
    points than its grid is refused before anything is integrated."""
    from core.Simulator import simulator as _sim

    class DriveSim(_sim.Simulator):
        def _set_up_model(self):
            self.sde = _DeclaredDriveSDE()
            self.sde.force = self._force

    n, n_tr = 241, 40
    plan = [(0, n_tr, 0.025), (n_tr, 41, 0.0231), (41, 97, 0.0231), (97, 98, 0.0231), (98, 200, 0.0231),
            (200, n - 1, 0.0231)]
    h = torch.tensor([0.025] * n_tr + [0.0231] * (n - 1 - n_tr), dtype=torch.float64)
    for K in (39, 40, 41, 97, 98, 150, 239):
        force = torch.zeros((1, 1, n), dtype=torch.float64)
        force[..., K:] = 1.0
        sim = DriveSim(torch.zeros((1, 1)), force, torch.zeros((1, 1), dtype=torch.float64),
                       torch.zeros(n, dtype=torch.float64), segs=len(plan), batch_size=1)
        x = sim.simulate(plan=plan)[0, 0, 0, :]
        F = force[0, 0]
        want = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(h * (F[:-1] + F[1:]) / 2, 0)])
        assert float((x - want).abs().max()) < 1e-12, (K, float((x - want).abs().max()))
        moved = torch.nonzero(x).flatten()
        assert len(moved) and int(moved[0]) == K, (K, moved[:3].tolist())
    short = DriveSim(torch.zeros((1, 1)), torch.zeros((1, 1, n - 1), dtype=torch.float64),
                     torch.zeros((1, 1), dtype=torch.float64), torch.zeros(n, dtype=torch.float64),
                     segs=len(plan), batch_size=1)
    with pytest.raises(ValueError, match="drive point for each of the grid's"):
        short.simulate(plan=plan)


def test_each_built_in_model_takes_the_step_its_noise_admits_and_the_screen_the_plain_one(monkeypatch):
    """A built-in model takes the corrected step only where no variable's noise depends on that variable itself:
    the Nadrowski cell's and the Hopf model's declarations are checked against their noise (each component's
    derivative with respect to its own variable is zero at random states; the Hopf noise takes no state at
    all), and BP declares nothing. Simulator.simulate follows the declaration when it is handed a plan -- every
    simulated row is -- and takes the plain step for every model without one: the prior's stability screens,
    whose every call hands none, keep the step they certify parameter sets at."""
    from core.Models.bp_model import BPModel
    from core.Models.hopf_model import HopfModel
    from core.Models.nadrowski_model import NadrowskiModel
    from core.Simulator import simulator as _sim
    from core.Simulator.nadrowski_simulator import NadrowskiSimulator

    B = 64
    gen = torch.Generator().manual_seed(4)
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen)  # noqa: E731
    nad = NadrowskiModel(k=u(0.1, 1.0), lam=u(1.0, 10.0), f=u(0.5, 2.0), tau=u(0.01, 0.1), tau_c=u(0.1, 1.0),
                         s=u(0.1, 1.0), delta_e=u(0.0, 5.0), beta=u(1.0, 90.0), n=u(10.0, 100.0), temp=u(0.5, 2.0),
                         force=torch.zeros(B, 1, 2), batch_size=B)
    # States about the channels' gating midpoint, so the channel's noise stays away from zero, where its square
    # root's derivative is infinite and a gradient of zero would read as not-a-number.
    x0 = torch.randn(B, generator=gen)
    beta = nad.beta
    x1 = x0 - (nad.delta_e + beta / 2) / beta + 0.5 * torch.randn(B, generator=gen) / beta
    x = torch.stack([x0, x1, torch.rand(B, generator=gen)], dim=1)
    x.requires_grad_(True)
    g = nad.g(x)
    for k in range(3):
        (grad,) = torch.autograd.grad(g[:, k].sum(), x, retain_graph=True, allow_unused=True)
        own = torch.zeros(B) if grad is None else grad[:, k]
        assert torch.equal(own, torch.zeros(B)), f"the Nadrowski noise of variable {k} depends on that variable"
    assert NadrowskiModel.admits_corrected_step is True
    import inspect
    assert list(inspect.signature(HopfModel.g).parameters) == ["self"], "the Hopf noise takes no state"
    assert HopfModel.admits_corrected_step is True
    assert not hasattr(BPModel, "admits_corrected_step"), "BP declares nothing, so it keeps the plain step"

    calls = []
    real = _sdeint_mod.Solver

    class Recording:
        def __init__(self):
            self._real = real()

        def __getattr__(self, method):
            fn = getattr(self._real, method)

            def recorded(*a, **k):
                calls.append(method)
                return fn(*a, **k)
            return recorded

    monkeypatch.setattr(_sdeint_mod, "Solver", Recording)
    n = 120
    p = torch.tensor([[0.8, 3.57, 1.32, 0.027, 0.268, 0.95, 10.0, 14.1, 50.0, 1.5]]).repeat(2, 1)
    force = torch.zeros(2, 1, n)
    inits = torch.tensor([[-0.11, -1.32, 0.5]]).repeat(2, 1)
    plan = [(0, 40, 0.025), (40, n - 1, 0.0231)]

    def method(use_compile, **kw):
        calls.clear()
        sim = NadrowskiSimulator(p, force, inits, torch.linspace(0, 3.0, n), segs=2, batch_size=2,
                                 use_compile=use_compile)
        sim.simulate(state_dep_drift=True, **kw)
        return sorted(set(calls))

    assert method(False, plan=plan) == ["heun"]
    assert method(True, plan=plan) == ["heun_compiled"]
    assert method(False) == ["euler"], "a call with no plan must keep the plain step"
    assert method(True) == ["euler_compiled"], "a call with no plan must keep the plain step"

    class Undeclared(_sim.Simulator):
        def _set_up_model(self):
            self.sde = _DriveSDE()
            self.sde.force = self._force

    calls.clear()
    Undeclared(torch.zeros((1, 1)), torch.zeros((1, 1, n), dtype=torch.float64),
               torch.zeros((1, 1), dtype=torch.float64), torch.zeros(n, dtype=torch.float64),
               segs=2, batch_size=1).simulate(plan=plan)
    assert sorted(set(calls)) == ["euler"], "a model that declares nothing must keep the plain step"

    # Every call of the simulator in the program hands it a plan, but the prior's stability screens, which hand none.
    # A call of the fused simulator's kernels (fused.simulate, cpu_kernel.simulate) is another simulator's, which counts
    # its own memory and takes no plan: the scan spares it, and the trainer's simulation call holds one.
    from tests._fixtures import CODE_ROOTS
    repo = Path(__file__).resolve().parents[1]
    planned, screens, spared = [], [], []
    for root in CODE_ROOTS:
        for path in sorted((repo / root).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "simulate":
                    where = (path.relative_to(repo).as_posix(), node.lineno)
                    receiver = node.func.value
                    if isinstance(receiver, ast.Name) and receiver.id in ("fused", "cpu_kernel"):
                        spared.append(where)
                        continue
                    named = {kw.arg for kw in node.keywords}
                    (planned if "plan" in named or len(node.args) > 1 else screens).append(where)
    assert planned, "no simulator call hands a plan"
    assert len(screens) >= 6 and all(p.startswith("core/SBI/Priors/") for p, _ in screens), \
        f"a simulator call other than a prior's screen hands no plan: {screens}"
    assert "core/SBI/training_rows.py" in {p for p, _ in spared}, f"the scan spared no call of the trainer's: {spared}"


def test_box_roundtrip_never_yields_a_nonfinite_latent_target():
    """The latent training target must stay finite for ANY physical theta, however extreme.

    gen_training_data records theta_transform.inv(theta) as the flow's target. A non-finite one
    would NaN the NPE loss for a whole training round, and the data-side filter cannot see it
    (the corresponding data row stays perfectly finite).

    The invariant currently holds because torch's SigmoidTransform._inverse clamps its argument to
    [tiny, 1-eps], so even a theta sitting exactly on -- or outside -- a box bound inverts finitely.
    That is a property of TORCH, not of this repo, so it is pinned here: if a version bump or a
    transform-stack change removes it, this fires instead of a silently poisoned multi-hour run.
    Covers the linear box, the log box, out-of-box values, and the rotated composition.
    """
    from core.SBI.reparam import build_box_bijection, build_rotated_bijection

    lows = torch.tensor([1.0, 1e-3, -5.0])
    highs = torch.tensor([1000.0, 1.0, 5.0])
    extreme_z = torch.tensor([[1e4, -1e4, 1e4], [40.0, -40.0, 0.0], [0.0, 0.0, 0.0]])
    outside = torch.stack([lows - 1.0, highs + 1.0, torch.tensor([0.0, -1.0, 0.0])])

    for label, mask in (("linear", None), ("log-box", torch.tensor([True, True, False]))):
        T = build_box_bijection(lows, highs, mask)
        assert torch.isfinite(T.inv(T(extreme_z))).all(), \
            f"{label} box: a saturating latent round-tripped to a non-finite target"
        assert torch.isfinite(T.inv(outside)).all(), \
            f"{label} box: an out-of-box physical value inverted to a non-finite target"

    V, _ = torch.linalg.qr(torch.randn(3, 3))
    TR = build_rotated_bijection(build_box_bijection(lows, highs), V)
    assert torch.isfinite(TR.inv(TR(extreme_z))).all(), \
        "rotated box: a saturating latent round-tripped to a non-finite target"


def test_clamp_to_box_lands_strictly_inside_and_mutates_in_place():
    """Pins the shared clamp helper that Priors/prior.py relies on before its own T_nd.inv().

    In place is part of the contract: prior.py clamps the tensor it then inverts, and any caller
    holding a VIEW (gen_training_data slices its theta into _nd/_rescale views) must observe the
    clamped values, not the originals. A helper that rebound instead of mutating would silently
    desync a caller's views from the tensor it inverted.
    """
    from core.SBI.reparam import build_box_bijection, clamp_to_box

    lows, highs = torch.tensor([0.0, 0.0]), torch.tensor([1.0, 1.0])
    T = build_box_bijection(lows, highs)
    theta = torch.tensor([[2.0, -1.0]])                            # deliberately outside the box
    view = theta[:, 1:]                                            # stand-in for the _rescale view
    returned = clamp_to_box(theta, T)

    assert returned.data_ptr() == theta.data_ptr(), "clamp_to_box returned a different tensor"
    assert float(view[0, 0]) > 0.0, \
        "the aliased view still sees the UNCLAMPED value -- clamp_to_box stopped being in place"
    assert (theta > lows).all() and (theta < highs).all(), "clamp did not land strictly inside"


def test_posterior_mode_decodes_all_three_observation_modes():
    """A saved posterior must be able to say which mode it was trained in, by sidecar or by net.

    Nothing used to read this, so a chi posterior (deliberately unrotated, hence no sidecar at all
    before this change) was byte-indistinguishable on disk from a legacy forced one.
    """
    from core.SBI import embedded_network
    from core.SBI.reparam import posterior_mode

    class _Stub:                                                   # minimal DirectPosterior stand-in
        def __init__(self, net):
            self.posterior_estimator = type("E", (), {"embedding_net": torch.nn.Sequential(net),
                                                      "condition_shape": None})()

    summary_w = SUMMARY_WIDTH + 1
    k_pad = 6
    chi_dim = config.CHI_ELEM_W * k_pad
    for want_mode, fdim, want_k in (("spontaneous", 0, None), ("forced", 4, None),
                                    ("chi", chi_dim, k_pad)):
        kw = ({"chi_k_pad": k_pad, "chi_band": config.CHI_FREQ_BOUNDS} if want_mode == "chi" else {})
        net = embedded_network.EmbeddedNet(summary_w, 8, (16, 12), forcing_dim=fdim,
                                           forcing_layer_dims=(max(fdim * 4, 4), max(fdim * 2, 2)),
                                           merge_layer_dim=16, **kw)
        mode, got_dim, got_k = posterior_mode(_Stub(net))
        assert (mode, got_dim, got_k) == (want_mode, fdim, want_k), \
            f"decoded {(mode, got_dim, got_k)} from the trained net, expected {(want_mode, fdim, want_k)}"

        # Tier 1: an explicit sidecar always wins over decoding the net.
        side = {"mode": want_mode, "forcing_dim": fdim, "chi_k_pad": want_k}
        assert posterior_mode(_Stub(net), side) == (want_mode, fdim, want_k)

    # A chi posterior is identified by its net's own attributes or by a chi_layout sidecar -- NEVER by
    # width arithmetic. The old `fdim >= 6 and fdim % 3 == 0 -> chi` rule decoded any 6-parameter
    # drive as chi, and under the set layout width cannot identify a layout at all: 6*5 == 3*10 == 30.
    # A wide forcing_dim with neither marker must SAY it cannot tell, not guess.
    class _Bare:
        def __init__(self, fdim):
            self.posterior_estimator = type(
                "E", (), {"embedding_net": None, "condition_shape": (summary_w + fdim,)})()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            posterior_mode(_Bare(chi_dim))
        raise AssertionError("an unidentifiable wide forcing_dim must raise, not guess 'chi'")
    except ValueError as e:
        assert "chi_layout" in str(e), str(e)


def test_overlay_figures_warn_instead_of_vanishing_on_a_width_mismatch():
    """The shape guard must SAY something. It used to `return` silently, bypassing even the

    surrounding except-clause's warning -- so the five overlay figures looked unimplemented rather
    than skipped, and a one-sample width disagreement made that the expected path, not an edge case.
    """
    import warnings as _w

    emitted = []
    cfg = object()                                                 # never reached: the guard fires first
    obs = torch.zeros((1, 100))
    traces = torch.zeros((8, 99))                                  # one sample short -- the real bug
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        orchestrator._emit_overlay_figures(cfg, obs, traces, None, None, None, False,
                                           lambda title, fig: emitted.append(title))
    assert not emitted, "no figure should be emitted when the widths disagree"
    assert any("overlay" in str(c.message).lower() for c in caught), \
        "the width mismatch was swallowed silently -- that is the bug this pins"
    assert any("99" in str(c.message) and "100" in str(c.message) for c in caught), \
        "the warning must report the ACTUAL shapes, else it cannot be diagnosed"


# ── the training checkpoint (the simulation cache): reproducibility harness + the resume seam ────
_TD_MODES = ("chi", "forced", "spontaneous")


def _td_cfg():
    """A tiny CPU Nadrowski config for gen_training_data. Same shape the OOM wiring test uses."""
    model = "NADROWSKI"
    cfg = cli.make_sim_config(model, VALID_LABELS[VALID_MODELS.index(model)],
                              registry.state_dep_drift(model),
                              str(config.bounds_folder("nadrowski") / "master.txt"))
    cli.load_and_validate_gt(cfg, str(config.cells_folder("nadrowski") / "master_weak.txt"))
    cfg.hw = config.cpu_device()
    return cfg


class _FixedTdPrior:
    def __init__(self, theta): self.theta = theta
    def sample(self, shape): return self.theta.expand(shape[0], -1).clone()


def _gen_td(mode, *, seed=0, n_runs=3, run_size=4, prior=None, **over):
    """``gen_training_data`` under a FULLY pinned RNG.

    Seeds numpy as well as torch, and that is not belt-and-braces: ``inits`` comes from
    ``np.random.randint``, which ``torch.manual_seed`` does not touch, so without the numpy
    seed two runs of identical code differ and every bit-identity claim below would be vacuous.

    ``prior`` replaces the fixed ground-truth prior (a TSNPE test hands in a truncated one).
    """
    import numpy as np
    cfg = _td_cfg()
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_grid, steady_idx = 12_000, 500
    t = torch.linspace(0, n_grid * cfg.dt_nd_min, n_grid, dtype=cfg.hw.dtype)
    force_prior = orchestrator.build_forcing_prior(cfg) if mode == "forced" else None
    kw = dict(
        run_size=run_size, n_runs=n_runs, steady_idx=steady_idx, dt_nd_min=cfg.dt_nd_min,
        nd_dim=len(cfg.params_dict), forcing_idx=cfg.forcing_idx, rescale_idx=cfg.rescale_idx,
        dt_exp=cfg.dt_exp, t_min_exp=cfg.t_min_exp, t_max_exp=cfg.t_max_exp,
        t_scale_bounds=cfg.t_scale_bounds, state_dep_drift=cfg.state_dep_drift,
        spontaneous_only=(mode == "spontaneous"), chi_mode=(mode == "chi"),
        n_vars=cfg.inits_tensor.shape[-1], dtype=cfg.hw.dtype, device=cfg.hw.device)
    if mode == "chi":
        kw.update(chi_f0=config.CHI_F0, chi_freq_bounds=config.CHI_FREQ_BOUNDS,
                  chi_k_pad=4, chi_max_cycles=config.CHI_MAX_CYCLES)
    kw.update(over)
    return pipeline_mod.gen_training_data(
        cfg.model, prior if prior is not None else _FixedTdPrior(cfg.ground_truth_tensor.reshape(1, -1)),
        force_prior, t, **kw)


@pytest.mark.parametrize("mode", ["chi", "forced", "spontaneous"])
def test_a_probe_observer_leaves_seeded_training_rows_byte_identical(mode, monkeypatch):
    """Watching the probes changes nothing about the rows produced, and with no observer no record
    is even built. Forced and spontaneous rows never reach the observer. The only warning a run may
    raise is a chi batch's count of probes masked too short to lock in, zero or more times."""
    from core.SBI import chi_probes
    from tests._fixtures import only_masked_probe_warnings, stand_in_gen_obs
    monkeypatch.setattr(pipeline_mod, "gen_obs", stand_in_gen_obs)

    def _never(*a, **k):
        raise AssertionError("a probe record was built with no observer attached")

    seen = []
    with only_masked_probe_warnings():
        with monkeypatch.context() as m:
            m.setattr(chi_probes, "ProbeRecord", _never)
            x0, th0 = _gen_td(mode, n_runs=2, run_size=2)
        x1, th1 = _gen_td(mode, n_runs=2, run_size=2, probe_observer=lambda rec: None)
        x2, th2 = _gen_td(mode, n_runs=2, run_size=2, probe_observer=seen.append)
    assert torch.equal(x0, x1) and torch.equal(th0, th1)
    assert torch.equal(x0, x2) and torch.equal(th0, th2)
    assert bool(seen) == (mode == "chi"), len(seen)


def test_the_probe_observer_sees_each_committed_row_range_once_under_a_row_halving(monkeypatch):
    from core.SBI.chi_probes import ProbeRecord
    from core.Simulator.simulator import SimulationError
    from tests._fixtures import stand_in_gen_obs
    run_size, real_subset = 4, pipeline_mod._subset_probe_rows

    def _flaky(block, mask, k_pad, generator):          # fails AFTER the probes were packed and added
        if block.shape[0] > run_size // 2:
            try:
                raise torch.AcceleratorError("CUDA error: out of memory")
            except RuntimeError as e:
                raise SimulationError("subset: AcceleratorError: CUDA error: out of memory") from e
        return real_subset(block, mask, k_pad, generator)

    monkeypatch.setattr(pipeline_mod, "gen_obs", stand_in_gen_obs)
    # the out-of-memory path teaches the learned budget; put it back afterwards
    monkeypatch.setattr(pipeline_mod, "_BUDGET_CAP_ELEMENTS", pipeline_mod._BUDGET_CAP_ELEMENTS)
    monkeypatch.setattr(pipeline_mod, "_budget_clean_runs", pipeline_mod._budget_clean_runs)
    monkeypatch.setattr(pipeline_mod, "_subset_probe_rows", _flaky)
    monkeypatch.setattr(pipeline_mod, "_MIN_SIM_CHUNK", 1)
    seen = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x, _ = _gen_td("chi", n_runs=2, run_size=run_size, probe_observer=seen.append)
    assert x.shape[0] == 2 * run_size
    ranges = {}
    for rec in seen:
        assert isinstance(rec, ProbeRecord)
        rows = rec.hi - rec.lo
        assert rec.f_peak.shape == (rows,) and rec.valid.shape == rec.u.shape == rec.logcyc.shape == (rows, rec.k)
        assert rec.packed_mask.shape[0] == rows and rec.duration_frac.shape == (rec.k,)
        assert rec.dt_exp == pytest.approx(_td_cfg().dt_exp) and rec.n_points > 0
        ranges.setdefault(rec.batch_tag, []).append((rec.lo, rec.hi))
    assert len(ranges) == 2 and all(r == [(0, 2), (2, 4)] for r in ranges.values()), ranges


def test_the_ledger_hands_records_to_the_observer_only_at_commit():
    seen = []
    ledger = pipeline_mod._BatchProbeLedger(observer=seen.append)
    ledger.add(0, 4, 1, 8, record="abandoned attempt")
    ledger.discard()
    ledger.add(0, 4, 2, 8, record="superseded range")
    ledger.add(0, 2, 1, 4, record="first half")
    ledger.add(2, 4, 0, 4, record="second half")
    assert seen == []
    ledger.commit(0)
    assert seen == ["first half", "second half"]
    ledger.add(0, 4, 0, 8, record=None)
    ledger.commit(1)
    assert seen == ["first half", "second half"]
    assert ledger.committed == [(1, 8), (0, 8)]


def test_the_ledger_hands_the_observer_its_records_in_ascending_row_order():
    """Ranges may report out of row order -- a halved batch's later half can land first -- and the
    observer still meets them in ascending row order, the order its records describe the batch in."""
    seen = []
    L = pipeline_mod._BatchProbeLedger(observer=seen.append)
    L.add(16, 32, 3, 48, record="b")
    L.add(0, 16, 2, 48, record="a")
    L.commit(0)
    assert seen == ["a", "b"]
    assert L.committed == [(2 + 3, 48 + 48)]


def test_an_exception_raised_by_the_probe_observer_propagates(monkeypatch):
    """A broken audit fails loudly: the observer's own exception leaves the training generator
    unchanged, and the batch probe tally is cleared on the way out."""
    from tests._fixtures import stand_in_gen_obs
    monkeypatch.setattr(pipeline_mod, "gen_obs", stand_in_gen_obs)

    class _Broken(Exception):
        pass

    def _observer(rec):
        raise _Broken("the audit failed")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(_Broken, match="the audit failed"):
            _gen_td("chi", n_runs=1, run_size=2, probe_observer=_observer)
    assert pipeline_mod._ACTIVE_LEDGER is None


def test_the_reported_kept_fraction_is_measured_after_the_t_scale_override(caplog):
    """⚠ MADE VISIBLE: a direction loaded on t_scale turns the restriction into a reweighting. The
    rejection sampler accepts a row BEFORE gen_training_data overwrites its t_scale with the batch's
    value and recomputes the latent target, so its acceptance rate says nothing about the rows the
    flow trains on. A region that pins the t_scale latent to a sliver around the truth accepts every
    draw of a fixed prior (100 %) and contains NONE of the recorded targets; a region on an ND
    direction contains all of them. Both numbers are reported -- as an information record on the
    pipeline's logger, not a stdout print."""
    from core.SBI import reparam as _rp, truncate as _tr

    cfg = _td_cfg()
    T = _rp.build_inferred_bijection(cfg, log_params=orchestrator._log_params_for(cfg))
    P = len(cfg.params_dict) + len(cfg.rescale_params)
    i_t = len(cfg.params_dict) + cfg.rescale_idx["t_scale"]
    z_gt = T.inv(cfg.ground_truth_tensor.reshape(1, -1)).detach()
    fixed = _FixedTdPrior(z_gt)

    sliver = _tr.TruncationRegion([i_t], [float(z_gt[0, i_t]) - 1e-3], [float(z_gt[0, i_t]) + 1e-3], n_latent=P)
    tp = _tr.TruncatedLatentPrior(fixed, sliver)

    def _containment():
        return [(r.levelname, r.getMessage()) for r in caplog.records
                if r.name == "core.SBI.pipeline" and "post-override containment" in r.getMessage()]

    caplog.clear()
    _gen_td("forced", seed=5, n_runs=3, run_size=4, prior=tp, theta_transform=T)
    assert tp.acceptance_rate == 1.0, tp.acceptance_rate
    assert tp.recorded_containment == 0.0, tp.recorded_containment
    said = _containment()
    assert len(said) == 1 and said[0][0] == "INFO" and "post-override containment: 0/12" in said[0][1], said

    wide = _tr.TruncationRegion([0], [float(z_gt[0, 0]) - 1.0], [float(z_gt[0, 0]) + 1.0], n_latent=P)
    tp2 = _tr.TruncatedLatentPrior(fixed, wide)
    caplog.clear()
    _gen_td("forced", seed=5, n_runs=3, run_size=4, prior=tp2, theta_transform=T)
    said = _containment()
    assert tp2.recorded_containment == 1.0 and len(said) == 1 and said[0][0] == "INFO" \
        and "post-override containment: 12/12" in said[0][1], said

    assert tp2.recorded_counts == (12, 12)
    # and with no region in sight the tally is silent: the amortized path logs nothing about it
    caplog.clear()
    _gen_td("forced", seed=5, n_runs=1, run_size=2, theta_transform=T)
    assert not any("post-override" in r.getMessage() for r in caplog.records), \
        [r.getMessage() for r in caplog.records]


def test_gen_training_data_is_reproducible_from_a_seed_in_every_mode():
    """THE GATE for any change to gen_training_data's loop, and the reason the training checkpoint
    (the simulation cache) could be built at all.

    Two runs of identical code, identical seeds, must be bit-identical in all three branches. This is
    the same harness the 2026-08-11 batch-retry refactor was held to; it is what makes "the resume is
    bit-identical to an uninterrupted run" a meaningful claim rather than a hopeful one.

    If this ever fails, do NOT chase the resume tests -- the function stopped being reproducible and
    every downstream bit-identity assertion below is measuring nothing.
    """
    for mode in _TD_MODES:
        a_x, a_th = _gen_td(mode, seed=7)
        b_x, b_th = _gen_td(mode, seed=7)
        assert torch.equal(a_x, b_x), f"{mode}: conditioning differs between two identical runs"
        assert torch.equal(a_th, b_th), f"{mode}: targets differ between two identical runs"
        c_x, _ = _gen_td(mode, seed=8)
        assert not torch.equal(a_x, c_x), f"{mode}: the seed does not affect the output at all"


class _KillRun(BaseException):
    """Stands in for WorkerCancelled: a BaseException, so it passes through the OOM retries'
    deliberately narrow `except RuntimeError` exactly as a real GUI cancel does."""


def _kill_at(batch_index):
    """Patch gen_stats to abort partway through batch `batch_index`. gen_stats is the right seam: it
    sits INSIDE the batch closure and OUTSIDE _gen_obs_one, which is where the 2026-08-11 retrain
    actually died."""
    real = pipeline_mod.gen_stats
    seen = {"n": -1, "last": None}

    def _spy(x_spont, *a, **k):
        if seen["last"] is not pipeline_mod._BATCH_TAG:
            seen["last"] = pipeline_mod._BATCH_TAG
            seen["n"] += 1
        if seen["n"] >= batch_index:
            raise _KillRun(f"killed during batch {seen['n']}")
        return real(x_spont, *a, **k)
    return real, _spy


def _ck(tmp, **over):
    d = dict(dir=tmp, identity={"model": "NADROWSKI", "run_size": 4, "n_runs": 6, "mode": "chi"},
             probe=torch.linspace(0, 1, 21, dtype=torch.float64).reshape(7, 3), V=None, every=2)
    d.update(over)
    return d


def test_the_training_generator_passes_the_eigenvalues_to_the_cache_header(monkeypatch, tmp_path):
    """gen_training_data hands the checkpoint's eigenvalues to the header it creates before the first
    simulation."""
    from core.SBI import training_checkpoint as tc
    handed = {}

    class _Stop(Exception):
        pass

    def _create(path, identity, **kw):
        handed.update(kw)
        raise _Stop

    monkeypatch.setattr(tc, "create", _create)
    with pytest.raises(_Stop):
        _gen_td("chi", seed=3, n_runs=2, run_size=4, checkpoint=_ck(tmp_path / "c", fisher_eigenvalues=[3.0, 2.0, 1.0]))
    assert handed["fisher_eigenvalues"] == [3.0, 2.0, 1.0]


def test_a_resumed_training_run_is_bit_identical_to_an_uninterrupted_one():
    """THE test the training checkpoint (the simulation cache) exists to pass.

    Three runs at the same seeds: one straight through, one killed partway, and a resume of that
    second one. The resume's output must equal the uninterrupted output BIT FOR BIT -- not merely
    'the right shape' and not 'statistically similar'. Anything less means the second half of a
    resumed multi-day run was drawn from a different distribution than the first, which is the exact
    failure the checkpoint design records as worse than crashing.

    Exercises both write paths: the cadence write (every=2) and the on-the-way-out write in the
    BaseException handler, which is what a GUI cancel takes.
    """
    import tempfile
    from core.SBI import training_checkpoint as tc
    tmp = Path(tempfile.mkdtemp())
    n_runs, run_size, kill = 6, 4, 3

    ref_x, ref_th = _gen_td("chi", seed=11, n_runs=n_runs, run_size=run_size)

    real, spy = _kill_at(kill)
    try:
        pipeline_mod.gen_stats = spy
        try:
            _gen_td("chi", seed=11, n_runs=n_runs, run_size=run_size,
                    checkpoint=_ck(tmp / "a", resume="never"))
        except _KillRun:
            pass
        else:
            raise AssertionError("the injected kill did not propagate -- it was swallowed")
    finally:
        pipeline_mod.gen_stats = real

    st = tc.peek(tmp / "a")
    assert st and 0 < st["batches_done"] < n_runs, st
    assert st["batches_done"] == kill, (
        f"committed {st['batches_done']} batches, expected {kill}: the cadence write covered "
        f"[0,2) and the cancel handler should have added batch 2")

    got_x, got_th = _gen_td("chi", seed=11, n_runs=n_runs, run_size=run_size,
                            checkpoint=_ck(tmp / "a", resume="require"))
    assert got_x.shape == ref_x.shape, (tuple(got_x.shape), tuple(ref_x.shape))
    assert torch.equal(got_x, ref_x), (
        "a resumed run is NOT bit-identical to an uninterrupted one; "
        f"max|diff| = {float((got_x - ref_x).abs().max())}")
    assert torch.equal(got_th, ref_th), "the latent TARGETS diverged across the resume"
    assert tc.peek(tmp / "a")["complete"] is True


def test_a_resume_keeps_the_stratification_schedule_identical():
    """The (t_scale, T) schedule must come from the header, not a redraw.

    SobolEngine(scramble=True) consumes the torch global RNG AT CONSTRUCTION and _draw_and_filter's
    accept count is geometry-dependent, so a rebuilt schedule is a DIFFERENT stratification -- and
    because every row's t_scale is overridden to its batch's value, that silently changes the
    training distribution rather than crashing. This is the assertion that would catch someone
    'simplifying' the resume by re-deriving the schedule from the seed.
    """
    import tempfile
    from core.SBI import training_checkpoint as tc
    tmp = Path(tempfile.mkdtemp())
    n_runs, run_size = 6, 4
    _gen_td("chi", seed=5, n_runs=n_runs, run_size=run_size, checkpoint=_ck(tmp / "s"))
    h = tc.read_header(tmp / "s")
    before_ts, before_T = h["batch_t_scales"].clone(), h["batch_Ts"].clone()

    real, spy = _kill_at(2)
    try:
        pipeline_mod.gen_stats = spy
        try:
            _gen_td("chi", seed=5, n_runs=n_runs, run_size=run_size,
                    checkpoint=_ck(tmp / "k", resume="never"))
        except _KillRun:
            pass
    finally:
        pipeline_mod.gen_stats = real
    _gen_td("chi", seed=5, n_runs=n_runs, run_size=run_size,
            checkpoint=_ck(tmp / "k", resume="require"))

    h2 = tc.read_header(tmp / "k")
    assert torch.equal(h2["batch_t_scales"], before_ts), "the schedule changed across the seam"
    assert torch.equal(h2["batch_Ts"], before_T)
    # write-once: a resume must not rewrite the header at all
    assert torch.equal(tc.read_header(tmp / "k")["inits"], h["inits"])


def test_resume_modes_never_and_require_refuse_the_wrong_situation():
    """'never' must not clobber a live checkpoint -- days of simulation behind a typo -- and
    'require' must not silently start from zero when the thing it was told to resume is absent."""
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    try:
        _gen_td("chi", seed=3, n_runs=2, run_size=4, checkpoint=_ck(tmp / "none", resume="require"))
    except Refusal as e:
        assert "no resumable checkpoint" in str(e) and e.field == "resume", e
    else:
        raise AssertionError("resume='require' accepted a missing checkpoint")

    _gen_td("chi", seed=3, n_runs=2, run_size=4,
            checkpoint=_ck(tmp / "live", identity={"model": "NADROWSKI", "run_size": 4,
                                                   "n_runs": 2, "mode": "chi"}, every=1))
    try:
        _gen_td("chi", seed=3, n_runs=2, run_size=4,
                checkpoint=_ck(tmp / "live", identity={"model": "NADROWSKI", "run_size": 4,
                                                       "n_runs": 2, "mode": "chi"},
                               every=1, resume="never"))
    except Refusal as e:
        assert "already exists" in str(e) and e.field == "resume", e
    else:
        raise AssertionError("resume='never' silently overwrote a completed checkpoint")


def test_a_complete_checkpoint_short_circuits_generation_entirely():
    """The 'died during NN TRAINING' path, which is the expensive one to get wrong.

    Data generation is the multi-day part; the flow fit that follows is hours. If training dies after
    generation completed -- an OOM in append_simulations, a bad hyperparameter, a reboot -- re-running
    must reuse the finished rows rather than re-simulate for days. A complete checkpoint therefore
    runs ZERO batches and returns exactly what it stored.
    """
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    ref_x, ref_th = _gen_td("chi", seed=31, n_runs=3, run_size=4, checkpoint=_ck(tmp / "c", every=1))

    real = pipeline_mod.gen_stats
    calls = []

    def _count(x_spont, *a, **k):
        calls.append(1)
        return real(x_spont, *a, **k)
    try:
        pipeline_mod.gen_stats = _count
        got_x, got_th = _gen_td("chi", seed=31, n_runs=3, run_size=4,
                                checkpoint=_ck(tmp / "c", every=1))
    finally:
        pipeline_mod.gen_stats = real

    assert not calls, f"a completed checkpoint re-simulated {len(calls)} time(s) instead of loading"
    assert torch.equal(got_x, ref_x) and torch.equal(got_th, ref_th)


@pytest.mark.parametrize("every, kill, resume", [(2, 3, "require"), (4, 1, "auto")],
                         ids=["after_a_commit", "before_any_commit"])
def test_a_continued_cache_sets_aside_the_shards_a_stopped_save_never_committed(every, kill, resume,
                                                                                caplog, monkeypatch):
    """A save writes its shards and then replaces state.pt, so a process killed between the two leaves
    shards that end past batches_done. The save a cancel makes on the way out ends at the batch the
    cancel reached, off the cadence, so the continued run's own first commit from the same batch has
    another name. Left among the shards, the orphan joins every load once batches_done passes its end,
    and the load reads its batches twice and refuses the whole cache -- at the end of a run that took
    weeks.

    So the run that continues the cache moves every shard past the batch it starts from out of the
    shards folder, before it commits: when it resumes committed batches, and when none were committed
    yet and it starts the cache over. Moved, not deleted -- the files are kept, byte for byte, in a
    numbered folder beside the shards that no load reads. Driven through the production path -- a
    cancel's save, the state put back one generation as the kill leaves it, the continued run to
    completion, and the load a later call makes of the complete cache (the flow retrained from it,
    say)."""
    import shutil
    import tempfile
    from core.SBI import training_checkpoint as tc
    from tests._fixtures import stand_in_gen_obs
    monkeypatch.setattr(pipeline_mod, "gen_obs", stand_in_gen_obs)
    d = Path(tempfile.mkdtemp()) / "c"
    n_runs, run_size = 6, 4
    committed = kill // every * every            # the last cadence commit before the cancel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        real, spy = _kill_at(kill)
        monkeypatch.setattr(pipeline_mod, "gen_stats", spy)
        with pytest.raises(_KillRun):
            _gen_td("chi", seed=11, n_runs=n_runs, run_size=run_size,
                    checkpoint=_ck(d, every=every, resume="never"))
        monkeypatch.setattr(pipeline_mod, "gen_stats", real)
        assert tc.peek(d)["batches_done"] == kill, "the cancel's save did not commit"
        # The kill lands after that save renamed its shards and before its state replace: state.pt is
        # still the generation before, which the save had already copied to state.prev.pt.
        shutil.copyfile(d / "state.prev.pt", d / "state.pt")
        assert tc.peek(d)["batches_done"] == committed
        orphan = [d / "shards" / f"{p}_{committed:06d}_{kill:06d}.pt" for p in ("x", "th")]
        assert all(f.exists() for f in orphan), orphan
        orphan_bytes = [f.read_bytes() for f in orphan]

        caplog.clear()
        x, th = _gen_td("chi", seed=11, n_runs=n_runs, run_size=run_size,
                        checkpoint=_ck(d, every=every, resume=resume))
        assert tc.peek(d)["complete"] is True and tc.peek(d)["batches_done"] == n_runs
        x2, th2 = _gen_td("chi", seed=11, n_runs=n_runs, run_size=run_size,
                          checkpoint=_ck(d, every=every, resume="require"))
    assert torch.equal(x2, x) and torch.equal(th2, th), "the complete cache reads back other rows"
    assert not any(f.exists() for f in orphan), "the uncommitted shards are still among the shards"
    aside = d / "uncommitted" / "1"
    assert [(aside / f.name).read_bytes() for f in orphan] == orphan_bytes, \
        "the uncommitted shards were not kept, byte for byte, in the set-aside folder"
    assert sorted(p.name for p in aside.iterdir()) == sorted(f.name for f in orphan)
    ranges = sorted(tuple(int(v) for v in f.stem.split("_")[1:3]) for f in (d / "shards").glob("x_*.pt"))
    assert [a for a, _ in ranges] == [0] + [b for _, b in ranges[:-1]] and ranges[-1][1] == n_runs, \
        f"the shards left do not run end to end from 0 to {n_runs}: {ranges}"
    said = [r for r in caplog.records if r.getMessage().startswith("[checkpoint] moved")]
    assert len(said) == 1 and said[0].levelname == "INFO", [r.getMessage() for r in said]
    for part in ("moved 2 uncommitted shard files", f"batches [{committed}, {kill})", str(aside),
                 f"past batch {committed}"):
        assert part in said[0].getMessage(), (part, said[0].getMessage())


def test_a_resume_from_the_fallback_state_file_moves_nothing_and_warns(caplog, monkeypatch):
    """peek falls back to state.prev.pt when state.pt cannot be read, and then the count it reports
    is one generation old: the shards past it may be COMMITTED by state.pt, and a read failure can be
    transient. So a resume that read the fallback moves nothing aside. It says so at warning level,
    naming the files it left and the repair, and the committed rows are all still there once state.pt
    reads again. The resumed run is stopped inside its first batch, where a stop commits nothing."""
    import tempfile
    from core.SBI import training_checkpoint as tc
    from tests._fixtures import stand_in_gen_obs
    monkeypatch.setattr(pipeline_mod, "gen_obs", stand_in_gen_obs)
    d = Path(tempfile.mkdtemp()) / "c"
    n_runs, run_size = 6, 4
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        real, spy = _kill_at(3)
        monkeypatch.setattr(pipeline_mod, "gen_stats", spy)
        with pytest.raises(_KillRun):
            _gen_td("chi", seed=11, n_runs=n_runs, run_size=run_size,
                    checkpoint=_ck(d, every=2, resume="never"))
        monkeypatch.setattr(pipeline_mod, "gen_stats", real)
        assert tc.peek(d)["batches_done"] == 3        # [0, 2) at the cadence, [2, 3) on the way out
        good_state = (d / "state.pt").read_bytes()
        (d / "state.pt").write_bytes(b"\x00\x01 unreadable for now")
        assert tc.peek(d)["_state_file"] == "state.prev.pt" and tc.peek(d)["batches_done"] == 2
        committed_past = [d / "shards" / f"{p}_000002_000003.pt" for p in ("x", "th")]

        real, spy = _kill_at(0)
        monkeypatch.setattr(pipeline_mod, "gen_stats", spy)
        caplog.clear()
        with pytest.raises(_KillRun):
            _gen_td("chi", seed=11, n_runs=n_runs, run_size=run_size,
                    checkpoint=_ck(d, every=2, resume="require"))
        monkeypatch.setattr(pipeline_mod, "gen_stats", real)
    assert all(f.exists() for f in committed_past), "a resume from the fallback moved committed rows"
    assert not (d / "uncommitted").exists()
    assert not [r for r in caplog.records if r.getMessage().startswith("[checkpoint] moved")]
    said = [r for r in caplog.records if r.getMessage().startswith("[checkpoint] state.pt could not be read")]
    assert len(said) == 1 and said[0].levelname == "WARNING", [r.getMessage() for r in caplog.records]
    for part in ("x_000002_000003.pt", "th_000002_000003.pt", "batches [2, 3)", str(d / "shards"),
                 "copy state.prev.pt over it"):
        assert part in said[0].getMessage(), (part, said[0].getMessage())

    (d / "state.pt").write_bytes(good_state)          # the read failure passes
    x, th = tc.load_rows(d, tc.peek(d)["batches_done"], run_size)
    assert x.shape[0] == 3 * run_size and th.shape[0] == 3 * run_size, "committed rows were lost"


def test_checkpointing_off_writes_nothing_and_changes_nothing(store):
    """checkpoint=None is the whole backward-compatibility story: every caller that wants no cache
    (``analysis.gen_cal_data`` among them) passes nothing and must be untouched -- same bytes out,
    and no disk written."""
    a_x, a_th = _gen_td("chi", seed=21, n_runs=2, run_size=4)
    b_x, b_th = _gen_td("chi", seed=21, n_runs=2, run_size=4)
    assert torch.equal(a_x, b_x) and torch.equal(a_th, b_th)
    assert not list(store.kind_dir("simulation").glob("*")), \
        "checkpointing was off but the store's simulation directory gained something"


def test_the_cache_size_estimate_counts_every_target_column(monkeypatch, tmp_path):
    """The pre-flight's cache size counts one float32 column per inferred parameter, not a fixed eight:
    10,000 x 2,048 chi rows of 122 conditioning columns and 13 targets are 10.3 GiB."""
    from tests._fixtures import stand_in_gen_obs
    got = pipeline_mod._cache_size_bytes(10_000, 2048, chi_mode=True, chi_k_pad=12, n_targets=13)
    assert got == 10_000 * 2048 * (SUMMARY_WIDTH + 1 + config.CHI_ELEM_W * 12 + 13) * 4
    assert f"{got / 2 ** 30:.1f}" == "10.3"
    assert pipeline_mod._cache_size_bytes(1, 1, chi_mode=False, chi_k_pad=None, n_targets=13) == (SUMMARY_WIDTH + 1 + 8 + 13) * 4
    seen = {}

    class _Stop(Exception):
        pass

    def _spy(n_runs, run_size, **k):
        seen.update(k, n_runs=n_runs, run_size=run_size)
        raise _Stop
    monkeypatch.setattr(pipeline_mod, "gen_obs", stand_in_gen_obs)
    monkeypatch.setattr(pipeline_mod, "_cache_size_bytes", _spy)
    with pytest.raises(_Stop):
        _gen_td("chi", seed=3, n_runs=2, run_size=4, checkpoint=_ck(tmp_path / "d"))
    assert seen == {"n_runs": 2, "run_size": 4, "chi_mode": True, "chi_k_pad": 4, "n_targets": 13}, seen


# ── the masked-probe run total ─────────────────────────────────────────────────────────────────────
# The generator tests below run through the real batch loop with pipeline.gen_obs replaced by the
# shared stand-in simulator. Its passive trace peaks at angular frequency 1 in the model's own time,
# so every row of a batch (all drawn at the cell's truth) has the same peak, and a probe is masked in
# every row or in none: a probe is masked when the batch's duration draw leaves it under the cycle
# floor at that batch's (t_scale, T) stratum. Each test checks that some committed batch masked part of
# its probes, so a tally that miscounts cannot hide behind all-or-nothing batches.
def test_the_probe_ledger_commits_each_batch_once_and_drops_abandoned_attempts():
    """Counts are committed only after a batch's rows are stored: a range re-run in halves replaces the
    report it overlaps, an attempt the retry loop abandons is discarded, and batches commit in order."""
    L = pipeline_mod._BatchProbeLedger()
    L.add(0, 8, 5, 24)                   # the whole batch, reported before it ran out of memory
    L.add(0, 4, 2, 12)                   # re-run in halves
    L.add(4, 8, 1, 12)
    L.commit(0)
    assert L.committed == [(3, 24)]
    L.add(0, 8, 7, 24)
    L.discard()
    L.add(0, 8, 4, 24)
    L.commit(1)
    L.commit(2)
    assert L.committed == [(3, 24), (4, 24), (0, 0)]
    with pytest.raises(RuntimeError):
        L.commit(7)
    resumed = pipeline_mod._BatchProbeLedger(committed=[[1, 10], [2, 10]])
    resumed.add(0, 4, 3, 10)
    resumed.commit(2)
    assert resumed.committed == [(1, 10), (2, 10), (3, 10)] and resumed.first_batch == 0
    partial = pipeline_mod._BatchProbeLedger(first_batch=5)
    partial.add(0, 4, 1, 8)
    partial.commit(5)
    assert partial.committed == [(1, 8)] and partial.first_batch == 5


def test_the_probe_ledger_summary_names_its_scope_and_spread():
    L = pipeline_mod._BatchProbeLedger(committed=[(1, 10), (3, 10), (2, 20)])
    assert L.summary_line("every committed batch of the simulation cache") == (
        "[chi] masked probes: 6 of 40 (15.0%) over 3 batches, every committed batch of the simulation "
        "cache; per batch 10.0-30.0%, median 10.0%")
    assert pipeline_mod._BatchProbeLedger().summary_line("this process only (no simulation cache)") == (
        "[chi] masked probes: none counted, this process only (no simulation cache)")


def _masked_lines(caplog) -> list:
    """The pipeline's masked-probe run-total records, as (level, message)."""
    return [(r.levelname, r.getMessage()) for r in caplog.records
            if r.name == pipeline_mod.__name__ and r.getMessage().startswith("[chi] masked probes")]


def _warned_masked(caught) -> int:
    """The sum of the per-block masked-probe warnings in a warnings capture."""
    import re
    pattern = re.compile(r"chi: (\d+)/\d+ probes masked")
    return sum(int(m.group(1)) for w in caught for m in [pattern.search(str(w.message))] if m)


def _probe_shapes(monkeypatch) -> list:
    """Wrap gen_chi_raw so each call records its (rows, probes)."""
    real, seen = pipeline_mod.gen_chi_raw, []

    def _raw(*a, **k):
        out = real(*a, **k)
        seen.append(tuple(out[0].shape))
        return out
    monkeypatch.setattr(pipeline_mod, "gen_chi_raw", _raw)
    return seen


def _tally_spy(monkeypatch) -> dict:
    """Wrap the batch probe tally's add, discard and commit. Records each add's (lo, hi, masked, total),
    the number of discards, and the (masked, total) each commit appended."""
    cls, seen = pipeline_mod._BatchProbeLedger, {"adds": [], "discards": 0, "commits": []}
    real_add, real_discard, real_commit = cls.add, cls.discard, cls.commit

    def add(self, lo, hi, masked, total, record=None):
        seen["adds"].append((lo, hi, masked, total))
        return real_add(self, lo, hi, masked, total, record)

    def discard(self):
        seen["discards"] += 1
        return real_discard(self)

    def commit(self, batch_k):
        real_commit(self, batch_k)
        seen["commits"].append(self.committed[-1])
    monkeypatch.setattr(cls, "add", add)
    monkeypatch.setattr(cls, "discard", discard)
    monkeypatch.setattr(cls, "commit", commit)
    return seen


def test_the_masked_probe_total_is_logged_once_for_a_run_without_a_cache(caplog, monkeypatch):
    """A chi run with no simulation cache logs one information record: the per-block masked warnings
    summed, of every probe simulated, over its three batches, scoped to this process. Forced and
    spontaneous runs simulate no probes and log none."""
    from tests._fixtures import stand_in_gen_obs
    monkeypatch.setattr(pipeline_mod, "gen_obs", stand_in_gen_obs)
    shapes = _probe_shapes(monkeypatch)
    tally = _tally_spy(monkeypatch)
    caplog.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _gen_td("chi", seed=7, n_runs=3, run_size=4)
    masked, total = _warned_masked(caught), sum(b * k for b, k in shapes)
    assert any(0 < m < t for m, t in tally["commits"]), tally["commits"]
    lines = _masked_lines(caplog)
    assert len(lines) == 1 and lines[0][0] == "INFO", lines
    assert f"{masked:,} of {total:,}" in lines[0][1], (masked, total, lines)
    assert "over 3 batches" in lines[0][1] and "this process only (no simulation cache)" in lines[0][1], lines
    for mode in ("forced", "spontaneous"):
        caplog.clear()
        _gen_td(mode, seed=5, n_runs=1, run_size=2)
        assert not _masked_lines(caplog), (mode, _masked_lines(caplog))


def test_the_masked_probe_total_covers_every_committed_batch_across_a_resume(caplog, monkeypatch):
    """The counts ride in the simulation cache beside the rows, so a run killed partway and resumed
    logs the same total as one that ran straight through, and so does a later call that finds the
    cache complete. Each run writes at its own cadence, so each of the three writes carries the
    counts: the reference writes after its second batch and at the end, the killed run only on its
    way out, and the resume after its last batch."""
    import tempfile
    from core.SBI import training_checkpoint as tc
    from tests._fixtures import stand_in_gen_obs
    monkeypatch.setattr(pipeline_mod, "gen_obs", stand_in_gen_obs)
    tmp = Path(tempfile.mkdtemp())
    n_runs = 3

    def _line():
        lines = _masked_lines(caplog)
        assert len(lines) == 1 and lines[0][0] == "INFO", lines
        return lines[0][1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        caplog.clear()
        _gen_td("chi", seed=11, n_runs=n_runs, run_size=4, checkpoint=_ck(tmp / "ref", every=2))
        ref_line = _line()
        assert "every committed batch of the simulation cache" in ref_line, ref_line
        ref = tc.peek(tmp / "ref")["chi_masked"]
        assert len(ref) == n_runs and all(t > 0 for _, t in ref), ref
        assert any(0 < m < t for m, t in ref), ref

        real, spy = _kill_at(2)
        monkeypatch.setattr(pipeline_mod, "gen_stats", spy)
        with pytest.raises(_KillRun):
            _gen_td("chi", seed=11, n_runs=n_runs, run_size=4,
                    checkpoint=_ck(tmp / "a", every=3, resume="never"))
        monkeypatch.setattr(pipeline_mod, "gen_stats", real)
        assert pipeline_mod._ACTIVE_LEDGER is None, "a killed run left its batch probe tally active"
        assert tc.peek(tmp / "a")["chi_masked"] == ref[:2]

        caplog.clear()
        _gen_td("chi", seed=11, n_runs=n_runs, run_size=4,
                checkpoint=_ck(tmp / "a", every=1, resume="require"))
        assert _line() == ref_line
        assert tc.peek(tmp / "a")["chi_masked"] == ref

        caplog.clear()
        _gen_td("chi", seed=11, n_runs=n_runs, run_size=4,
                checkpoint=_ck(tmp / "a", every=1, resume="require"))
        assert _line() == ref_line


def test_a_resume_from_a_cache_without_per_batch_counts_says_the_total_covers_only_this_process(caplog, monkeypatch):
    """A cache committed before the counts were kept has none for its first batches. It still resumes;
    the total then covers only the batches this process generated and says so, and the cache is never
    given counts for batches nobody counted -- not when this process commits more, and not when a later
    call finds the cache complete."""
    import tempfile
    from core.SBI import training_checkpoint as tc
    from tests._fixtures import stand_in_gen_obs
    monkeypatch.setattr(pipeline_mod, "gen_obs", stand_in_gen_obs)
    tmp = Path(tempfile.mkdtemp())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        real, spy = _kill_at(2)
        monkeypatch.setattr(pipeline_mod, "gen_stats", spy)
        with pytest.raises(_KillRun):
            _gen_td("chi", seed=11, n_runs=4, run_size=4,
                    checkpoint=_ck(tmp / "old", every=1, resume="never"))
        monkeypatch.setattr(pipeline_mod, "gen_stats", real)
    assert pipeline_mod._ACTIVE_LEDGER is None, "a killed run left its batch probe tally active"
    for name in ("state.pt", "state.prev.pt"):
        path = tmp / "old" / name
        if path.exists():
            st = torch.load(str(path), map_location="cpu", weights_only=False)
            st.pop("chi_masked", None)
            torch.save(st, str(path))
    assert tc.peek(tmp / "old")["batches_done"] == 2 and "chi_masked" not in tc.peek(tmp / "old")

    shapes = _probe_shapes(monkeypatch)
    tally = _tally_spy(monkeypatch)
    caplog.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        x, _th = _gen_td("chi", seed=11, n_runs=4, run_size=4,
                         checkpoint=_ck(tmp / "old", every=1, resume="require"))
    masked, total = _warned_masked(caught), sum(b * k for b, k in shapes)
    assert any(0 < m < t for m, t in tally["commits"]), tally["commits"]
    assert any(r.getMessage().startswith("[checkpoint] resuming at batch 2/4") for r in caplog.records)
    lines = _masked_lines(caplog)
    assert len(lines) == 1 and lines[0][0] == "INFO", lines
    for part in ("over 2 batches", "only the batches this process generated", "first 2 batches",
                 f"{masked:,} of {total:,}"):
        assert part in lines[0][1], (part, lines)
    assert x.shape[0] == 16, tuple(x.shape)
    assert "chi_masked" not in tc.peek(tmp / "old")

    caplog.clear()
    _gen_td("chi", seed=11, n_runs=4, run_size=4, checkpoint=_ck(tmp / "old", every=1, resume="require"))
    assert [m for _, m in _masked_lines(caplog)] == [
        "[chi] masked probes: none counted, only the batches this process generated; the cache's first "
        "4 batches were committed without per-batch counts"], _masked_lines(caplog)
    assert tc.peek(tmp / "old")["complete"] is True and "chi_masked" not in tc.peek(tmp / "old")


def _oom_error():
    """The out-of-memory error the batch loop sees from a chi batch: the raw driver form, wrapped."""
    from core.Simulator.simulator import SimulationError
    return SimulationError("chi batch failed: AcceleratorError: CUDA error: out of memory")


def test_a_batch_re_run_in_halves_is_counted_once(monkeypatch):
    """Row halving runs one batch as several row ranges under one batch tag, and an out-of-memory error
    raised after gen_chi_block returned leaves a report for the failed full range. The halves replace
    it, so the batch commits the halves' counts and nothing more."""
    from tests._fixtures import stand_in_gen_obs
    monkeypatch.setattr(pipeline_mod, "gen_obs", stand_in_gen_obs)
    monkeypatch.setattr(pipeline_mod, "_BUDGET_CAP_ELEMENTS", pipeline_mod._BUDGET_CAP_ELEMENTS)
    monkeypatch.setattr(pipeline_mod, "_budget_clean_runs", pipeline_mod._budget_clean_runs)
    monkeypatch.setattr(pipeline_mod, "_MIN_SIM_CHUNK", 1)
    tally = _tally_spy(monkeypatch)
    real = pipeline_mod._subset_probe_rows

    def _subset(block, *a, **k):
        if block.shape[0] > 2:
            raise _oom_error() from torch.AcceleratorError("CUDA error: out of memory")
        return real(block, *a, **k)
    monkeypatch.setattr(pipeline_mod, "_subset_probe_rows", _subset)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _gen_td("chi", seed=11, n_runs=1, run_size=4)
    assert [(lo, hi) for lo, hi, _, _ in tally["adds"]] == [(0, 4), (0, 2), (2, 4)], tally
    halves = tally["adds"][1:]
    assert tally["commits"] == [(sum(a[2] for a in halves), sum(a[3] for a in halves))], tally
    assert 0 < tally["commits"][0][0] < tally["commits"][0][1], tally


def test_an_abandoned_batch_attempt_is_discarded_before_the_re_run(monkeypatch):
    """The batch-level retry re-runs a whole batch after both halving ladders gave up. The abandoned
    attempt's counts are discarded before the re-run, and the batch commits the re-run's."""
    from tests._fixtures import stand_in_gen_obs
    monkeypatch.setattr(pipeline_mod, "gen_obs", stand_in_gen_obs)
    monkeypatch.setattr(pipeline_mod, "_BUDGET_CAP_ELEMENTS", pipeline_mod._BUDGET_CAP_ELEMENTS)
    monkeypatch.setattr(pipeline_mod, "_budget_clean_runs", pipeline_mod._budget_clean_runs)
    monkeypatch.setattr(pipeline_mod, "_MIN_SIM_CHUNK", 64)
    monkeypatch.setattr(config, "TRAINING_BATCH_RETRY_DELAYS_S", (0.0,))
    tally = _tally_spy(monkeypatch)
    real, calls = pipeline_mod._subset_probe_rows, []

    def _subset(block, *a, **k):
        calls.append(block.shape[0])
        if len(calls) == 1:
            raise _oom_error() from torch.AcceleratorError("CUDA error: out of memory")
        return real(block, *a, **k)
    monkeypatch.setattr(pipeline_mod, "_subset_probe_rows", _subset)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _gen_td("chi", seed=11, n_runs=1, run_size=4)
    assert tally["discards"] == 1, tally
    assert [(lo, hi) for lo, hi, _, _ in tally["adds"]] == [(0, 4), (0, 4)], tally
    assert tally["commits"] == [tuple(tally["adds"][1][2:])], tally
    assert 0 < tally["commits"][0][0] < tally["commits"][0][1], tally


# ── the training checkpoint (the simulation cache): the atomic write and the store (no simulation) ──
def _ckpt_ident(**over):
    base = {"model": "NADROWSKI", "run_size": 4, "n_runs": 6, "chi_mode": True, "chi_k_pad": 12,
            "t_scale_bounds": (1.0, 40.0), "nd_dim": 10}
    base.update(over)
    return base


def test_atomic_torch_save_never_leaves_a_partial_file():
    """The destination is either the whole old file or the whole new one.

    A failure mid-write must leave the PREVIOUS content readable, because the checkpoint's commit
    point is a single small file that is rewritten every interval -- if that write can be torn, the
    thing meant to survive a crash is itself the thing a crash corrupts.
    """
    import tempfile
    from core.Helpers import file_manager
    d = Path(tempfile.mkdtemp())
    p = d / "state.pt"
    file_manager.atomic_torch_save({"batches_done": 1}, p)
    assert torch.load(str(p), weights_only=False)["batches_done"] == 1

    real_save = torch.save

    def _boom(obj, f, *a, **k):
        real_save(obj, f, *a, **k)          # the tmp file really is written...
        raise OSError("disk full")          # ...and then the write fails before the rename
    torch.save = _boom
    try:
        try:
            file_manager.atomic_torch_save({"batches_done": 2}, p)
        except OSError:
            pass
        else:
            raise AssertionError("the injected failure did not propagate")
    finally:
        torch.save = real_save
    assert torch.load(str(p), weights_only=False)["batches_done"] == 1, \
        "a failed write clobbered the previous checkpoint -- the one thing it must never do"
    file_manager.atomic_torch_save({"batches_done": 3}, p)
    assert torch.load(str(p), weights_only=False)["batches_done"] == 3
    # The partial temp is cleaned up. Harmless if left (nothing reads a .tmp), but a checkpoint
    # writes every N batches, so a recurring failure would litter one per attempt beside the file it
    # failed to replace -- precisely where someone is trying to read a failing run.
    assert not (d / "state.pt.tmp").exists(), "a failed write left its temp file behind"


def test_checkpoint_identity_digest_is_stable_and_field_sensitive():
    """The digest routes a config to its directory, so it must not depend on dict order or on
    tuple-vs-list, and must change when any identity field changes -- otherwise two different runs
    share a directory and their rows interleave."""
    from core.SBI import training_checkpoint as tc
    a = _ckpt_ident()
    assert tc.identity_digest(a) == tc.identity_digest(dict(reversed(list(a.items()))))
    assert tc.identity_digest(a) == tc.identity_digest(_ckpt_ident(t_scale_bounds=[1.0, 40.0]))
    for key, val in (("run_size", 8), ("n_runs", 123), ("chi_k_pad", 6), ("model", "HOPF"),
                     ("chi_mode", False)):
        assert tc.identity_digest(a) != tc.identity_digest(_ckpt_ident(**{key: val})), key
    assert len(tc.identity_digest(a)) == 12


def test_a_rebuilt_prior_routes_to_a_different_checkpoint():
    """The box does not identify a PRIOR, and the training rows are drawn from the prior.

    `_gmm_fingerprint`'s own docstring says two runs over the same box produce different fits. So
    without the fingerprint in the identity, rebuilding the prior and restarting would resume into
    the SAME directory and splice rows drawn from two different distributions -- with every declared
    field still matching, so nothing would complain. This is also what makes the runbook's "save your
    prior and reuse it" a guard rather than advice: without it that instruction would be untrue.
    """
    from core import cli as _cli, registry as _reg
    from core.SBI import training_checkpoint as tc
    m = "NADROWSKI"
    cfg = _cli.make_sim_config(m, VALID_LABELS[VALID_MODELS.index(m)], _reg.state_dep_drift(m),
                               str(config.bounds_folder("nadrowski") / "master.txt"))

    def _gmm(seed):                       # same box, different fit -- exactly the rebuild case
        torch.manual_seed(seed)
        mix = torch.distributions.Categorical(probs=torch.rand(3))
        comp = torch.distributions.MultivariateNormal(torch.randn(3, 13),
                                                      torch.eye(13).expand(3, 13, 13))
        return torch.distributions.MixtureSameFamily(mix, comp)

    a, b = _gmm(1), _gmm(2)
    ia = orchestrator.training_identity(cfg, a, 2048, 5000)
    ib = orchestrator.training_identity(cfg, b, 2048, 5000)
    assert ia["prior_fingerprint"] and ia["prior_fingerprint"] != ib["prior_fingerprint"]
    assert tc.resolve_dir(ia) != tc.resolve_dir(ib), \
        "a rebuilt prior resolved to the SAME checkpoint directory; a resume would mix two priors"
    assert tc.resolve_dir(ia) == tc.resolve_dir(orchestrator.training_identity(cfg, a, 2048, 5000)), \
        "the same prior must resolve to the same directory, or a resume can never find its rows"




def test_fisher_eigenbasis_can_return_the_eigenvalues_its_columns_are_sorted_by():
    """V alone is an ORDERING of directions; the eigenvalues are the SCALE, and the scale is the
    question. "direction 12 is the least constrained" is compatible both with an experiment that
    measures everything tolerably (spread ~3x) and with one that measures four things and returns the
    prior for the rest (spread 1e6). They used to be computed here and thrown away, and recovering
    them afterwards costs a full Fisher re-run -- so the 2026-08-25 posterior can be decomposed only
    up to an ordering. See `python -m core identifiability rotation`.
    """
    from core.SBI.reparam import fisher_eigenbasis

    torch.manual_seed(0)
    Q, _ = torch.linalg.qr(torch.randn(5, 5, dtype=torch.float64))
    planted = torch.tensor([100.0, 10.0, 1.0, 0.1, 1e-9], dtype=torch.float64)
    F = Q @ torch.diag(planted) @ Q.T

    V, ev = fisher_eigenbasis(F, with_values=True)
    assert torch.allclose(ev, planted, rtol=1e-6), f"eigenvalues not recovered: {ev}"
    assert bool((ev[:-1] >= ev[1:]).all()), "eigenvalues are not descending"
    for j in range(5):
        assert torch.allclose(F @ V[:, j], ev[j] * V[:, j], atol=1e-6), \
            f"column {j} is not the eigenvector of eigenvalue {float(ev[j])}"
    # The near-null direction must be LAST -- every reader of V depends on that ordering.
    assert int(ev.argmin()) == 4

    # and the one-argument form is unchanged, because decorrelate.build_latent_fisher_rotation uses it
    assert torch.equal(fisher_eigenbasis(F), V)

def test_the_training_budget_routes_to_a_different_checkpoint():
    """THE HAZARD THAT MAKES THE GUI's BUDGET FIELDS DANGEROUS, pinned.

    `build_posterior`'s `num_runs` / `run_size_cap` are user-reachable from the Training step, and
    BOTH land in the checkpoint identity, which is digested into the checkpoint's DIRECTORY NAME. So
    nudging either does not adjust a running job -- it silently routes to a directory that does not
    exist yet and starts from zero, with no error anywhere. The old Posterior tab stated this inline
    (PosteriorPanel._budget_checkpoint) rather than in a tooltip; this is the premise it rested on.
    """
    from core import cli as _cli, registry as _reg
    from core.SBI import training_checkpoint as tc
    m = "NADROWSKI"
    cfg = _cli.make_sim_config(m, VALID_LABELS[VALID_MODELS.index(m)], _reg.state_dep_drift(m),
                               str(config.bounds_folder("nadrowski") / "master.txt"))
    torch.manual_seed(0)
    mix = torch.distributions.Categorical(probs=torch.rand(3))
    comp = torch.distributions.MultivariateNormal(torch.randn(3, 13),
                                                  torch.eye(13).expand(3, 13, 13))
    prior = torch.distributions.MixtureSameFamily(mix, comp)

    base = tc.resolve_dir(orchestrator.training_identity(cfg, prior, 2048, 5000))
    narrower = tc.resolve_dir(orchestrator.training_identity(cfg, prior, 1024, 5000))
    fewer = tc.resolve_dir(orchestrator.training_identity(cfg, prior, 2048, 2500))

    assert base != narrower, "halving the batch width kept the SAME checkpoint directory"
    assert base != fewer, "halving the batch count kept the SAME checkpoint directory"
    assert narrower != fewer
    assert base == tc.resolve_dir(orchestrator.training_identity(cfg, prior, 2048, 5000)), \
        "the same budget must resolve to the same directory, or nothing could ever resume"


def test_a_truncated_round_routes_to_its_own_checkpoint_and_the_amortized_digest_is_untouched():
    """⚠ THE REGION BELONGS TO THE SIMULATION CACHE'S IDENTITY, and the constraint that comes with it.

    A TSNPE round's rows are drawn from the prior RESTRICTED to a region, so its checkpoint identity
    must differ from the amortized run's at the same budget -- otherwise a round at the parent's
    budget resolves to the parent's directory, resumes its untruncated rows and, if that checkpoint
    is complete, simulates nothing while printing that it is restricted. So `truncation` is ALWAYS in
    the identity: None for an amortized run, the region's fields for a truncated one, and a round at
    its parent's budget keys a directory of its own. The constraint: identity_digest serialises the
    WHOLE dict, so the amortized identity must not move, and the golden digest below pins that.
    """
    from core import cli as _cli, registry as _reg
    from core.SBI import training_checkpoint as tc, truncate as _tr
    m = "NADROWSKI"
    cfg = _cli.make_sim_config(m, VALID_LABELS[VALID_MODELS.index(m)], _reg.state_dep_drift(m),
                               str(config.bounds_folder("nadrowski") / "master.txt"))
    cfg.hw = config.cpu_device()                    # the device is in the identity; pin it for the golden digest
    with torch.random.fork_rng():                   # this test's seed must not shift its neighbours' streams
        torch.manual_seed(3)
        mix = torch.distributions.Categorical(probs=torch.rand(3))
        comp = torch.distributions.MultivariateNormal(torch.randn(3, 13), torch.eye(13).expand(3, 13, 13))
        prior = torch.distributions.MixtureSameFamily(mix, comp)
        Q, _ = torch.linalg.qr(torch.randn(13, 13))
        Q2, _ = torch.linalg.qr(torch.randn(13, 13))

    ia = orchestrator.training_identity(cfg, prior, 2048, 5000)
    assert ia["truncation"] is None, "an amortized identity records truncation=None"
    # THE GOLDEN DIGEST. Computed once from this cfg/prior pair at the commit that added the region
    # to the identity; if it moves, every complete checkpoint on disk is orphaned. Update it only
    # deliberately, with a migration for the checkpoints on disk. Belongs to training-rows/5: the
    # record clock's name moved to "frame-exact/2" when every row took the corrected step wherever its
    # model admits it, so that no set simulated with the plain step at every step is ever continued;
    # such a set is kept and never resumed. The training-rows/4 digest this superseded was
    # "f553827c095b" (the record clock had joined the identity, so that no set simulated under the
    # older clock -- each cell at a time scale near its own, its drive started before the first frame
    # -- is ever continued), the training-rows/3 one "1d799334fcf7" (the units file's fingerprint had
    # joined it), and the training-rows/2 one "1912d2139359".
    assert tc.identity_digest(ia) == "8ee1847dc2ce", \
        f"the amortized identity moved to {tc.identity_digest(ia)} -- every checkpoint on disk is orphaned"
    assert set(ia) == {
        "format", "model", "prior_fingerprint", "mode", "param_keys", "nd_lows", "nd_highs",
        "rescale_lows", "rescale_highs", "log_params", "reparam_rotate", "run_size", "n_runs",
        "steady_idx", "dt_nd_min", "dt_exp", "t_min_exp", "t_max_exp", "t_scale_bounds", "n_grid",
        "spontaneous_only", "summary_flags", "feature_set_version", "chi_mode", "chi_layout",
        "chi_k_pad", "chi_elem_w", "chi_f0", "chi_freq_bounds", "chi_max_cycles", "device", "dtype",
        "truncation", "units_sha256", "record_clock"}, sorted(ia)
    assert tc.identity_digest(ia) == tc.identity_digest(
        orchestrator.training_identity(cfg, prior, 2048, 5000, truncation=None))

    r1 = _tr.TruncationRegion([0, 1], [-1.0, -1.0], [1.0, 1.0], level=0.999, n_latent=13, V=Q)
    it = orchestrator.training_identity(cfg, prior, 2048, 5000, truncation=r1)
    assert it["truncation"] == r1.identity_fields()
    assert it["truncation"]["V_digest"] == _tr.rotation_digest(Q) and it["truncation"]["hi"] == [1.0, 1.0]
    assert {k: v for k, v in it.items() if k != "truncation"} == {k: v for k, v in ia.items() if k != "truncation"}, \
        "the region changed another field"
    assert tc.resolve_dir(it) != tc.resolve_dir(ia), "a truncated round shares the amortized run's directory"
    assert tc.resolve_dir(it) == tc.resolve_dir(orchestrator.training_identity(cfg, prior, 2048, 5000, truncation=r1)), \
        "the same region must resolve to the same directory, or a round could never resume itself"
    wider = _tr.TruncationRegion([0, 1], [-1.0, -1.0], [1.0, 2.0], level=0.999, n_latent=13, V=Q)
    other_V = _tr.TruncationRegion([0, 1], [-1.0, -1.0], [1.0, 1.0], level=0.999, n_latent=13, V=Q2)
    unrotated = _tr.TruncationRegion([0, 1], [-1.0, -1.0], [1.0, 1.0], level=0.999, n_latent=13)
    dirs = {tc.resolve_dir(orchestrator.training_identity(cfg, prior, 2048, 5000, truncation=r))
            for r in (r1, wider, other_V, unrotated)}
    assert len(dirs) == 4, "two different regions resolved to one checkpoint directory"
    assert orchestrator.training_identity(cfg, prior, 2048, 5000, truncation=unrotated)["truncation"]["V_digest"] is None
    # the checkpoint store needs no change: verify() and the sibling scans iterate the union of keys,
    # so an amortized parent shows up as a one-field sibling of a truncated round
    diffs = {k for k in set(it) | set(ia) if tc._canonical(it.get(k)) != tc._canonical(ia.get(k))}
    assert diffs == {"truncation"}


def test_a_tsnpe_round_reuses_the_parents_basis_and_refuses_every_mismatch(caplog):
    """⚠ THE REGION-CARRIES-ITS-BASIS RULE, end to end through build_posterior, with ZERO simulation.

    The 2026-09-02 TSNPE round computed a FRESH Fisher rotation and enforced the parent's box in it:
    0.01% of the parent posterior survived and the ground truth did not -- a region drawn in one
    rotation and enforced in another. So a truncated round must (i) never call the Fisher, (ii)
    train under the region's own V and refuse a region whose probe disagrees with that bijection,
    (iii) refuse to resume a checkpoint stored under another V, (iv) refuse a config whose rotation
    flag disagrees with the region, (v) warn -- not refuse -- when the loaded cell's truth lies
    outside the box, and (vi) refuse a supplied prior other than the parent's, which the region
    names by fingerprint (2026-09-10).

    train_nn is stubbed to capture the plan and return a bare DirectPosterior, so the whole path up to
    the first TRAINING simulation runs for real (the tiny prior build does simulate, for seconds) and
    no training row is ever generated.

    The round's lines are records on core.orchestrator, read off caplog with their level; the GROUND
    TRUTH judgement is said ONCE, as the warning, so leg (v) pins the warning and the absence of a
    record repeating it.
    """
    from types import SimpleNamespace
    from core.SBI import reparam as _rp, truncate as _tr, training_checkpoint as _tc
    # Module-level (not defined here) so it pickles: every build_posterior call now auto-persists,
    # and pickle cannot serialize a class defined inside a function.
    from tests._fixtures import _FakeDP

    def _lp(post, latent=None, fingerprint=None, id_="p"):
        """A LoadedPosterior-shaped stand-in, matching tests/test_conditioning_repair.py's helper."""
        return SimpleNamespace(posterior=post, latent=latent if latent is not None else getattr(post, "latent", post),
                               fingerprint=fingerprint, id=id_, name="")

    def _lo(x, keys=None, digest=None):
        """A LoadedObservation-shaped stand-in, matching tests/test_conditioning_repair.py's helper."""
        return SimpleNamespace(x_obs=x, digest=digest or orchestrator.observation_digest(x), id="o", name="",
                               manifest=SimpleNamespace(config={"param_keys": list(keys)} if keys is not None else {}))

    seen = {}

    def _fisher_stub(*a, **k):
        raise AssertionError("a truncated round must never compute a fresh Fisher rotation: its region "
                             "would be enforced in another rotation than the one it was drawn in")

    def _train_stub(plan, **kw):
        seen["prior"] = plan.prior
        seen["checkpoint"] = plan.checkpoint
        return _FakeDP(), {"loss": []}

    labels = VALID_LABELS[VALID_MODELS.index("NADROWSKI")]
    import matplotlib.pyplot as plt
    sink = lambda title, fig: plt.close(fig)                      # noqa: E731 -- closing: no leaked figures
    saved_gen_prior = orchestrator.pipeline.gen_prior
    saved_fisher = orchestrator.decorrelate.build_latent_fisher_rotation
    saved_train_nn = pipeline_mod.train_nn
    try:
        cfg = cli.make_sim_config("NADROWSKI", labels, True,
                                  str(config.bounds_folder("nadrowski") / "master.txt"),
                                  reparam_rotate=True)
        cfg.hw = config.cpu_device()
        cfg.hw.batch_size = 8
        orchestrator.pipeline.gen_prior = _tiny_nadrowski_gen_prior
        lp = orchestrator.build_prior(cfg, None, True, fig_sink=sink)
        inferred_prior, force_prior = lp.prior, lp.force_prior
        orchestrator.decorrelate.build_latent_fisher_rotation = _fisher_stub
        pipeline_mod.train_nn = _train_stub

        P = len(cfg.params_dict) + len(cfg.rescale_params)
        T = orchestrator.build_inferred_bijection(cfg, log_params=orchestrator._log_params_for(cfg))
        torch.manual_seed(0)
        Q, _ = torch.linalg.qr(torch.randn(P, P))
        T_train = _rp.build_rotated_bijection(T, Q)
        probe = _tc.bijection_probe(T_train, P, device=cfg.hw.device)
        # The box is drawn from the rotated prior's own quantiles, so its acceptance is bounded below
        # whatever GMM the (unseeded) prior fit produced: SBIPriorWrapper draws 10000 rows through the
        # rejection sampler before train_nn is ever reached.
        with torch.no_grad():
            rot = _rp.RotatedLatentPrior(orchestrator._build_latent_prior_for_validation(cfg, inferred_prior), Q)
            w0 = rot.sample((4000,))[:, 0].double()
        region = _tr.TruncationRegion([0], [w0.quantile(0.2)], [w0.quantile(0.8)], n_latent=P, V=Q,
                                      probe=probe, x_obs_digest="deadbeefdeadbeef")

        def _round(reg, observation=None, checkpoint_every=None):
            """The TransformedPosterior (not the LoadedPosterior wrapper): every assertion below reads
            .truncation / .x_obs_digest / .T, which live on it. ``checkpoint_every`` is None (off, the
            session default) except for the (iii) checkpoint leg, which passes 1 explicitly."""
            return orchestrator.build_posterior(cfg, lp, None, True,
                                                fig_sink=sink, num_runs=2, run_size_cap=8,
                                                truncation=reg, observation=observation,
                                                checkpoint_every=checkpoint_every).posterior

        # (i) + (ii): the parent's basis is reused, the Fisher stub never fires, the plan's prior is
        # THIS region over a latent rotated by exactly Q, and the posterior carries the region
        caplog.clear()
        post = _round(region)
        said = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "core.orchestrator"]
        assert any(lv == "INFO" and "at the rejection sampler (P(A), PRE-override)" in m for lv, m in said), said
        assert any(lv == "INFO" and "post-override containment of the recorded training targets: not measured" in m
                   for lv, m in said), \
            "with train_nn stubbed nothing is recorded, and the line must say so rather than print a number"
        assert any(lv == "WARNING" and m.startswith("[tsnpe] prior: NOT verifiable") for lv, m in said), \
            "a region carrying no prior fingerprint must say the loaded prior went unverified"
        assert isinstance(seen["prior"], _tr.TruncatedLatentPrior), type(seen["prior"])
        assert seen["prior"].region is region
        assert isinstance(seen["prior"].base, _rp.RotatedLatentPrior)
        assert torch.allclose(seen["prior"].base.V.cpu(), Q), "the round did not train under the region's V"
        assert bool(region.contains(seen["prior"].sample((256,)).cpu().double()).all())
        # NOT `is region`: the returned posterior is read back through the store, so its region is
        # reconstructed from the manifest, not the same in-memory object -- compare by value instead.
        assert post.truncation.dims == region.dims and post.x_obs_digest == "deadbeefdeadbeef"
        assert torch.allclose(post.truncation.lo.double(), region.lo.double())
        assert torch.allclose(post.truncation.hi.double(), region.hi.double())
        assert torch.allclose(_rp.rotation_of(post.T).cpu(), Q)
        # a SUPPLIED digest that agrees passes through (the "fills in a missing one" half is the leg
        # below, which passes observation=None), and a wrong one is contradicted
        post2 = _round(region, observation=_lo(torch.zeros(1, 4), digest=region.x_obs_digest))
        assert post2.x_obs_digest == "deadbeefdeadbeef"
        try:
            _round(region, observation=_lo(torch.zeros(1, 4), digest="0" * 16))
            raise AssertionError("an artifact was allowed to name an observation its region did not come from")
        except ValueError as e:
            assert "x_obs_digest" in str(e)

        # (vi) the base prior: the region restricts the PARENT's training prior, so a region carrying
        # another prior's fingerprint is refused naming both, and one carrying THIS prior's passes and
        # says so; the hand-built regions above carry none, which is silence -- a legacy region's policy
        from core.SBI.run_guards import _gmm_fingerprint as _fp
        from core.SBI.Priors.sbi_prior_wrapper import SBIPriorWrapper as _SPW
        assert _fp(inferred_prior) is not None
        # The RECORDING side walks the parent's pickled training prior -- the real chain
        # SBIPriorWrapper -> RotatedLatentPrior -> ProductPrior -> GMM -- and must reach the same GMM
        # the COMPARING side reaches from the supplied physical prior. That equality is what keeps a
        # real round from being refused, and a region built by hand cannot pin it.

        class _Parent:
            prior = _SPW(rot)

            @staticmethod
            def sample(shape, x=None):
                return rot.sample(shape)

        x_obs = torch.zeros(1, 4)
        own_prior = orchestrator.build_truncation_region(
            _lp(_rp.TransformedPosterior(_Parent(), T_train)),
            _lo(x_obs, keys=list(cfg.params_dict) + list(cfg.rescale_params)),
            n_directions=1, t_scale_idx=len(cfg.params_dict) + cfg.rescale_idx["t_scale"])
        assert own_prior.prior_fingerprint == _fp(inferred_prior), \
            "the parent's pickled training prior and the supplied prior digest differently"
        caplog.clear()
        _round(own_prior, observation=None)                # the region's own observation digest fills in
        said = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "core.orchestrator"]
        assert any(lv == "INFO" and m.endswith("verified against the loaded one.") for lv, m in said), said
        # x_obs_digest, like `region` above (and `far`/`near` below): a non-amortized round's region
        # must name the observation it was drawn around, checked before the prior-fingerprint refusal
        # this leg means to exercise.
        foreign = _tr.TruncationRegion([0], [w0.quantile(0.2)], [w0.quantile(0.8)], n_latent=P, V=Q,
                                       probe=probe, prior_fingerprint="0" * 16,
                                       x_obs_digest="deadbeefdeadbeef")
        try:
            _round(foreign)
            raise AssertionError("a round on a prior other than the region's parent's was accepted")
        except ValueError as e:
            assert "0" * 16 in str(e) and _fp(inferred_prior) in str(e), e

        # (ii) a region whose recorded probe does not describe the bijection its own V builds
        flip = torch.ones(P)
        flip[0] = -1.0
        # x_obs_digest, like `region`/`foreign` above: the refusal of a region that names no
        # observation sits before check_basis, so this leg needs a digest too to reach the probe
        # mismatch it means to test.
        inconsistent = _tr.TruncationRegion([0], [-1.0], [1.0], n_latent=P, V=Q @ torch.diag(flip),
                                            probe=probe, x_obs_digest="deadbeefdeadbeef")
        try:
            _round(inconsistent)
            raise AssertionError("a region whose probe disagrees with its own V was accepted")
        except ValueError as e:
            assert "recorded probe does not describe" in str(e), e

        # (iii) checkpoints. The amortized parent's checkpoint at this very budget (same V, no region
        # in its identity -- once a silent no-op for the round) is simply NOT this round's directory
        # any more: the region is part of the identity, so the round routes elsewhere and simulates.
        # A checkpoint that IS under this round's identity but stores another rotation is refused,
        # and one that records this region under the region's own V resumes.
        import shutil
        amortized = orchestrator.training_identity(cfg, inferred_prior, 8, 2)
        own = orchestrator.training_identity(cfg, inferred_prior, 8, 2, truncation=region)
        d_am, d_own = _tc.resolve_dir(amortized), _tc.resolve_dir(own)
        assert d_am != d_own, "a truncated round resolved to the amortized run's checkpoint directory"
        Q2, _ = torch.linalg.qr(torch.randn(P, P))

        def _write(d, ident, V_stored):
            if d.exists():
                shutil.rmtree(d)
            _tc.create(d, ident, schedule_t_scales=torch.zeros(2), schedule_Ts=torch.zeros(2),
                       inits=torch.zeros(8, 3), V=V_stored, probe=torch.zeros(0), run_size=8, n_runs=2)
            _tc.save(d, from_batch=0, batch_k=1,
                     rng={"cpu": torch.get_rng_state(), "cuda": None, "chi_gen": None},
                     x_buf=torch.zeros(16, 5), th_buf=torch.zeros(16, P), run_size=8)

        _write(d_am, amortized, Q)                        # the parent's complete-looking checkpoint
        seen.clear()
        _round(region, checkpoint_every=1)                # ...is not resumed: the round routes to its own slot
        assert seen["prior"].region is region
        assert seen["checkpoint"]["dir"] == d_own and seen["checkpoint"]["dir"] != d_am
        assert seen["checkpoint"]["identity"]["truncation"] == region.identity_fields()
        _write(d_own, own, Q2)                            # this round's slot, another rotation
        try:
            _round(region, checkpoint_every=1)
            raise AssertionError("a checkpoint stored under another rotation was resumed")
        except ValueError as e:
            assert "rotation" in str(e) and "checkpoint" in str(e).lower(), e
        _write(d_own, own, Q)                             # this round's slot, this region's V: ACCEPTED
        seen.clear()                                      # (train_nn is stubbed, so no rows are adopted here;
        _round(region, checkpoint_every=1)                #  this leg pins the absence of both refusals)
        assert seen["checkpoint"]["dir"] == d_own and _tc.peek(d_own)["batches_done"] == 1
        # and a header under this round's slot that records ANOTHER region is refused on identity
        other = _tr.TruncationRegion([0], [-2.0], [2.0], n_latent=P, V=Q, probe=probe)
        _write(d_own, dict(own, truncation=other.identity_fields()), Q)
        try:
            _round(region, checkpoint_every=1)
            raise AssertionError("a checkpoint recording another region was resumed")
        except ValueError as e:
            assert "a different region" in str(e), e

        # (iv) the config's rotation flag must agree with the region, in both directions
        cfg.reparam_rotate = False
        try:
            _round(region)
            raise AssertionError("a rotated region was accepted by an unrotated config")
        except ValueError as e:
            assert "reparam_rotate" in str(e), e
        cfg.reparam_rotate = True
        plain = _tr.TruncationRegion([0], [-1.0], [1.0], n_latent=P, V=None,
                                     probe=_tc.bijection_probe(T, P, device=cfg.hw.device))
        try:
            _round(plain)
            raise AssertionError("an unrotated region was accepted by a rotated config")
        except ValueError as e:
            assert "reparam_rotate" in str(e), e

        # (v) the loaded cell's truth outside the box: a loud warning, and the round continues;
        # inside the box: silence
        cli.load_and_validate_gt(cfg, str(config.cells_folder("nadrowski") / "master_weak.txt"))
        with torch.no_grad():
            z0 = float(T_train.inv(cfg.ground_truth_tensor.reshape(1, -1))[0, 0])
        lo, hi = ((w0.quantile(0.6), w0.quantile(0.9)) if z0 <= float(w0.median())
                  else (w0.quantile(0.1), w0.quantile(0.4)))      # the side of the median the truth is NOT on
        # x_obs_digest, like `region` above: a NON-AMORTIZED artifact whose region does not name the
        # observation it was drawn around is refused on load, and the round reads its own artifact
        # back through the loader before returning. (A region built by
        # build_truncation_region always carries the digest; only a hand-made one can lack it.)
        far = _tr.TruncationRegion([0], [lo], [hi], n_latent=P, V=Q, probe=probe,
                                   x_obs_digest="deadbeefdeadbeef")
        caplog.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _round(far)
        truth = [c for c in caught if "GROUND TRUTH" in str(c.message)]
        assert len(truth) == 1 and "direction 0" in str(truth[0].message), [str(c.message) for c in caught]
        assert issubclass(truth[0].category, orchestrator.PreflightWarning), truth[0].category
        assert not any("GROUND TRUTH" in r.getMessage() for r in caplog.records), \
            ("the judgement is said ONCE, as the warning; a record repeating it is a duplicate the "
             "move to logging removed")
        near = _tr.TruncationRegion([0], [min(z0, float(w0.quantile(0.02))) - 0.5],
                                    [max(z0, float(w0.quantile(0.98))) + 0.5], n_latent=P, V=Q, probe=probe,
                                    x_obs_digest="deadbeefdeadbeef")
        caplog.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _round(near)
        assert not any("GROUND TRUTH" in str(c.message) for c in caught)
        assert not any("GROUND TRUTH" in r.getMessage() for r in caplog.records)
    finally:
        orchestrator.pipeline.gen_prior = saved_gen_prior
        orchestrator.decorrelate.build_latent_fisher_rotation = saved_fisher
        pipeline_mod.train_nn = saved_train_nn


def test_calibration_theta_star_lies_inside_the_region_when_one_is_given(tmp_path, caplog):
    """⚠ THE CALIBRATE-ON-THE-REGION RULE, end to end through validate_calibration with the real
    gen_cal_data (10 rows).

    For a TSNPE posterior the calibration prior must be the prior RESTRICTED to its region -- drawn
    from the full prior, theta* lands mostly where the flow saw no training row, and check_sbc's
    data-averaged-posterior test reports a miscalibration that is not one. So with a region: the
    prior handed to gen_cal_data is the TruncatedLatentPrior, every theta* it simulates lies inside
    the region in the training latent (for directions free of t_scale loading -- the per-batch
    t_scale override moves every other coordinate), and so does every reference draw check_sbc
    receives. Without a region nothing changes. The rotated leg puts t_scale itself on a truncated
    direction: there the override carries theta* off the box along it, and what must hold is that
    the reference sample mirrors the override (its t_scale column is a permutation of theta*'s) while
    the t_scale-free direction stays restricted for both. The sbi diagnostics and the plots are
    stubbed; the simulation is real.

    The same guarantee is then re-checked through core.diagnostics.sbc_repeats, which draws through
    these very helpers: a diagnostic that reported extrapolation as miscalibration would be worse
    than no diagnostic, because its numbers look exactly like a real result.
    """
    import matplotlib.pyplot as plt
    from types import SimpleNamespace
    from core.SBI import reparam as _rp, truncate as _tr, training_checkpoint as _tc

    labels = VALID_LABELS[VALID_MODELS.index("NADROWSKI")]
    sink = lambda title, fig: plt.close(fig)                      # noqa: E731 -- closing: no leaked figures
    saved_gen_prior = orchestrator.pipeline.gen_prior
    real_gen_cal = orchestrator.analysis.gen_cal_data
    saved_info = orchestrator.analysis.informativeness
    saved_guard = orchestrator.assert_prior_used_matches_posterior
    names = ("run_sbc", "check_sbc", "sbc_rank_plot", "run_tarp", "check_tarp", "plot_tarp")
    saved = {n: getattr(orchestrator, n) for n in names}
    cap = {}

    def _gen_cal(**kw):
        cap["prior"] = kw["prior"]
        return real_gen_cal(**kw)

    def _run_sbc(thetas, xs, posterior, **k):
        cap["thetas"] = thetas
        n, p = thetas.shape
        return torch.zeros(n, p, dtype=torch.long), torch.zeros(n, p)

    def _check_sbc(ranks, prior_samples, dap_samples, num_posterior_samples):
        cap["prior_samples"] = prior_samples
        p = prior_samples.shape[1]
        return {"ks_pvals": [1.0] * p, "c2st_ranks": [0.5] * p, "c2st_dap": [0.5] * p}

    stubs = dict(run_sbc=_run_sbc, check_sbc=_check_sbc,
                 sbc_rank_plot=lambda **k: (plt.figure(), None),
                 run_tarp=lambda thetas, xs, posterior, **k: (torch.linspace(0, 1, 5), torch.linspace(0, 1, 5)),
                 check_tarp=lambda ecp, alpha: (0.0, 1.0),
                 plot_tarp=lambda *a, **k: None)
    try:
        cfg = cli.make_sim_config("NADROWSKI", labels, True,
                                  str(config.bounds_folder("nadrowski") / "master.txt"),
                                  reparam_rotate=False)
        cfg.hw = config.cpu_device()
        cfg.hw.batch_size = 8
        torch.manual_seed(0)                      # the prior fit, the box and the rejection draws all read it
        orchestrator.pipeline.gen_prior = _tiny_nadrowski_gen_prior
        lp = orchestrator.build_prior(cfg, None, True, fig_sink=sink)
        inferred_prior, force_prior = lp.prior, lp.force_prior
        P = len(cfg.params_dict) + len(cfg.rescale_params)
        i_t = len(cfg.params_dict) + cfg.rescale_idx["t_scale"]
        T = orchestrator.build_inferred_bijection(cfg, log_params=orchestrator._log_params_for(cfg))
        with torch.no_grad():
            z = orchestrator._build_latent_prior_for_validation(cfg, inferred_prior).sample((4000,)).double()
        # ND dims 0 and 1 (never t_scale, which the per-batch override rewrites), at the prior's
        # 25-75% quantiles so the region is neither vacuous nor starved
        region = _tr.TruncationRegion([0, 1], [float(z[:, 0].quantile(0.25)), float(z[:, 1].quantile(0.25))],
                                      [float(z[:, 0].quantile(0.75)), float(z[:, 1].quantile(0.75))],
                                      n_latent=P, V=None, probe=_tc.bijection_probe(T, P))

        class _Lat:
            prior = None

            def sample(self, shape, x=None, **k):
                return torch.randn(int(torch.Size(shape).numel()), P)

            sample_batched = sample

        post = _rp.TransformedPosterior(_Lat(), T)
        orchestrator.analysis.gen_cal_data = _gen_cal
        orchestrator.analysis.informativeness = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stub"))
        orchestrator.assert_prior_used_matches_posterior = lambda *a, **k: None
        for n, fn in stubs.items():
            setattr(orchestrator, n, fn)

        lp_post = SimpleNamespace(posterior=_rp.TransformedPosterior(_Lat(), T, truncation=region), id="stub_post")
        caplog.clear()
        cal = orchestrator.validate_calibration(cfg, lp_post, lp, fig_sink=sink, n_cal=10, cal_n_scales=1)
        assert isinstance(cap["prior"], _tr.TruncatedLatentPrior) and cap["prior"].region is region
        z_star = T.inv(cap["thetas"].cpu()).double()
        assert z_star.shape[0] > 0 and bool(region.contains(z_star).all()), \
            "a calibration theta* lies outside the region the posterior was trained on"
        assert bool(region.contains(T.inv(cap["prior_samples"].cpu()).double()).all()), \
            "check_sbc's reference sample was drawn from the FULL prior"
        assert cap["prior_samples"].shape[0] == cap["thetas"].shape[0]
        # the reference mirrors the per-batch t_scale override: its t_scale column is theta*'s own
        assert torch.equal(cap["prior_samples"][:, i_t].sort().values, cap["thetas"].cpu()[:, i_t].sort().values)
        said = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "core.orchestrator"]
        assert any(lv == "INFO" and "PRIOR RESTRICTED" in m for lv, m in said), said
        kept = [m for lv, m in said if lv == "INFO" and m.startswith("[tsnpe] kept fraction")]
        assert len(kept) == 1 and "-log P(A) = " in kept[0], said
        assert math.isfinite(float(kept[0].split("-log P(A) = ")[1].split(" nats")[0]))
        assert "of the recorded calibration targets lie inside it after the override" in kept[0], kept[0]
        assert cap["prior"].recorded_containment == 1.0, "a t_scale-free region must contain every recorded target"
        kf = cal.results["kept_fraction"]
        assert kf is not None and 0.0 < kf["acceptance"] <= 1.0, kf
        assert kf["containment"] is None or 0.0 <= kf["containment"] <= 1.0, kf
        assert cal.manifest.body["results"]["kept_fraction"] == kf

        # the ROTATED leg: t_scale IS truncated direction 0, an ND parameter is direction 1
        V = torch.zeros(P, P)
        order = [i_t, 0] + [i for i in range(P) if i not in (i_t, 0)]
        for j, i in enumerate(order):
            V[i, j] = 1.0
        T_rot = _rp.build_rotated_bijection(T, V)
        w = (z.float() @ V).double()
        region_rot = _tr.TruncationRegion([0, 1], [float(w[:, 0].quantile(0.25)), float(w[:, 1].quantile(0.25))],
                                          [float(w[:, 0].quantile(0.75)), float(w[:, 1].quantile(0.75))],
                                          n_latent=P, V=V, probe=_tc.bijection_probe(T_rot, P))
        cap.clear()
        lp_post_rot = SimpleNamespace(posterior=_rp.TransformedPosterior(_Lat(), T_rot, truncation=region_rot),
                                      id="stub_post_rot")
        orchestrator.validate_calibration(cfg, lp_post_rot, lp, fig_sink=sink, n_cal=10, cal_n_scales=1)
        w_star = T_rot.inv(cap["thetas"].cpu()).double()
        w_ref = T_rot.inv(cap["prior_samples"].cpu()).double()
        lo1, hi1 = float(region_rot.lo[1]), float(region_rot.hi[1])
        assert bool(((w_star[:, 1] >= lo1) & (w_star[:, 1] <= hi1)).all()), "the t_scale-free direction leaked"
        assert bool(((w_ref[:, 1] >= lo1) & (w_ref[:, 1] <= hi1)).all())
        assert torch.equal(cap["prior_samples"][:, i_t].sort().values, cap["thetas"].cpu()[:, i_t].sort().values), \
            "the reference sample did not mirror the t_scale override"

        # ── the SAME guarantee through sbc_repeats ───────────────────────────────────────────────
        from core.artifacts import ArtifactStore, use_store
        from core.diagnostics import sbc_repeats
        cap.clear()
        caplog.clear()
        with use_store(ArtifactStore(tmp_path / "sbc_diag")):
            diag = sbc_repeats(cfg, lp_post, lp, repeats=1, n_cal=10, num_posterior_samples=40,
                               cal_n_scales=1, seed=0, fig_sink=sink)
        assert isinstance(cap["prior"], _tr.TruncatedLatentPrior) and cap["prior"].region is region
        assert bool(region.contains(T.inv(cap["thetas"].cpu()).double()).all()), \
            "an sbc_repeats theta* lies outside the region the posterior was trained on"
        assert bool(region.contains(T.inv(cap["prior_samples"].cpu()).double()).all()), \
            "sbc_repeats' reference sample was drawn from the FULL prior"
        assert torch.equal(cap["prior_samples"][:, i_t].sort().values,
                           cap["thetas"].cpu()[:, i_t].sort().values), \
            "sbc_repeats' reference sample did not mirror the t_scale override"
        assert any(r.name == "core.orchestrator" and r.levelname == "INFO" and "PRIOR RESTRICTED" in r.getMessage()
                   for r in caplog.records), [r.getMessage() for r in caplog.records][-10:]
        assert diag.results["stratum"] == "pooled"
        assert diag.results["kept_fraction"]["acceptance"] > 0.0
        assert diag.manifest.parents["posterior"] == "stub_post"

        cap.clear()
        lp_post_plain = SimpleNamespace(posterior=post, id="stub_post_plain")
        caplog.clear()
        orchestrator.validate_calibration(cfg, lp_post_plain, lp, fig_sink=sink, n_cal=10, cal_n_scales=1)
        assert type(cap["prior"]).__name__ == "ProductPrior", type(cap["prior"])
        assert cap["prior_samples"].shape[0] == cap["thetas"].shape[0]
        said = [r.getMessage() for r in caplog.records if r.name == "core.orchestrator"]
        assert "SBC uniformity checks:" in said, \
            "the negative below is vacuous unless this call's records were captured at all"
        assert not any("kept fraction" in m or "PRIOR RESTRICTED" in m for m in said), said
    finally:
        orchestrator.pipeline.gen_prior = saved_gen_prior
        orchestrator.analysis.gen_cal_data = real_gen_cal
        orchestrator.analysis.informativeness = saved_info
        orchestrator.assert_prior_used_matches_posterior = saved_guard
        for n, fn in saved.items():
            setattr(orchestrator, n, fn)
        plt.close("all")


def test_build_posterior_takes_the_budget_as_arguments_because_the_constants_are_snapshotted():
    """orchestrator does `from .config import TRAINING_NUM_RUNS, TRAINING_RUN_SIZE`, so both are bound
    at IMPORT. A caller that "configures" a run by writing config.TRAINING_NUM_RUNS = 200 changes
    nothing and gets 5000 batches with no warning -- days of simulation, silently.

    This is why the budget is a pair of parameters. The signature check is the cheap half; the second
    assertion is the one that would catch someone "simplifying" it back to reading the module.
    """
    import inspect
    sig = inspect.signature(orchestrator.build_posterior).parameters
    for name in ("num_runs", "run_size_cap"):
        assert name in sig, f"build_posterior lost its {name} parameter"
        assert sig[name].default is None, f"{name} must default to None (= follow the config constant)"
        assert sig[name].kind is inspect.Parameter.KEYWORD_ONLY, f"{name} must be keyword-only"

    src = inspect.getsource(orchestrator.build_posterior)
    body = src[src.index('"""', src.index('"""') + 3):]      # past the docstring
    for frozen in ("TRAINING_NUM_RUNS if num_runs is None", "TRAINING_RUN_SIZE if run_size_cap is None"):
        assert frozen in body, \
            f"build_posterior no longer resolves the budget from its arguments ({frozen!r} missing)"


def test_peak_sim_elements_is_the_formula_the_memory_planner_actually_uses():
    """The GUI shows a peak-memory estimate, and it must not carry its own copy of the cost model --
    a second copy drifts the first time either is tuned, and a display that reassures you about a
    number the planner does not use is worse than no display. So `_max_sim_batch` was refactored onto
    the public `peak_sim_elements`; this pins that they are still one formula."""
    from core.SBI import pipeline as pl

    n_fine, steady, n_vars, n_ch, n_out = 283_000, 500, 3, 1, 1
    seg = min(n_fine, config.CHUNK_LEN)
    n_keep = n_out * max(0, n_fine - steady)
    by_hand = n_vars * n_fine + n_ch * n_fine + max(n_vars * seg, n_keep)

    assert pl.peak_sim_elements(1, n_fine, steady, n_vars, n_ch, n_out) == by_hand
    assert pl.sim_keep_elements(n_fine, steady, n_out) == n_keep
    # Linear in the batch, which is the whole reason splitting the batch is the lever.
    assert pl.peak_sim_elements(2048, n_fine, steady, n_vars, n_ch, n_out) == by_hand * 2048
    # The post-transient copy is what `steady_idx` removes; a config with no transient keeps more.
    assert pl.sim_keep_elements(n_fine, 0, n_out) > pl.sim_keep_elements(n_fine, steady, n_out)

def test_a_mismatched_sibling_checkpoint_is_reported_by_name():
    """The message that stands between the user and a silent restart from zero.

    The digest routes a changed config to a NEW directory, so a rebuilt prior does not corrupt
    anything -- it just quietly starts over, days of simulation sitting unused one directory away
    with nothing on screen saying so. This is the line that names the reason, and `prior_fingerprint`
    is the field it will almost always be. It runs on the fresh-start path of every checkpointed run,
    so it must also degrade to silence rather than raise when there is nothing to report.
    """
    import tempfile
    from core.SBI import training_checkpoint as tc
    root = Path(tempfile.mkdtemp())
    base = {"model": "NADROWSKI", "run_size": 2048, "prior_fingerprint": "aaaa", "chi_k_pad": 12}
    sib = {**base, "prior_fingerprint": "bbbb"}          # same everything, prior rebuilt
    d = tc.resolve_dir(sib, root)
    tc.create(d, sib, schedule_t_scales=torch.zeros(2), schedule_Ts=torch.zeros(2),
              inits=torch.zeros(2, 3), V=None, probe=torch.zeros(0, dtype=torch.float64),
              run_size=2, n_runs=2)
    tc.save(d, from_batch=0, batch_k=2, rng={"cpu": torch.get_rng_state(), "cuda": None,
                                             "chi_gen": None},
            x_buf=torch.zeros(4, 5), th_buf=torch.zeros(4, 2), run_size=2)

    msg = tc.describe_siblings(base, root)
    assert "prior_fingerprint" in msg, msg          # names the FIELD, not just "a mismatch"
    assert d.name in msg and "2 batches" in msg, msg
    # silence when there is nothing to say -- this runs on every fresh checkpointed start
    assert tc.describe_siblings(base, Path(tempfile.mkdtemp())) == ""
    assert tc.describe_siblings(base, root / "does-not-exist") == ""
    assert tc.describe_siblings(sib, root) == "", "a run must not report ITSELF as a mismatch"


def test_a_truncated_rounds_checkpoint_is_never_a_near_miss_of_an_amortized_run():
    """A TSNPE round's identity is the amortized run's plus one key, so every truncated checkpoint
    would be "one setting away" from every amortized run at its budget -- and the Training step's
    fresh-run question would tell the user to change a setting that step does not have, to continue rows
    an amortized run must never adopt. near_miss_siblings ignores that key; describe_siblings
    still names the directory, saying why it is not resumable."""
    import tempfile
    from core.SBI import training_checkpoint as tc
    root = Path(tempfile.mkdtemp())
    base = {"model": "NADROWSKI", "run_size": 2048, "prior_fingerprint": "aaaa", "chi_k_pad": 12}
    region = {"dims": [0], "level": 0.999, "lo": [-1.0], "hi": [1.0], "V_digest": "0" * 16}
    truncated = {**base, "truncation": region}
    d = tc.resolve_dir(truncated, root)
    tc.create(d, truncated, schedule_t_scales=torch.zeros(2), schedule_Ts=torch.zeros(2),
              inits=torch.zeros(2, 3), V=None, probe=torch.zeros(0, dtype=torch.float64),
              run_size=2, n_runs=2)
    tc.save(d, from_batch=0, batch_k=2, rng={"cpu": torch.get_rng_state(), "cuda": None,
                                             "chi_gen": None},
            x_buf=torch.zeros(4, 5), th_buf=torch.zeros(4, 2), run_size=2)
    assert tc.near_miss_siblings(base, root) == [], "a truncated checkpoint was offered as a near miss"
    msg = tc.describe_siblings(base, root)
    assert d.name in msg and "truncation" in msg and "never share rows" in msg, msg
    # the other direction too: an amortized checkpoint is not a near miss of a truncated round
    other = {**base, "truncation": {**region, "hi": [2.0]}}
    assert tc.near_miss_siblings(other, root) == []
    # while a genuine one-field accident still is
    assert [r["field"] for r in tc.near_miss_siblings({**truncated, "prior_fingerprint": "bbbb"}, root)] == ["prior_fingerprint"]


def test_verify_refuses_a_truncation_record_present_on_one_side_only():
    """verify() iterates the UNION of stored and wanted keys, which is the whole reason the region
    could be added to the identity without touching the checkpoint store: an amortized run must not
    resume a header that records a region, and a truncated round must not resume one that does not.
    Both asymmetric cases, so a 'simplification' to `for key in identity` cannot pass silently."""
    import tempfile
    from core.SBI import training_checkpoint as tc
    run_size, n_runs = 4, 6
    probe = torch.linspace(0, 1, 21, dtype=torch.float64).reshape(7, 3)
    ident = _ckpt_ident(run_size=run_size, n_runs=n_runs)
    region = {"dims": [0], "level": 0.999, "lo": [-1.0], "hi": [1.0], "V_digest": None}
    for stored, wanted, tag in ((ident, {**ident, "truncation": region}, "a truncated round onto amortized rows"),
                                ({**ident, "truncation": region}, ident, "an amortized run onto truncated rows")):
        d = Path(tempfile.mkdtemp()) / "ck"
        tc.create(d, stored, schedule_t_scales=torch.zeros(n_runs), schedule_Ts=torch.zeros(n_runs),
                  inits=torch.zeros(run_size, 3), V=None, probe=probe, run_size=run_size, n_runs=n_runs)
        tc.verify(d, stored, probe)                              # its own identity passes
        try:
            tc.verify(d, wanted, probe)
        except ValueError as e:
            assert "truncation" in str(e), f"{tag}: the message must name the field: {e}"
        else:
            raise AssertionError(f"{tag} was accepted by verify()")


def test_checkpoint_shards_do_not_serialize_the_whole_accumulator():
    """A shard must cost its own rows, not the whole preallocated buffer.

    torch.save of a slice VIEW serialises the entire underlying storage -- measured 8,001,492 bytes
    for a 100-row view of a 200k-row buffer against 5,566 for the same rows cloned, and
    .contiguous() does NOT help because a row-slice of a contiguous 2-D tensor is already contiguous
    and stays a view. At the production shape that is the difference between ~50 MB and ~4.65 GiB per
    checkpoint, i.e. hundreds of GiB over a run, and it presents as "checkpointing is slow" rather
    than as a correctness failure, so nothing else would catch it.
    """
    import tempfile
    from core.SBI import training_checkpoint as tc
    # A buffer big enough that "rows" and "whole buffer" cannot be confused by torch.save's ~1.5 KB
    # of fixed zip/pickle overhead: 8.2 MB of buffer against 8 KB of rows.
    run_size, n_runs, width = 4, 2000, 256
    d = Path(tempfile.mkdtemp()) / "ck"
    ident = _ckpt_ident(run_size=run_size, n_runs=n_runs)
    tc.create(d, ident, schedule_t_scales=torch.zeros(n_runs), schedule_Ts=torch.zeros(n_runs),
              inits=torch.zeros(run_size, 3), V=None, probe=torch.zeros(0, dtype=torch.float64),
              run_size=run_size, n_runs=n_runs)
    x = torch.zeros(n_runs * run_size, width)
    th = torch.zeros(n_runs * run_size, 3)
    tc.save(d, from_batch=0, batch_k=2, rng={"cpu": torch.get_rng_state(), "cuda": None,
                                             "chi_gen": None}, x_buf=x, th_buf=th, run_size=run_size)
    shard = next((d / "shards").glob("x_000000_000002.pt"))
    size = shard.stat().st_size
    rows_bytes = 2 * run_size * width * 4                        # 8,192
    whole_bytes = x.numel() * 4                                  # 8,192,000
    assert size < rows_bytes + 16_384, (
        f"shard is {size} bytes for {rows_bytes} bytes of rows -- it serialised the whole "
        f"{whole_bytes}-byte buffer (missing .clone() in training_checkpoint.save)")
    assert size < whole_bytes // 100, (size, whole_bytes)        # the failure mode, stated directly


def test_a_checkpoint_round_trips_its_rows_and_ignores_orphan_shards():
    """load_rows skips every shard that ends past batches_done, so shards written just before a crash
    (step 1 of the commit order, with the state commit in step 3 never reached) are ignored rather
    than silently appended as extra training rows."""
    import tempfile
    from core.SBI import training_checkpoint as tc
    run_size, n_runs, width = 4, 6, 5
    d = Path(tempfile.mkdtemp()) / "ck"
    ident = _ckpt_ident(run_size=run_size, n_runs=n_runs)
    tc.create(d, ident, schedule_t_scales=torch.arange(float(n_runs)),
              schedule_Ts=torch.arange(float(n_runs)) * 2, inits=torch.zeros(run_size, 3), V=None,
              probe=torch.zeros(0, dtype=torch.float64), run_size=run_size, n_runs=n_runs)
    x = torch.arange(n_runs * run_size * width, dtype=torch.float32).reshape(n_runs * run_size, width)
    th = torch.arange(n_runs * run_size * 2, dtype=torch.float32).reshape(n_runs * run_size, 2)
    rng = {"cpu": torch.get_rng_state(), "cuda": None, "chi_gen": None}
    tc.save(d, from_batch=0, batch_k=2, rng=rng, x_buf=x, th_buf=th, run_size=run_size)
    tc.save(d, from_batch=2, batch_k=4, rng=rng, x_buf=x, th_buf=th, run_size=run_size)
    assert tc.peek(d)["batches_done"] == 4

    # An ORPHAN: rows on disk for batches [4,6) whose state commit never landed.
    from core.Helpers.file_manager import atomic_torch_save
    atomic_torch_save(x[16:24].clone(), d / "shards" / "x_000004_000006.pt")
    atomic_torch_save(th[16:24].clone(), d / "shards" / "th_000004_000006.pt")

    xr, thr = tc.load_rows(d, tc.peek(d)["batches_done"], run_size)
    assert xr.shape[0] == 16, f"orphan shard was picked up: {xr.shape}"
    assert torch.equal(xr, x[:16]) and torch.equal(thr, th[:16])

    tc.mark_complete(d, n_runs)
    assert tc.peek(d)["complete"] is True and tc.peek(d)["batches_done"] == n_runs


def test_overlapping_shards_are_refused_by_name_and_never_read_twice(tmp_path):
    """Two shards whose ranges overlap would repeat rows, so the read refuses -- also when a row cap
    would have stopped the walk after the second of them, which is the read the conditioning-channel
    diagnostics make. The refusal names both shards and the committed count; it does not claim that
    batches are missing, and it does not advise deleting the directory, because the committed rows are
    all on disk. A cap that stops before the overlap still reads."""
    from core.SBI import training_checkpoint as tc
    d = tmp_path / "cache"
    (d / "shards").mkdir(parents=True)
    for a, b in ((0, 2), (2, 3), (2, 4), (4, 6)):
        torch.save(torch.full(((b - a) * 5, 3), float(a)), d / "shards" / f"x_{a:06d}_{b:06d}.pt")
        torch.save(torch.full(((b - a) * 5, 2), float(a)), d / "shards" / f"th_{a:06d}_{b:06d}.pt")
    for kw in ({}, {"x_only": True}, {"x_only": True, "max_rows": 20}):
        with pytest.raises(ValueError) as e:
            tc.load_rows(d, 6, 5, **kw)
        msg = str(e.value)
        for part in ("overlap", "x_000002_000003.pt", "x_000002_000004.pt", "batch 0 to 6",
                     "th_000002_000003.pt", "th_000002_000004.pt", str(d / "uncommitted")):
            assert part in msg, (kw, part, msg)
        assert "present on disk" not in msg and "Delete the directory" not in msg, (kw, msg)
    x, _ = tc.load_rows(d, 6, 5, x_only=True, max_rows=10)
    assert tuple(x.shape) == (10, 3) and x.eq(0.0).all()


def test_setting_shards_aside_twice_keeps_both_and_no_load_reads_them(tmp_path):
    """Each set-aside gets a numbered folder of its own under ``uncommitted``, so the same range set
    aside twice -- a second cancel's save killed at the same batch -- keeps both copies under their
    own names instead of overwriting the first, each x_ file beside its th_ twin. The folder is a
    sibling of the shards folder, so a load never reads it: a later commit over the same batches
    loads without an overlap."""
    from core.SBI import training_checkpoint as tc
    d = tmp_path / "cache"
    (d / "shards").mkdir(parents=True)

    def _write(a, b, value):
        for p, w in (("x", 3), ("th", 2)):
            torch.save(torch.full(((b - a) * 5, w), float(value)), d / "shards" / f"{p}_{a:06d}_{b:06d}.pt")

    _write(0, 2, 0)
    _write(2, 3, 7)
    first = [f.read_bytes() for f in sorted((d / "shards").glob("*_000002_000003.pt"))]
    assert tc.set_aside_uncommitted(d, 2) == (d / "uncommitted" / "1",
                                              ["th_000002_000003.pt", "x_000002_000003.pt"])
    _write(2, 3, 8)
    assert tc.set_aside_uncommitted(d, 2) == (d / "uncommitted" / "2",
                                              ["th_000002_000003.pt", "x_000002_000003.pt"])
    assert [(d / "uncommitted" / "1" / n).read_bytes()
            for n in ("th_000002_000003.pt", "x_000002_000003.pt")] == first, "the first copy was overwritten"
    assert torch.load(str(d / "uncommitted" / "2" / "x_000002_000003.pt")).eq(8.0).all()
    assert tc.set_aside_uncommitted(d, 2) == (None, []), "nothing is past the commit now"
    assert sorted(p.name for p in (d / "uncommitted").iterdir()) == ["1", "2"]

    _write(2, 4, 2)
    x, th = tc.load_rows(d, 4, 5)
    assert tuple(x.shape) == (20, 3) and tuple(th.shape) == (20, 2)
    assert not (x.eq(7.0).any() or x.eq(8.0).any()), "a load read a set-aside shard"


def test_a_checkpoint_refuses_a_config_it_was_not_written_for():
    """Every identity field, named individually, plus the parameter-transform probe. The digest
    already routes a changed config elsewhere; this is what catches a hand-moved directory, and its
    message has to say WHICH field so the fix is obvious."""
    import tempfile
    from core.SBI import training_checkpoint as tc
    run_size, n_runs = 4, 6
    d = Path(tempfile.mkdtemp()) / "ck"
    ident = _ckpt_ident(run_size=run_size, n_runs=n_runs)
    probe = torch.linspace(0, 1, 21, dtype=torch.float64).reshape(7, 3)
    tc.create(d, ident, schedule_t_scales=torch.zeros(n_runs), schedule_Ts=torch.zeros(n_runs),
              inits=torch.zeros(run_size, 3), V=None, probe=probe,
              run_size=run_size, n_runs=n_runs)
    tc.verify(d, ident, probe)                                   # the matching case must NOT raise

    for key, val in (("run_size", 8), ("chi_k_pad", 6), ("t_scale_bounds", (1.0, 20.0)),
                     ("n_runs", 12), ("nd_dim", 11)):
        try:
            tc.verify(d, {**ident, key: val}, probe)
        except ValueError as e:
            assert key in str(e), f"the message must name the field that differs: {e}"
        else:
            raise AssertionError(f"a changed '{key}' was accepted")

    try:
        tc.verify(d, ident, probe + 1.0)                          # same box? no.
    except ValueError as e:
        assert "transform" in str(e) and "max|diff|" in str(e), e
    else:
        raise AssertionError("a changed parameter transform was accepted")


def test_checkpoint_peek_survives_a_torn_state_file():
    """peek falls back to state.prev.pt rather than raising, so a crash DURING the commit costs one
    interval instead of the run. It must never raise: the caller's next move is 'start fresh', and an
    exception there would turn a recoverable checkpoint into a dead one."""
    import tempfile
    from core.SBI import training_checkpoint as tc
    run_size, n_runs = 4, 6
    d = Path(tempfile.mkdtemp()) / "ck"
    ident = _ckpt_ident(run_size=run_size, n_runs=n_runs)
    tc.create(d, ident, schedule_t_scales=torch.zeros(n_runs), schedule_Ts=torch.zeros(n_runs),
              inits=torch.zeros(run_size, 3), V=None, probe=torch.zeros(0, dtype=torch.float64),
              run_size=run_size, n_runs=n_runs)
    x = torch.zeros(n_runs * run_size, 5)
    rng = {"cpu": torch.get_rng_state(), "cuda": None, "chi_gen": None}
    tc.save(d, from_batch=0, batch_k=2, rng=rng, x_buf=x, th_buf=x, run_size=run_size)
    tc.save(d, from_batch=2, batch_k=4, rng=rng, x_buf=x, th_buf=x, run_size=run_size)

    (d / "state.pt").write_bytes(b"\x00\x01\x02 not a torch file")
    st = tc.peek(d)
    assert st is not None and st["_state_file"] == "state.prev.pt", st
    assert st["batches_done"] == 2, "fell back to the wrong generation"

    (d / "state.pt").unlink()
    (d / "state.prev.pt").unlink()
    assert tc.peek(d) is None, "no usable state must read as None, not raise"


def test_the_bijection_probe_detects_a_changed_rotation():
    """The probe is what stops a resume under a different coordinate, so it must actually SEE the
    rotation. If it were insensitive to V the guard would pass vacuously -- and V is precisely the
    thing that is not reproducible across processes, so that is the case it exists for.

    This is also why build_posterior reuses a COMPLETE checkpoint's V rather than recomputing it: a
    fresh V would fail this very check against the rows it is about to reuse.
    """
    from core.SBI import training_checkpoint as tc
    from core.SBI.reparam import build_rotated_bijection
    from torch.distributions.transforms import AffineTransform, ComposeTransform
    dim = 4
    base = ComposeTransform([AffineTransform(loc=torch.zeros(dim), scale=torch.ones(dim) * 2.0)])
    p0 = tc.bijection_probe(base, dim)
    assert p0.shape == (7, dim) and torch.isfinite(p0).all()
    assert torch.allclose(tc.bijection_probe(base, dim), p0), "the probe must be deterministic"

    torch.manual_seed(0)
    q1, _ = torch.linalg.qr(torch.randn(dim, dim))
    torch.manual_seed(1)
    q2, _ = torch.linalg.qr(torch.randn(dim, dim))
    pa = tc.bijection_probe(build_rotated_bijection(base, q1), dim)
    pb = tc.bijection_probe(build_rotated_bijection(base, q2), dim)
    assert not torch.allclose(pa, pb, rtol=1e-6, atol=1e-6), \
        "the probe cannot tell two different rotations apart -- the resume guard would be vacuous"
    assert not torch.allclose(pa, p0, rtol=1e-6, atol=1e-6), \
        "the probe cannot tell a rotated box from an unrotated one"


@pytest.mark.gpu
def test_the_bijection_probe_works_when_the_rotation_lives_on_the_gpu():
    """The probe grid must be built on the TRANSFORM's device.

    A rotated transform holds V in OrthogonalTransform.M. With V on CUDA and the grid on the CPU,
    `x @ M` raises "Expected all tensors to be on the same device" -- a hard error inside
    build_posterior, not a silent promotion. That is the retrain's exact configuration (rotation ON,
    CUDA), it is unreachable from any CPU-only test, and it is what the chi smoke train caught after
    the Fisher rotation had already run for over an hour. Hence a GPU test.

    Skipped with a note off-GPU: the suite's runner has no skip mechanism, and a CPU box still gets
    the device-agnostic coverage from test_the_bijection_probe_detects_a_changed_rotation.
    """
    if not torch.cuda.is_available():
        print("      (no CUDA -- skipping the cross-device probe check)")
        return
    from core.SBI import training_checkpoint as tc
    from core.SBI.reparam import build_rotated_bijection
    from torch.distributions.transforms import AffineTransform, ComposeTransform
    dev, dim = torch.device("cuda"), 4
    base = ComposeTransform([AffineTransform(loc=torch.zeros(dim, device=dev),
                                             scale=torch.ones(dim, device=dev) * 2.0)])
    torch.manual_seed(0)
    V = torch.linalg.qr(torch.randn(dim, dim, device=dev))[0]
    rotated = build_rotated_bijection(base, V)          # V lives on cuda, like build_posterior's

    p = tc.bijection_probe(rotated, dim, device=dev)    # must not raise
    assert p.device.type == "cpu", "the probe must come back on the CPU so it is storable/comparable"
    assert p.shape == (7, dim) and torch.isfinite(p).all()
    # and it must equal the same computation done wholly on the CPU, so a checkpoint written on one
    # machine still verifies on another
    base_cpu = ComposeTransform([AffineTransform(loc=torch.zeros(dim), scale=torch.ones(dim) * 2.0)])
    p_cpu = tc.bijection_probe(build_rotated_bijection(base_cpu, V.cpu()), dim)
    assert torch.allclose(p, p_cpu, rtol=1e-5, atol=1e-5), (p - p_cpu).abs().max()

    # The RESUME half of the same defect. A checkpoint stores V on the CPU (portable, by design), so
    # build_posterior has to rehome it before rebuilding the rotated bijection -- otherwise the first
    # GPU resume with rotation ON crashes in the same matmul, which is the run this feature exists to
    # rescue. This asserts the round trip a resume actually performs.
    import tempfile
    d = Path(tempfile.mkdtemp()) / "ck"
    ident = {"model": "X", "run_size": 4, "n_runs": 2}
    tc.create(d, ident, schedule_t_scales=torch.zeros(2), schedule_Ts=torch.zeros(2),
              inits=torch.zeros(4, 3), V=V, probe=p, run_size=4, n_runs=2)
    V_back = tc.read_header(d)["V"]
    assert V_back.device.type == "cpu", "V must be stored on the CPU so a checkpoint is portable"
    V_home = V_back.to(device=dev, dtype=torch.float32)          # what build_posterior now does
    p_resumed = tc.bijection_probe(build_rotated_bijection(base, V_home), dim, device=dev)
    assert torch.allclose(p_resumed, p, rtol=1e-5, atol=1e-5), \
        "the rehomed rotation does not reproduce the probe it was stored with"


def test_checkpoint_rng_snapshot_round_trips_the_streams_it_owns():
    """The CPU stream and the dedicated chi generator come back bit-identical, and a CUDA state is
    refused rather than half-applied on a CPU run -- silently skipping it would leave the SDE noise
    coming from a different stream for every batch after the resume."""
    from core.SBI import training_checkpoint as tc
    cpu = torch.device("cpu")
    chi_gen = torch.Generator(device="cpu")
    chi_gen.manual_seed(20260805)
    torch.manual_seed(1234)

    snap = tc.rng_snapshot(cpu, chi_gen)
    a_global = torch.rand(5)
    a_chi = torch.rand(5, generator=chi_gen)

    torch.manual_seed(999)                       # move both streams somewhere else
    _ = torch.rand(3)
    chi_gen.manual_seed(7)
    _ = torch.rand(3, generator=chi_gen)

    tc.rng_restore(snap, cpu, chi_gen)
    assert torch.equal(torch.rand(5), a_global), "global CPU stream not restored"
    assert torch.equal(torch.rand(5, generator=chi_gen), a_chi), "chi_gen not restored"

    fake_cuda = {"cpu": torch.get_rng_state(), "cuda": [torch.zeros(16, dtype=torch.uint8)],
                 "chi_gen": None}
    try:
        tc.rng_restore(fake_cuda, cpu, None)
    except ValueError as e:
        assert "same device type" in str(e), e
    else:
        raise AssertionError("a CUDA RNG state was accepted onto a CPU run")


# ── the CUDA-graph solver fast path ───────────────────────────────────────────────────────────────
def _graph_test_model(B, T, dev):
    """A Nadrowski model with EVERY noise channel zeroed, so the dynamics are deterministic.

    That is what makes a bitwise graph-vs-eager comparison possible at all: with noise live the two
    paths draw in a different order and can only be compared statistically, which would not catch an
    off-by-one in the force index or the output slice. The drive is time-VARYING on purpose -- a
    constant force is indistinguishable under an indexing error.
    """
    from core.Models.nadrowski_model import NadrowskiModel
    o = lambda v: torch.full((B,), float(v), device=dev)
    f = torch.zeros((B, 1, T), device=dev)
    f[:, 0, :] = torch.sin(torch.linspace(0, 20, T, device=dev)).unsqueeze(0) * 0.3
    m = NadrowskiModel(o(0.8), o(3.57), o(1.32), o(0.027), o(0.0), o(0.95), o(10.), o(14.1),
                       o(50.), o(0.0), f, batch_size=B, device=dev, dtype=torch.float32)
    m._x_noise_const = torch.zeros_like(m._x_noise_const)
    m._y_noise_const = torch.zeros_like(m._y_noise_const)
    return m


@pytest.mark.gpu
def test_the_cuda_graph_step_matches_the_eager_step_bitwise():
    """The graphed solver must integrate the SAME trajectory as the eager loop.

    ~88% of solver wall-clock was CPU kernel-launch overhead (measured 54.87 -> 6.65 us/step at batch
    2048), so the step loop is now replayed from a captured CUDA graph. The graph bakes in the force
    slice offsets and writes a whole chunk of outputs at once, which is exactly where an off-by-one
    would hide -- and it would present as slightly-wrong physics, never as an error.

    T is chosen so the run is NOT a whole number of chunks: it must exercise the eager tail too.

    ⚠ THE WARM-UP BELOW IS LOAD-BEARING, and finding out why was most of the work. TorchScript's
    PROFILING EXECUTOR runs the first invocations of a scripted function unoptimised, then
    specialises and fuses -- and the fused kernel differs from the unfused one by ~1 ULP (a fused
    multiply-add against separate ops). Measured: three consecutive EAGER runs of this same
    deterministic model gave run1 != run2 (differing from row 1, max|diff| 7.5e-09) and
    run2 == run3. So "graphed == eager bitwise" is not even well posed until both are warm --
    the eager baseline is not bitwise reproducible against ITSELF. Warm first, and then all four
    comparisons (eager/eager, graph/graph, graph/eager, replayed-region) are exactly 0.0.

    This is CUDA-only and TorchScript-only, so it does not touch the CPU suite's seeded-reproducibility
    gates: `euler_compiled` is selected only on CUDA in a real run, and the CPU tests that call it
    directly (test_each_compiled_step_follows_its_models_registered_noise_flag here, and
    test_compiled_step_matches_eager in tests/test_user_models.py) compare it with the eager `euler`
    under one seed, not with a seeded reference.
    """
    from core import config as _cfg
    from core.Solvers import sdeint as _sd
    if not torch.cuda.is_available():
        print("      (no CUDA -- skipping the graph/eager equivalence check)")
        return
    dev = torch.device("cuda")
    B, T = 128, 2 * _cfg.SOLVER_GRAPH_CHUNK + 3        # 2 full chunks + a 2-step tail
    x0 = torch.linspace(-0.2, 0.2, B, device=dev).unsqueeze(1).repeat(1, 3).contiguous()
    dt = 0.001

    prev = _cfg.SOLVER_CUDA_GRAPHS
    try:
        _cfg.SOLVER_CUDA_GRAPHS = False
        for _ in range(3):                             # specialise the scripted step; see above
            _sd.Solver().euler_compiled(_graph_test_model(B, T, dev), x0.clone(), dt, T)
        eager = _sd.Solver().euler_compiled(_graph_test_model(B, T, dev), x0.clone(), dt, T)
        _cfg.SOLVER_CUDA_GRAPHS = True
        _sd._GRAPH_CACHE.clear()
        graphed = _sd.Solver().euler_compiled(_graph_test_model(B, T, dev), x0.clone(), dt, T)
    finally:
        _cfg.SOLVER_CUDA_GRAPHS = prev

    n_full = (T - 1) // _cfg.SOLVER_GRAPH_CHUNK * _cfg.SOLVER_GRAPH_CHUNK
    assert torch.equal(graphed[:n_full + 1], eager[:n_full + 1]), (
        "the GRAPH-REPLAYED region disagrees with the eager loop -- this is the region the capture "
        f"owns, max|diff|={float((graphed[:n_full + 1] - eager[:n_full + 1]).abs().max()):.3e}")

    assert graphed.shape == eager.shape == (T, B, 3), (graphed.shape, eager.shape)
    assert torch.equal(graphed[0], x0), "row 0 must be the initial condition, untouched"
    assert torch.isfinite(graphed).all(), "graphed trajectory went non-finite"
    assert float((graphed[-1] - graphed[0]).abs().max()) > 1e-3, \
        "the trajectory did not move -- the test would pass trivially"
    assert torch.equal(graphed, eager), \
        f"graphed and eager disagree, max|diff|={float((graphed - eager).abs().max()):.3e}"


@pytest.mark.gpu
def test_the_cuda_graph_preserves_the_rng_contract_a_cache_resume_depends_on():
    """A resume of the training checkpoint (the simulation cache) restores the CUDA RNG state and
    expects the noise stream to continue from there.

    A captured graph could plausibly have broken this in two ways: by FREEZING the noise (replaying
    identical draws, which would silently collapse every ensemble to one trajectory), or by keeping a
    private offset that torch.cuda.set_rng_state_all cannot rewind (which would break the
    bit-identical resume). Neither happens, and both are cheap to keep pinned.
    """
    from core import config as _cfg
    from core.Solvers import sdeint as _sd
    if not torch.cuda.is_available():
        print("      (no CUDA -- skipping the graph RNG contract check)")
        return
    dev = torch.device("cuda")
    B, T = 128, 2 * _cfg.SOLVER_GRAPH_CHUNK + 1
    x0 = torch.zeros((B, 3), device=dev)
    dt = 0.001

    def run():
        from core.Models.nadrowski_model import NadrowskiModel
        o = lambda v: torch.full((B,), float(v), device=dev)
        f = torch.zeros((B, 1, T), device=dev)
        m = NadrowskiModel(o(0.8), o(3.57), o(1.32), o(0.027), o(0.268), o(0.95), o(10.), o(14.1),
                           o(50.), o(1.5), f, batch_size=B, device=dev, dtype=torch.float32)
        return _sd.Solver().euler_compiled(m, x0.clone(), dt, T)

    prev = _cfg.SOLVER_CUDA_GRAPHS
    try:
        _cfg.SOLVER_CUDA_GRAPHS = True
        _sd._GRAPH_CACHE.clear()
        a = run()
        b = run()
        assert not torch.equal(a, b), \
            "consecutive graphed runs produced IDENTICAL noise -- the RNG is frozen inside the graph"

        state = torch.cuda.get_rng_state_all()
        c = run()
        torch.cuda.set_rng_state_all(state)
        d = run()
        assert torch.equal(c, d), \
            ("restoring the CUDA RNG state did not reproduce the run -- a simulation-cache resume "
             "would break")
    finally:
        _cfg.SOLVER_CUDA_GRAPHS = prev


@pytest.mark.gpu
def test_two_batches_at_different_steps_share_one_capture():
    """The step is a static buffer copied into the captured graph per call, like the parameters, and not
    part of the capture's key: batches of one width at different steps (every training batch has its own)
    replay one graph, and each integrates at its own step -- the graph equals the eager loop at that step."""
    from core import config as _cfg
    from core.Solvers import sdeint as _sd
    if not torch.cuda.is_available():
        print("      (no CUDA -- skipping the shared-capture check)")
        return
    dev = torch.device("cuda")
    B, T = 128, 2 * _cfg.SOLVER_GRAPH_CHUNK + 3
    x0 = torch.linspace(-0.2, 0.2, B, device=dev).unsqueeze(1).repeat(1, 3).contiguous()
    prev = _cfg.SOLVER_CUDA_GRAPHS
    try:
        _cfg.SOLVER_CUDA_GRAPHS = False
        eager = {}
        for dt in (0.001, 0.0017):
            for _ in range(3):                         # warm the scripted step (see the bitwise test above)
                _sd.Solver().euler_compiled(_graph_test_model(B, T, dev), x0.clone(), dt, T)
            eager[dt] = _sd.Solver().euler_compiled(_graph_test_model(B, T, dev), x0.clone(), dt, T)
        _cfg.SOLVER_CUDA_GRAPHS = True
        _sd._GRAPH_CACHE.clear()
        graphed = {dt: _sd.Solver().euler_compiled(_graph_test_model(B, T, dev), x0.clone(), dt, T)
                   for dt in (0.001, 0.0017)}
        assert len(_sd._GRAPH_CACHE) == 1, f"{len(_sd._GRAPH_CACHE)} captures for one width"
    finally:
        _cfg.SOLVER_CUDA_GRAPHS = prev
    assert not torch.equal(graphed[0.001], graphed[0.0017]), "the second step was not honoured"
    for dt in graphed:
        assert torch.equal(graphed[dt], eager[dt]), \
            f"step {dt}: the shared capture disagrees with the eager loop, max|diff| " \
            f"{float((graphed[dt] - eager[dt]).abs().max()):.3e}"


@pytest.mark.gpu
def test_a_captured_graph_keeps_its_step_so_a_step_built_later_never_replays_it():
    """The graph cache knows a step only by its address, so each captured graph holds its step: while the graph is
    kept, no step built later can be given that address and replay a graph captured for another. A model of your own
    builds its compiled steps anew each time the models are loaded, and its save in the model builder lets the old
    ones go; a new step put at an old one's address would find the old graph and integrate the old equation with the
    new parameters, saying nothing. A step whose only other reference is dropped stays alive while its graph is kept,
    and a step built after it is captured on its own and integrates its own equation."""
    import gc
    import weakref
    from core import config as _cfg
    from core.Solvers import sdeint as _sd
    if not torch.cuda.is_available():
        print("      (no CUDA -- skipping the check that a captured graph keeps its step)")
        return
    dev = torch.device("cuda")
    B, T, dt = 4, _cfg.SOLVER_GRAPH_CHUNK + 1, 0.01       # one whole chunk: one replay and no eager tail

    def built(rate):
        """A corrected step of its own, as a load builds one: the state moves by ``rate`` a unit of time."""
        def step(x, force_now, force_next, dW, step_size, root):
            return x + rate * step_size
        return step

    class OwnModel:
        """What the compiled loop reads of a model: its device, its drive, its parameters and its step."""

        def __init__(self, step):
            self.device, self.compiled_corrected_step = dev, step
            self.force = torch.zeros((B, 1, T), device=dev)

        def compiled_params(self):
            return ()

    prev, disabled = _cfg.SOLVER_CUDA_GRAPHS, _sd._GRAPH_DISABLED
    try:
        _cfg.SOLVER_CUDA_GRAPHS = True
        _sd._GRAPH_CACHE.clear()
        first = built(1.0)
        held = weakref.ref(first)
        _sd.Solver().heun_compiled(OwnModel(first), torch.zeros((B, 1), device=dev), dt, T)
        assert len(_sd._GRAPH_CACHE) == 1 and not _sd._GRAPH_DISABLED, "the step was never captured"
        del first
        gc.collect()
        assert held() is not None, "the graph cache let its step go: a step built later can be given its address"
        later = _sd.Solver().heun_compiled(OwnModel(built(-1.0)), torch.zeros((B, 1), device=dev), dt, T)
        assert len(_sd._GRAPH_CACHE) == 2 and not _sd._GRAPH_DISABLED, \
            "a step built later found the graph captured for another"
    finally:
        _cfg.SOLVER_CUDA_GRAPHS, _sd._GRAPH_DISABLED = prev, disabled
        _sd._GRAPH_CACHE.clear()
    want = -dt * torch.arange(T, dtype=torch.float32, device=dev).reshape(T, 1, 1).expand(T, B, 1)
    assert torch.allclose(later, want, atol=1e-5), "the step built later did not integrate its own equation"


@pytest.mark.gpu
def test_the_corrected_steps_cuda_graph_matches_its_eager_loop_bitwise():
    """The corrected step replayed from a captured graph integrates the SAME trajectory as its eager compiled loop.

    Each corrected step reads the drive at its start and at its end, so the capture's drive buffer holds one
    point more than its steps and each replay is filled with one point more than it integrates: exactly where an
    off-by-one would hide, as slightly-wrong physics. A capture is made (a buffer too short fails the capture,
    and the run falls back to the eager loop, which would pass the comparison unseen), and it equals the warm
    eager loop bit for bit over two whole chunks and an eager tail, with the noise off and a changing drive."""
    from core import config as _cfg
    from core.Solvers import sdeint as _sd
    if not torch.cuda.is_available():
        print("      (no CUDA -- skipping the corrected step's graph/eager equivalence check)")
        return
    dev = torch.device("cuda")
    B, T = 128, 2 * _cfg.SOLVER_GRAPH_CHUNK + 3        # 2 full chunks + a 2-step tail
    x0 = torch.linspace(-0.2, 0.2, B, device=dev).unsqueeze(1).repeat(1, 3).contiguous()
    dt = 0.001
    prev, disabled = _cfg.SOLVER_CUDA_GRAPHS, _sd._GRAPH_DISABLED
    try:
        _cfg.SOLVER_CUDA_GRAPHS = False
        for _ in range(3):                             # specialise the scripted step (see the plain step's test)
            _sd.Solver().heun_compiled(_graph_test_model(B, T, dev), x0.clone(), dt, T)
        eager = _sd.Solver().heun_compiled(_graph_test_model(B, T, dev), x0.clone(), dt, T)
        _cfg.SOLVER_CUDA_GRAPHS = True
        _sd._GRAPH_CACHE.clear()
        graphed = _sd.Solver().heun_compiled(_graph_test_model(B, T, dev), x0.clone(), dt, T)
        assert len(_sd._GRAPH_CACHE) == 1 and not _sd._GRAPH_DISABLED, "the corrected step was never captured"
    finally:
        _cfg.SOLVER_CUDA_GRAPHS, _sd._GRAPH_DISABLED = prev, disabled
        _sd._GRAPH_CACHE.clear()
    assert graphed.shape == eager.shape == (T, B, 3), (graphed.shape, eager.shape)
    assert torch.isfinite(graphed).all() and float((graphed[-1] - graphed[0]).abs().max()) > 1e-3
    assert torch.equal(graphed, eager), \
        f"the corrected step's graph and eager loop disagree, max|diff|={float((graphed - eager).abs().max()):.3e}"


@pytest.mark.gpu
def test_the_corrected_steps_graph_keeps_the_rng_contract_a_cache_resume_depends_on():
    """The corrected step's captured graph draws fresh noise on every replay, and restoring the card's random state
    reproduces a run, as the plain step's graph does: a simulation-cache resume restores that state and expects
    the noise to continue from there."""
    from core import config as _cfg
    from core.Solvers import sdeint as _sd
    from core.Models.nadrowski_model import NadrowskiModel
    if not torch.cuda.is_available():
        print("      (no CUDA -- skipping the corrected step's graph RNG contract check)")
        return
    dev = torch.device("cuda")
    B, T = 128, 2 * _cfg.SOLVER_GRAPH_CHUNK + 1
    x0 = torch.zeros((B, 3), device=dev)

    def run():
        o = lambda v: torch.full((B,), float(v), device=dev)  # noqa: E731
        m = NadrowskiModel(o(0.8), o(3.57), o(1.32), o(0.027), o(0.268), o(0.95), o(10.), o(14.1),
                           o(50.), o(1.5), torch.zeros((B, 1, T), device=dev), batch_size=B, device=dev)
        return _sd.Solver().heun_compiled(m, x0.clone(), 0.001, T)

    prev, disabled = _cfg.SOLVER_CUDA_GRAPHS, _sd._GRAPH_DISABLED
    try:
        _cfg.SOLVER_CUDA_GRAPHS = True
        _sd._GRAPH_CACHE.clear()
        a, b = run(), run()
        assert len(_sd._GRAPH_CACHE) == 1, "the corrected step was never captured"
        assert not torch.equal(a, b), "consecutive graphed runs drew IDENTICAL noise -- the RNG is frozen in the graph"
        state = torch.cuda.get_rng_state_all()
        c = run()
        torch.cuda.set_rng_state_all(state)
        d = run()
        assert torch.equal(c, d), "restoring the CUDA RNG state did not reproduce the run"
    finally:
        _cfg.SOLVER_CUDA_GRAPHS, _sd._GRAPH_DISABLED = prev, disabled
        _sd._GRAPH_CACHE.clear()


@pytest.mark.gpu
def test_the_graph_cache_is_not_hung_off_the_solver_class():
    """The rule that `sdeint.Solver` is resolved at call time, in a new costume.

    The graph cache is module-level, NOT a Solver attribute or a module-level Solver singleton,
    because `sdeint.Solver` must stay resolvable at CALL time for
    test_solver_failure_raises_instead_of_killing_the_process to patch it. It is also bounded --
    graph memory lives in a private pool that torch.cuda.empty_cache() cannot reclaim.
    """
    import inspect
    from core import config as _cfg
    from core.Solvers import sdeint as _sd
    src = inspect.getsource(_sd)
    assert "_GRAPH_CACHE" in src and isinstance(_sd._GRAPH_CACHE, dict)
    assert not hasattr(_sd.Solver, "_GRAPH_CACHE"), "the cache must not live on the Solver class"
    for bad in ("_SOLVER_SINGLETON", "_SOLVER = Solver()"):
        assert bad not in src, f"{bad}: a module-level Solver singleton would break the class patch"
    assert _cfg.SOLVER_GRAPH_CACHE_MAX >= 1
    if not torch.cuda.is_available():
        print("      (no CUDA -- cache-bound check is structural only)")
        return
    assert len(_sd._GRAPH_CACHE) <= _cfg.SOLVER_GRAPH_CACHE_MAX, "graph cache exceeded its bound"


def test_n_max_and_step_are_no_longer_hidden_inside_gen_prior():
    """Two of gen_prior's four "constants" were not constants at all.

    ``n_max`` was the literal 175000 written inside the function body, silently overriding
    construct_prior's own n_max=200000 default -- nothing named it, so nothing could change it. Worse,
    ``step`` (the flood-fill's random-walk stride) was never threaded through gen_prior at all, so
    construct_prior's default won no matter what any caller asked for. Both are arguments now, and
    both default to a named config constant.

    HDBSCAN's two come with them, and they are NOT a tuning preference: the label count is handed
    straight to the GMM's n_components, so min_cluster_size decides how many MODES the prior has
    (measured on one small build: 5 -> 15 components, 60 -> 1). A prior with a different component
    count is a different prior, not a faster one.
    """
    import inspect as _inspect
    params = _inspect.signature(pipeline_mod.gen_prior).parameters
    for knob in ("n_max", "step", "min_cluster_size", "min_samples"):
        assert knob in params, f"gen_prior must accept {knob!r} rather than hiding it in the body"
        assert params[knob].default is None, (
            f"gen_prior's {knob!r} must default to None so the CALLER resolves it against config -- "
            f"a literal default here is the hardcode this test exists to prevent")

    body = code_only(pipeline_mod.gen_prior)
    assert "175000" not in body and "175_000" not in body, (
        "the 175000 max-sets literal is back inside gen_prior; it belongs in "
        "config.PRIOR_SWEEP_MAX_SETS, reached through the n_max argument")
    for knob in ("n_max", "step", "min_cluster_size", "min_samples"):
        assert body.count(knob) >= 2, (
            f"gen_prior accepts {knob!r} but never uses it -- accepted-and-dropped is exactly the "
            f"failure a signature check alone would miss")


def test_the_local_sweep_is_not_pinned_to_the_cpu_in_any_prior():
    """THE FLOOD-FILL HAD BEEN ON THE CPU IN ALL FOUR PRIORS while the global census ran on the GPU --
    which is backwards, because the flood-fill is the larger half of the work.

    ``_local_map`` was a @staticmethod in NadrowskiPrior, BPPrior and HopfPrior, so it could not see
    self.device even in principle, and every one of them opened by hardcoding torch.device('cpu').
    UserPrior's was an instance method and hardcoded it anyway. Measured on the real inner loop
    (1024 trajectories x 40,000 steps): 6.32 s per iteration on the CPU against 0.357 s on CUDA, a
    17.7x difference; end to end on a small build, 9.01 s -> 2.83 s.

    Asserted on PARSED source, never raw text -- see tests/_fixtures.code_only.
    """
    from core.SBI.Priors import bp_prior, hopf_prior, nadrowski_prior
    from core.SBI.Priors.user_prior import UserPrior as _UserPrior
    import inspect as _inspect

    for cls in (nadrowski_prior.NadrowskiPrior, bp_prior.BPPrior,
                hopf_prior.HopfPrior, _UserPrior):
        fn = cls.__dict__.get("_local_map")
        assert fn is not None, f"{cls.__name__} has no _local_map of its own"
        assert not isinstance(fn, staticmethod), (
            f"{cls.__name__}._local_map is a @staticmethod, so it cannot see self.sweep_device -- "
            f"that is how the CPU hardcode survived in three priors at once")
        assert "self" in _inspect.signature(fn).parameters, \
            f"{cls.__name__}._local_map must be an instance method"
        body = code_only(fn)
        for bad in ("torch.device('cpu')", 'torch.device("cpu")'):
            assert bad not in body, (
                f"{cls.__name__}._local_map hardcodes {bad} again -- it must simulate on "
                f"self.sweep_device, which resolve_sweep_device already degrades to the CPU")
        assert "sweep_device" in body, (
            f"{cls.__name__}._local_map must simulate on self.sweep_device")


def test_the_sweep_device_degrades_to_the_cpu_instead_of_raising(caplog):
    """A caller's device is normally already CPU on a machine without CUDA, so this is for the case
    where one is handed a cuda device anyway: it must DEGRADE with a logged WARNING rather than raise
    halfway through a multi-minute sweep. A warning, not an information line: the operator asked for
    the card and is not getting it."""
    from core.SBI.Priors import prior as _prior_mod

    assert _prior_mod.resolve_sweep_device(torch.device("cpu")).type == "cpu"

    saved = torch.cuda.is_available
    caplog.clear()
    try:
        torch.cuda.is_available = lambda: False
        got = _prior_mod.resolve_sweep_device(torch.device("cuda"))
    finally:
        torch.cuda.is_available = saved
    assert got.type == "cpu", "a cuda device with no CUDA must fall back, not raise"
    said = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "core.SBI.Priors.prior"]
    assert len(said) == 1 and said[0][0] == "WARNING" and "falling back" in said[0][1].lower(), (
        "the fallback must SAY so, as a warning -- a sweep silently running 17.7x slower than asked "
        f"is the failure this whole change removed: {said}")


# ── the prior's fill: the random walk that densifies the stable set the sweep found ──────────────
def _walker():
    """A concrete prior whose shared walk can be driven with a stand-in stability test."""
    from core.SBI.Priors.nadrowski_prior import NadrowskiPrior
    p = NadrowskiPrior(torch.float32, torch.device("cpu"))
    p.sweep_device = torch.device("cpu")          # construct_prior sets this before the walk runs
    return p


def _always_finite(thetas):
    return torch.ones(thetas.shape[0], dtype=torch.bool)


def test_the_fill_keeps_no_point_outside_the_box():
    """A step past a bound is outside the prior's support, however stable its simulation.

    The walk once accepted any step whose trajectory stayed finite, so a step from a point near a
    bound could land outside the box; the fit then clamped it to just inside the bound, where a pile
    of such points became a spike component at the box's edge. Seeds sitting ON the edges and corners
    send about half of every step outside, so a missing box check cannot hide here."""
    bounds = [(0.0, 1.0), (-2.0, 3.0)]
    seeds = [[0.0, -2.0], [1.0, 3.0], [0.0, 0.5], [1.0, -2.0], [0.5, 3.0]]
    torch.manual_seed(0)
    got = _walker()._walk(seeds, bounds, 64, 2, 400, 0.05, _always_finite)
    assert len(got) > 400, f"the walk stopped at {len(got)} points, short of its limit"
    pts = torch.tensor(got)
    lo = torch.tensor([b[0] for b in bounds])
    hi = torch.tensor([b[1] for b in bounds])
    outside = int((~((pts >= lo) & (pts <= hi)).all(dim=1)).sum())
    assert outside == 0, f"{outside} of {len(got)} kept points lie outside the box"


def test_the_fill_spreads_its_steps_across_every_kept_point():
    """The fill must densify the stable set evenly, never pile its steps onto a few points.

    It once popped kept points one at a time and gave each a whole batch of steps, so at the default
    sizes its budget ran out after the first ~72 of ~100,000 swept points: about a quarter of the
    prior's weight ended up in tight clumps around them. Here every new point is attributed to its
    nearest seed (the steps are far smaller than the seeds' spacing, so a seed's count includes the
    points its own new points went on to seed). The limits come from the defect, not from one
    stream's draw: the old walk gives a whole batch of 32 steps to one seed and reaches 9 seeds,
    while over 200 streams the even walk's busiest seed took at most 17 and it reached at least 108."""
    torch.manual_seed(1)
    n_seed = 200
    seeds = torch.rand(n_seed, 3).tolist()
    seed_set = {tuple(s) for s in seeds}
    got = _walker()._walk(seeds, [(0.0, 1.0)] * 3, 32, 3, n_seed + 256, 1e-4, _always_finite)
    new = torch.tensor([p for p in got if p not in seed_set])
    assert new.shape[0] >= 256, f"the walk added only {new.shape[0]} points"
    parent = torch.cdist(new, torch.tensor(seeds)).argmin(dim=1)
    per_seed = torch.bincount(parent, minlength=n_seed)
    assert int(per_seed.max()) < 24, (
        f"one seed took {int(per_seed.max())} of {new.shape[0]} new points: the walk is clumping")
    assert int((per_seed > 0).sum()) >= n_seed // 4, (
        f"only {int((per_seed > 0).sum())} of {n_seed} seeds took a step: the walk is not spreading")


def test_the_fill_steps_from_the_points_it_added_as_well_as_from_the_seeds():
    """Parents are drawn from every point kept so far, so the walk can go on from its own points,
    which is how it follows a thin stable region instead of staying one step from the sweep's points.
    From one seed, a single step of 0.01 lands more than 0.06 away with a probability of about
    e^-18; only a chain of steps through points the walk itself added gets that far. (Over 100
    streams the farthest of 2,000 kept points was never nearer than 0.08.)"""
    torch.manual_seed(4)
    seed = [0.5, 0.5]
    got = _walker()._walk([seed], [(0.0, 1.0), (0.0, 1.0)], 16, 2, 2000, 0.01, _always_finite)
    far = max(math.dist(p, seed) for p in got)
    assert far > 0.06, f"no kept point is more than one step from the seed (farthest {far:.3f})"


def test_the_fill_keeps_no_step_whose_simulation_diverged():
    """Stability is the walk's test: a step whose trajectory went non-finite is never kept."""
    seeds = [[0.40, 0.5], [0.44, 0.5]]
    diverges_at = 0.45
    torch.manual_seed(2)
    got = _walker()._walk(seeds, [(0.0, 1.0), (0.0, 1.0)], 32, 2, 200, 0.02,
                          lambda th: th[:, 0] < diverges_at)
    new = [p for p in got if list(p) not in seeds]
    assert new, "the walk kept nothing, so the test proves nothing"
    assert all(p[0] < diverges_at for p in new), "a step whose simulation diverged was kept"


def test_the_fill_stops_when_a_round_keeps_nothing():
    """With nothing stable to step to, the walk must end, not spin until its limit."""
    calls = []

    def never(thetas):
        calls.append(thetas.shape[0])
        return torch.zeros(thetas.shape[0], dtype=torch.bool)

    seeds = [[0.2, 0.2], [0.8, 0.8]]
    got = _walker()._walk(seeds, [(0.0, 1.0), (0.0, 1.0)], 16, 2, 10_000, 0.01, never)
    assert got == sorted(tuple(s) for s in seeds)
    assert calls == [16], f"the walk ran {len(calls)} rounds after one that kept nothing"


def test_the_fill_returns_its_points_sorted_and_says_what_it_kept(caplog):
    """The fit sees the kept points in one order for every model (a set's own order varies with its
    values, which made a user model's prior unreproducible from its points), and the prior's log
    says how many steps the walk tried and why it rejected the rest."""
    import logging
    import re
    caplog.set_level(logging.INFO, logger="core.SBI.Priors.prior")
    seeds = [[0.0, 0.1], [0.5, 0.78], [0.9, 0.2]]      # one on an edge, one beside the instability
    torch.manual_seed(3)
    got = _walker()._walk(seeds, [(0.0, 1.0), (0.0, 1.0)], 32, 2, 150, 0.05,
                          lambda th: th[:, 1] < 0.8)
    assert got == sorted(got), "the walk's points are not sorted"
    said = [r.getMessage() for r in caplog.records
            if r.name == "core.SBI.Priors.prior" and "[prior] fill" in r.getMessage()]
    assert len(said) == 1, said
    m = re.search(r"kept (\d+) new sets from (\d+) steps \((\d+) outside the box, (\d+) unstable\); "
                  r"(\d+) sets in all", said[0])
    assert m, said[0]
    kept, tried, outside, unstable, total = map(int, m.groups())
    assert total == len(got) and kept == total - len(seeds)
    assert kept + outside + unstable == tried and tried % 32 == 0
    assert outside > 0 and unstable > 0, "the stand-in should have produced both rejections"


def test_every_prior_class_fills_through_the_shared_walk_with_its_box(monkeypatch):
    """One walk serves all four model classes, so the box check and the even spread cannot drift
    apart between them; each class supplies only its own simulation."""
    from types import SimpleNamespace
    from core.Models.user_model import parse_user_model
    from core.SBI.Priors import bp_prior, hopf_prior, nadrowski_prior, prior as prior_mod
    from core.SBI.Priors.user_prior import UserPrior

    seen = []

    def spy(self, stable_params, prior_bounds, batch_size, n_params, n_max, step, finite):
        seen.append((type(self).__name__, prior_bounds, callable(finite)))
        return sorted(tuple(p) for p in stable_params)

    monkeypatch.setattr(prior_mod.Prior, "_walk", spy)
    bounds = [(0.0, 1.0), (0.0, 2.0)]
    seeds = [[0.5, 1.0], [0.2, 0.3]]
    t = torch.linspace(0.0, 1.0, 11)
    # the spec a loaded model of one's own carries: its compiled definition sizes the walk's zero drive
    user = UserPrior(SimpleNamespace(n_vars=1, variables=[{"init": 0.0}],
                                     compiled=parse_user_model([{"name": "x", "drift": "-a*x", "D": "b"}])),
                     torch.float32, torch.device("cpu"))
    for p in (nadrowski_prior.NadrowskiPrior(), hopf_prior.HopfPrior(), bp_prior.BPPrior(), user):
        p.sweep_device = torch.device("cpu")
        out = p._local_map(t, seeds, 4, 2, 10, 0.01, 1, False, False, bounds)
        assert out == sorted(tuple(s) for s in seeds), type(p).__name__
    assert [s[0] for s in seen] == ["NadrowskiPrior", "HopfPrior", "BPPrior", "UserPrior"], seen
    assert all(s[1] == bounds and s[2] for s in seen), seen


def test_the_stability_sweep_screens_the_full_duration_and_says_what_it_kept(monkeypatch, caplog):
    """Every kept point passes one test: finite over the whole stability duration.

    The sweep once simulated only the first half of the duration, and its points went into the kept
    set without a second look, so part of the prior had passed a shorter test than the rest. Checked
    through gen_prior, the call the prior stage makes."""
    import logging
    from core.SBI import prior_screen
    from core.SBI.Priors import nadrowski_prior

    seen = {}
    seeds = np.random.default_rng(0).uniform(0.1, 0.9, size=(100, 2)).tolist()

    def fake_sweep(self, t, n_params, prior_bounds, segs, batch_size, num_iterations, steady, sdd):
        seen["sweep"] = t.shape[0]
        return seeds

    def fake_fill(self, t, stable, batch_size, n_params, n_max, step, segs, steady, sdd,
                  prior_bounds=None):
        seen["fill"] = t.shape[0]
        return sorted(tuple(p) for p in stable)

    monkeypatch.setattr(nadrowski_prior.NadrowskiPrior, "_global_map", fake_sweep)
    monkeypatch.setattr(nadrowski_prior.NadrowskiPrior, "_local_map", fake_fill)
    caplog.set_level(logging.INFO, logger="core.SBI.Priors.prior")
    t = torch.linspace(0.0, 10.0, 1001)
    prior_screen.gen_prior("NADROWSKI", t, 64, 32, 1, [(0.0, 1.0), (0.0, 1.0)], num_iterations=2,
                           dtype=torch.float32, device=torch.device("cpu"))
    assert seen == {"sweep": 1001, "fill": 1001}, (
        f"the sweep and the fill must both screen the whole grid: {seen}")
    said = [r.getMessage() for r in caplog.records
            if r.name == "core.SBI.Priors.prior" and "[prior] stability sweep" in r.getMessage()]
    assert said == ["[prior] stability sweep: kept 100 of 128 candidates over 1001 steps"], said


def test_the_sweep_and_flow_knobs_are_ARGUMENTS_because_the_constants_are_snapshotted():
    """EVERY KNOB MUST BE AN ARGUMENT, and it must reach the thing it configures.

    orchestrator does `from .config import PRIOR_SWEEP_ITERATIONS, NSF_HIDDEN_FEATURES, ...`, which
    binds all of them at IMPORT. So a panel that "configured" a run by assigning to
    config.PRIOR_SWEEP_ITERATIONS would change nothing, the run would use the default, and there
    would be nothing in the log to say so. That is the trap the training budget was made a parameter
    for, and it applies to every knob the GUI now exposes.

    THE SIGNATURE CHECK ALONE IS NOT ENOUGH. A parameter that is accepted and then never read is
    indistinguishable from the bug, from the caller's side -- so each knob is also required to be
    USED in the body it was added to. That is the accepted-and-dropped failure mode.
    """
    import inspect as _inspect

    for fn, knobs in (
        (orchestrator.build_prior,
         ("num_iterations", "sweep_batch", "max_sets", "walk_step",
          "min_cluster_size", "min_samples")),
        (orchestrator.build_posterior,
         ("hidden_features", "num_transforms", "learning_rate", "stop_after_epochs",
          "max_num_epochs", "checkpoint_every",
          "fisher_m", "fisher_dz", "fisher_points")),
    ):
        params = _inspect.signature(fn).parameters
        body = code_only(fn)
        for knob in knobs:
            assert knob in params, (
                f"{fn.__name__} must accept {knob!r} as an ARGUMENT -- assigning to the config "
                f"constant is a silent no-op, because orchestrator snapshots it at import")
            assert params[knob].default is None, (
                f"{fn.__name__}'s {knob!r} must default to None, so 'not supplied' is distinct from "
                f"a value and the config constant is resolved inside the function")
            # >= 2: once binding it in the signature, at least once reading it in the body.
            assert body.count(knob) >= 2, (
                f"{fn.__name__} accepts {knob!r} and never reads it -- accepted-and-dropped, the "
                f"failure a signature check alone misses")


def test_the_prior_sweep_constants_are_named_in_config():
    """The literals that used to be buried now have names, and the GUI binds to these."""
    for name in ("PRIOR_SWEEP_MAX_SETS", "PRIOR_SWEEP_STEP", "PRIOR_SWEEP_ON_ACCELERATOR",
                 "PRIOR_CLUSTER_MIN_SIZE", "PRIOR_CLUSTER_MIN_SAMPLES"):
        assert hasattr(config, name), f"config.{name} is missing; the GUI field has nothing to bind to"
    assert config.PRIOR_SWEEP_MAX_SETS == 175_000, "the historical max-sets value must be preserved"
    assert config.PRIOR_CLUSTER_MIN_SIZE == 50 and config.PRIOR_CLUSTER_MIN_SAMPLES == 10, (
        "HDBSCAN's two decide the GMM's component count, so changing their defaults changes what "
        "prior a default build produces -- keep them at the measured historical values")


# ── 2026-08-27: the recovery path was the thing that killed the run ──────────────────────────────
def _raising_empty_cache(calls):
    """A torch.cuda.empty_cache stand-in that fails the way the real one did on 2026-08-27.

    A RAW driver torch.AcceleratorError, not torch.OutOfMemoryError -- that distinction is the whole
    of the raw-driver OOM form and the reason `_is_oom` carries a message test as well as a type test.
    """
    def fake():
        calls.append(1)
        raise torch.AcceleratorError("CUDA error: out of memory")
    return fake


def _cuda_release_probe(fn):
    """Run ``fn`` with device.type == 'cuda' faked past the guards in _release_device_memory.

    _release_device_memory returns early on a non-CUDA device, so on a CPU test box the guarded body
    would never execute and the regression would go unpinned. A tiny stand-in device object gets the
    body to run while the torch entry points it calls are themselves monkeypatched.
    """
    class _FakeDevice:
        type = "cuda"
    return fn(_FakeDevice())


def test_the_release_path_survives_a_failing_empty_cache():
    """THE 2026-08-27 REGRESSION. The retrain caught a real OOM at batch 351/5000, exited its except
    block, and was then killed by `torch.cuda.empty_cache()` raising an AcceleratorError of its own
    from OUTSIDE any handler -- so the run died on its own RECOVERY, and because the except clause
    had already closed, Python attached no context and the traceback said nothing about the OOM.

    A release is best-effort by definition: every caller is already recovering and its next act is to
    retry smaller. This asserts the whole ladder still completes when all three releases fail."""
    # torch.backends.cuda.cufft_plan_cache is a DEVICE-PROXYING descriptor: assigning to its .clear
    # raises before the test starts. It is left real, which costs nothing -- whatever it does, the
    # guard under test absorbs it, and that is precisely the behaviour being asserted.
    saved_empty = torch.cuda.empty_cache
    saved_drop = _sdeint_mod.drop_graph_cache
    saved_floor = pipeline_mod._MIN_SIM_CHUNK
    calls = []
    try:
        torch.cuda.empty_cache = _raising_empty_cache(calls)
        _sdeint_mod.drop_graph_cache = _raising_empty_cache(calls)
        # 1. the helper absorbs every failing release and returns normally
        _cuda_release_probe(pipeline_mod._release_device_memory)
        assert len(calls) == 2, f"both patched releases must be attempted, got {len(calls)}"
        # 2. and the retry ladder it sits inside still reconstructs the batch.
        #    _MIN_SIM_CHUNK is lowered so 8 rows can actually halve -- at the production floor of 256
        #    an 8-row range is below 2*floor and re-raises by design.
        pipeline_mod._MIN_SIM_CHUNK = 1
        seen = []
        out = pipeline_mod._rows_with_oom_retry(
            _oom_at(4, seen), 0, 8, per_row_elements=10, device=torch.device("cpu"))
        assert torch.equal(out, torch.arange(0, 8, dtype=torch.float32).unsqueeze(1).repeat(1, 3)), \
            "a release that fails throughout must still leave the batch exactly reconstructed"
    finally:
        torch.cuda.empty_cache = saved_empty
        _sdeint_mod.drop_graph_cache = saved_drop
        pipeline_mod._MIN_SIM_CHUNK = saved_floor


def test_the_release_empties_the_allocators_cache_after_the_plans_and_the_graphs_go(monkeypatch):
    """A dropped graph hands its private pool back to the allocator as cached blocks, which only an empty_cache
    after the drop can return to the driver: so the cuFFT plan cache is cleared and the graphs are dropped first, and
    the allocator's cache is emptied last, by a caller that keeps the graphs, or the plans and the graphs, too. Each
    release is a stand-in that records its call, so this runs with no card; on the processor nothing is released."""
    from types import SimpleNamespace
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))
    monkeypatch.setattr(torch.backends.cuda, "cufft_plan_cache", SimpleNamespace(clear=lambda: calls.append("plans")))
    monkeypatch.setattr(_sdeint_mod, "drop_graph_cache", lambda: calls.append("graphs") or 0)
    for kept, want in (({}, ["plans", "graphs", "empty_cache"]), ({"graphs": False}, ["plans", "empty_cache"]),
                       ({"plans": False, "graphs": False}, ["empty_cache"])):
        calls.clear()
        _cuda_release_probe(lambda device: pipeline_mod._release_device_memory(device, **kept))
        assert calls == want, (kept, calls)
    calls.clear()
    pipeline_mod._release_device_memory(torch.device("cpu"))
    assert calls == [], calls


def test_the_release_survives_a_plan_cache_that_cannot_be_reached(monkeypatch, caplog):
    """The plan cache is looked up inside its guard: a manager whose every attribute raises, as the real one does where
    the card cannot be reached, costs one warning, and the graphs are still dropped and the allocator's cache still
    emptied, in that order. A stand-in, so that this holds whether a card is present or not."""
    class _Unreachable:
        def __getattr__(self, name):
            raise RuntimeError("No CUDA GPUs are available")

    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))
    monkeypatch.setattr(torch.backends.cuda, "cufft_plan_cache", _Unreachable())
    monkeypatch.setattr(_sdeint_mod, "drop_graph_cache", lambda: calls.append("graphs") or 0)
    monkeypatch.setattr(pipeline_mod, "_BATCH_TAG", "")
    caplog.clear()
    _cuda_release_probe(pipeline_mod._release_device_memory)
    assert calls == ["graphs", "empty_cache"], calls
    said = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == pipeline_mod.__name__]
    assert said == [("WARNING", "simulation: cuFFT plan-cache clear failed during recovery and was ignored "
                                "(RuntimeError: No CUDA GPUs are available)")], said


def test_the_oom_notice_is_printed_before_the_release(caplog):
    """The notice has to reach the log even when the release that follows it explodes.

    On 2026-08-27 the order was the other way round: `note` was captured, the release raised, and the
    only record of the ORIGINAL failure died with it. Ordering, not wording, is what this pins -- so
    it asserts the notice is present after a release that raises. The notice is a WARNING record (a
    logging call has no once-per-location registry, so every OOM is on the record)."""
    saved_empty = torch.cuda.empty_cache
    saved_floor = pipeline_mod._MIN_SIM_CHUNK
    caplog.clear()
    try:
        torch.cuda.empty_cache = _raising_empty_cache([])
        pipeline_mod._MIN_SIM_CHUNK = 1
        seen = []
        pipeline_mod._rows_with_oom_retry(
            _oom_at(4, seen), 0, 8, per_row_elements=10, device=torch.device("cpu"))
    finally:
        torch.cuda.empty_cache = saved_empty
        pipeline_mod._MIN_SIM_CHUNK = saved_floor
    notices = [r for r in caplog.records
               if r.name == "core.SBI.pipeline" and "OUTSIDE the simulator retry" in r.getMessage()]
    assert notices, f"the OOM notice was not logged:\n{caplog.text}"
    assert all(r.levelname == "WARNING" for r in notices), [(r.levelname, r.getMessage()) for r in notices]
    assert "out of memory" in notices[0].getMessage(), \
        f"the original error text was not carried into the notice:\n{notices[0].getMessage()}"


def test_the_budget_credits_once_per_training_batch_not_once_per_gen_obs():
    """_BUDGET_RECOVER_AFTER is 32 and every description of it says "32 clean BATCHES". But gen_obs
    is what called _budget_note_ok, and a chi batch makes 1 + K of those -- one spontaneous run plus
    one per probe -- so at the production K the cap probed upward every ~3 batches instead of every
    32. An 0.8x backoff unwound in three batches and kept climbing: the throttle never held, which is
    why a busy card produced repeated OOMs rather than settling into a slower surviving state."""
    saved_cap, saved_clean = pipeline_mod._BUDGET_CAP_ELEMENTS, pipeline_mod._budget_clean_runs
    saved_tag = pipeline_mod._BATCH_TAG
    try:
        pipeline_mod._BUDGET_CAP_ELEMENTS, pipeline_mod._budget_clean_runs = 1_000_000, 0
        pipeline_mod._BATCH_TAG = "training batch 1/5000 [t_scale=1, T=1, n_fine=1, N_points=1, rows=1]"
        for _ in range(1 + 11):                     # a chi batch at K=11
            pipeline_mod._budget_note_ok()
        assert pipeline_mod._budget_clean_runs == 0, (
            f"gen_obs' own calls must not count inside a batch, got "
            f"{pipeline_mod._budget_clean_runs} credits from 12 calls")
        pipeline_mod._budget_note_ok(batch_level=True)
        assert pipeline_mod._budget_clean_runs == 1, "the batch tail must credit exactly once"

        # Outside gen_training_data there is no batch, so the historical per-call credit stands.
        pipeline_mod._BATCH_TAG = ""
        pipeline_mod._budget_note_ok()
        assert pipeline_mod._budget_clean_runs == 2, (
            "outside a training batch every call must still count -- the PPC and the prior sweeps "
            "have no batch to key on and would otherwise never recover the cap")
    finally:
        pipeline_mod._BUDGET_CAP_ELEMENTS = saved_cap
        pipeline_mod._budget_clean_runs = saved_clean
        pipeline_mod._BATCH_TAG = saved_tag


def test_dropping_the_graph_cache_is_available_and_empties_it():
    """The OOM path drops captured graphs because their memory lives in a PRIVATE pool that
    empty_cache() cannot reclaim -- and the halving retry that follows is about to capture ANOTHER
    at the reduced width, since the batch shape is part of the graph key."""
    _sdeint_mod._GRAPH_CACHE[("fake", (1, 2), 1, 50, "f32", "cuda", 0.1)] = {"graph": object()}
    assert len(_sdeint_mod._GRAPH_CACHE) >= 1
    dropped = _sdeint_mod.drop_graph_cache()
    assert dropped >= 1, "drop_graph_cache must report what it dropped"
    assert len(_sdeint_mod._GRAPH_CACHE) == 0, "the cache must be empty afterwards"


def test_the_vram_ceiling_bounds_the_plan_and_stays_out_of_the_identity():
    """SIM_VRAM_CEILING_GIB is the PROACTIVE half of the memory budget: the learned cap can only
    tighten after something has already died, and on a shared Windows card that can be hours in.

    It must NOT reach training_identity. The identity digest names the checkpoint DIRECTORY, so a
    memory knob inside it would rename the directory whenever it moved and silently restart a
    resumable multi-day run from zero -- which is exactly how 884 batches were orphaned on
    2026-08-27. A split batch is row-aligned and produces the same training distribution, so the
    knob genuinely does not describe the data."""
    dev, dt = torch.device("cpu"), torch.float32
    saved = getattr(config, "SIM_VRAM_CEILING_GIB", 0.0)
    # The LEARNED cap is a module global and the OOM tests above leave one behind; it is the other
    # term in the same min(), so without neutralising it this measures that instead of the ceiling.
    saved_cap = pipeline_mod._BUDGET_CAP_ELEMENTS
    try:
        pipeline_mod._BUDGET_CAP_ELEMENTS = None
        config.SIM_VRAM_CEILING_GIB = 0.0
        base = pipeline_mod.sim_memory_budget_elements(dev, dt)
        config.SIM_VRAM_CEILING_GIB = 2.0
        capped = pipeline_mod.sim_memory_budget_elements(dev, dt)
        assert capped == (2.0 * 2 ** 30) // 4, f"ceiling not applied in elements: {capped}"
        assert capped < base, "a 2 GiB ceiling must bind below the CPU default budget"
        config.SIM_VRAM_CEILING_GIB = 0.0
        assert pipeline_mod.sim_memory_budget_elements(dev, dt) == base, "0 must mean off"
    finally:
        config.SIM_VRAM_CEILING_GIB = saved
        pipeline_mod._BUDGET_CAP_ELEMENTS = saved_cap

    import inspect as _inspect
    src = _inspect.getsource(orchestrator.training_identity)
    assert "SIM_VRAM_CEILING" not in src, (
        "the VRAM ceiling must never enter the checkpoint identity -- it would rename the "
        "checkpoint directory and silently restart a resumable run")


def test_the_drive_is_charged_at_its_build_peak():
    """The planner was measured under-counting the drive 4x -- a 2.16 GiB result with an 8.64 GiB
    transient -- a plausible source of the unwrapped OOMs. `_per_row` is
    where that bites: it is the number _budget_note_oom teaches the learned cap, so under-counting
    taught the cap something smaller than what actually failed.

    The multiple is derived by counting the builder's eager allocations (see the constant's comment);
    on CUDA this measures it instead."""
    assert pipeline_mod._FORCE_BUILD_PEAK_MULTIPLE >= 2, "the drive costs more than its result"
    import inspect as _inspect
    src = _inspect.getsource(pipeline_mod.gen_training_data)
    assert "_FORCE_BUILD_PEAK_MULTIPLE * n_force_ch * n_fine_total" in src, (
        "_per_row must charge the drive at its build peak, not at its result size")

    if not torch.cuda.is_available():
        print("      (no CUDA -- the 4x multiple is derived, not measured, on this box)")
        return
    dev = torch.device("cuda")
    B, T = 64, 20_000
    fparams = torch.tensor([[1.0, 0.5, 0.0, 0.0]], device=dev).expand(B, -1).contiguous()
    rparams = torch.tensor([[1.0, 0.0, 1.0, 0.0]], device=dev).expand(B, -1).contiguous()
    t_nd = torch.linspace(0, 1.0, T, device=dev)
    fidx = {"amp": 0, "freq": 1, "phase": 2, "offset": 3}
    ridx = {"t_scale": 0, "t_offset": 1, "f_scale": 2, "f_offset": 3}
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    before = torch.cuda.memory_allocated(dev)
    out = pipeline_mod.build_nondim_sin_force_tensor(fparams, t_nd, rparams, fidx, ridx)
    peak = torch.cuda.max_memory_allocated(dev) - before
    measured = peak / max(1, out.numel() * out.element_size())
    print(f"      measured drive build peak = {measured:.2f}x the result")
    assert measured <= pipeline_mod._FORCE_BUILD_PEAK_MULTIPLE + 0.5, (
        f"the builder now peaks at {measured:.2f}x, above the planner's charged "
        f"{pipeline_mod._FORCE_BUILD_PEAK_MULTIPLE}x -- raise the constant")


def test_the_batch_retry_waits_releases_and_restores_the_rng():
    """The outermost retry does not shrink the work -- it waits and runs the SAME batch again,
    because the failure the halving ladders cannot fix is a card that is momentarily full of
    somebody else's surfaces. Under WDDM those are evictable, so mem_get_info reported them as free
    and the driver lost the eviction race; shrinking does not help, waiting does.

    The re-run must be EXACT. gen_training_data restores the batch's opening RNG snapshot first, so
    the retried batch is the batch that would have been produced. That is worth having but is NOT a
    correctness gate -- an earlier version of this docstring said it was, and that was wrong. The
    checkpoint records the ACTUAL state at every batch boundary and rows already on disk are never
    regenerated, so a re-run that skips the restore is simply a different valid draw. Which is why
    the restore is best-effort; see test_the_batch_retry_survives_a_failing_rng_restore.

    ⚠ IT MUST BE THE SNAPSHOT TAKEN IMMEDIATELY BEFORE `_rows`, NOT `_pending_rng`. `_pending_rng` is
    the state at the TOP of the iteration -- before the theta draw and the chi multipliers -- which
    is what a RESUME needs, because a resume repeats those. The retry does not: it reuses the thetas
    as drawn. Restoring `_pending_rng` would therefore hand `_rows` the noise the theta draw should
    have consumed, and the batch would differ from the one an uninterrupted run produces -- the exact
    defect the restore exists to prevent.

    This pins the structure of that loop, which a full end-to-end OOM cannot be staged for on a CPU
    box."""
    import inspect as _inspect
    src = _inspect.getsource(pipeline_mod.gen_training_data)
    for needle, why in (
        ("TRAINING_BATCH_RETRY_ATTEMPTS", "the retry must be configurable, and disable-able"),
        ("except RuntimeError as _err", "narrow, so a GUI cancel (a BaseException) still escapes"),
        ("not _is_oom(_err)", "a non-OOM RuntimeError is a bug and must not be retried in a loop"),
        ("_release_device_memory(device)", "the full release, graphs included, on the OOM path"),
        ("_cancellable_wait(", "a plain sleep cannot be cancelled -- see core/gui/streams.py"),
        ("_rows_rng = _try_rng_snapshot(", "snapshot the state _rows itself starts from"),
        ("_try_rng_restore(_tc, _rows_rng", "the re-run must resume THAT state, best-effort"),
    ):
        assert needle in src, f"batch retry: {needle!r} missing -- {why}"
    # The release must follow the notice, not precede it (the 2026-08-27 ordering bug).
    # ORDER, not adjacency: anything pinning these two as neighbours goes stale the moment
    # a step is inserted between them -- one later change moved the RNG restore ahead of the
    # release and another put the _we_are_the_holder branch before the wait. This line DID go
    # stale, and took the whole suite down with it, because str.index raises ValueError rather
    # than AssertionError and the old hand-rolled runner caught only the latter: the 26 tests
    # after it never ran. Both halves of that are fixed.
    assert src.index("Waiting") < src.index("_release_device_memory(device)"), \
        "the batch-retry notice must be printed BEFORE the release that may itself fail"


def test_cancellable_wait_returns_and_stays_short(caplog):
    """It sleeps in slices so the cooperative cancel -- which is raised from a stream write or a log
    record on the worker thread -- gets a chance to fire, and logs so a multi-minute pause is not read
    as a hang. The line is an INFORMATION record (the every-5-s wait line): waiting is the
    remedy, not the fault, and the OOM notice before it already carries the warning."""
    import time as _time
    caplog.clear()
    t0 = _time.monotonic()
    pipeline_mod._cancellable_wait(0.2, "unit test")
    assert 0.15 <= _time.monotonic() - t0 < 3.0, "wait did not sleep about the requested time"
    said = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "core.SBI.pipeline"]
    assert len(said) == 1 and said[0][0] == "INFO" and said[0][1].endswith(": unit test -- 0s remaining"), said
    caplog.clear()
    pipeline_mod._cancellable_wait(0.0, "zero")          # must not hang or raise
    assert not any("zero" in r.getMessage() for r in caplog.records), "a zero wait has nothing to say"


# ── 2026-08-28: the recovery step added the day before became the next failure point ─────────────
def test_short_err_survives_an_empty_message():
    """`str(err).splitlines()[0]` raises IndexError when the message is empty, because "".splitlines()
    is [] and not [""]. That is reachable: _is_oom returns True on the TYPE test alone, so a
    zero-message torch.OutOfMemoryError reaches the ladders' note lines -- and reached the error path
    of _release_device_memory, the one function documented never to raise."""
    assert pipeline_mod._short_err(torch.OutOfMemoryError("")) == "OutOfMemoryError"
    assert pipeline_mod._short_err(RuntimeError("boom")) == "RuntimeError: boom"
    assert pipeline_mod._short_err(RuntimeError("first\nsecond")) == "RuntimeError: first"
    assert pipeline_mod._short_err(RuntimeError("x" * 500), 10) == "RuntimeError: xxxxxxxxxx"
    # ⚠ AND IT MUST BE TOTAL, because it is called from inside the `except` clause of every guard in
    # the module -- _release_device_memory._try, _try_rng_snapshot, _try_rng_restore, _log_memory.
    # If _short_err can raise, all of them can, and the whole best-effort layer is a fiction. An
    # exception whose __str__ raises is the case that would do it.
    class _Nasty(RuntimeError):
        def __str__(self):
            raise ValueError("this exception's __str__ is broken")

    assert pipeline_mod._short_err(_Nasty()) == "_Nasty", (
        "_short_err must never raise -- it is the terminal primitive every other guard calls")

    # And the guard that uses it must survive an exception with no message at all.
    saved = torch.cuda.empty_cache
    try:
        def _blank():
            raise torch.AcceleratorError("")
        torch.cuda.empty_cache = _blank
        _cuda_release_probe(pipeline_mod._release_device_memory)   # must not raise
    finally:
        torch.cuda.empty_cache = saved


def test_log_memory_can_never_kill_a_run(caplog):
    """A DIAGNOSTIC MUST NOT BE ABLE TO END A MULTI-DAY RUN. _log_memory makes four device calls --
    mem_get_info, max_memory_allocated, max_memory_reserved, reset_peak_memory_stats -- and runs on
    the SUCCESS path every _MEM_LOG_EVERY batches, which is exactly the moment after a batch has
    fought its way through all three OOM ladders and the card is at its most degraded. The note is an
    INFORMATION record, like the line it stands in for: the [mem] lines reach the pane plain."""

    class _FakeDevice:
        type = "cuda"

    saved = (torch.cuda.mem_get_info, torch.cuda.max_memory_allocated,
             torch.cuda.reset_peak_memory_stats)
    caplog.clear()
    try:
        def _boom(*a, **k):
            raise torch.AcceleratorError("CUDA error: out of memory")
        torch.cuda.mem_get_info = _boom
        torch.cuda.max_memory_allocated = _boom
        torch.cuda.reset_peak_memory_stats = _boom
        pipeline_mod._log_memory(_FakeDevice(), "training batch 1/5000")
    finally:
        (torch.cuda.mem_get_info, torch.cuda.max_memory_allocated,
         torch.cuda.reset_peak_memory_stats) = saved
    said = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "core.SBI.pipeline"]
    assert len(said) == 1 and said[0][0] == "INFO" and \
        said[0][1].startswith("[mem] training batch 1/5000: memory statistics unavailable ("), (
            f"a failed memory read must degrade to a note, not an exception:\n{said}")


def test_the_batch_retry_survives_a_failing_rng_restore(caplog):
    """THE 2026-08-28 REGRESSION. The retrain reached batch 3990/10000 and died inside the batch-level
    retry added the day before: `rng_restore` -> `torch.cuda.set_rng_state_all` copies each
    generator's state into DEVICE memory, so it is an allocation, and it was unguarded.

    Skipping the restore is safe -- the re-run becomes a different but equally valid iid draw, the
    same licence _rows_with_oom_retry already takes, and the checkpoint still records the ACTUAL
    state at every batch boundary. Dying is not safe. So this asserts the helper reports failure
    rather than raising, and says so -- as a WARNING record, because the operator should know the
    re-run is not bit-identical."""

    class _FakeTC:
        def rng_restore(self, rng, device, chi_gen):
            raise torch.AcceleratorError("CUDA error: out of memory")

        def rng_snapshot(self, device, chi_gen):
            raise torch.AcceleratorError("CUDA error: out of memory")

    def _said():
        return [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "core.SBI.pipeline"]

    caplog.clear()
    ok = pipeline_mod._try_rng_restore(_FakeTC(), {"cpu": b"x"}, torch.device("cpu"), None)
    assert ok is False, "a failed restore must report failure, not raise"
    said = _said()
    assert len(said) == 1 and said[0][0] == "WARNING" and "fresh draw" in said[0][1], \
        f"the fallback must be announced, as a warning:\n{said}"

    caplog.clear()
    snap = pipeline_mod._try_rng_snapshot(_FakeTC(), torch.device("cpu"), None)
    assert snap is None, "a failed snapshot must return None, not raise"
    said = _said()
    assert len(said) == 1 and said[0][0] == "WARNING" and "could not snapshot" in said[0][1], said

    # An empty/None rng is "nothing to restore", not a failure to shout about.
    caplog.clear()
    assert pipeline_mod._try_rng_restore(_FakeTC(), None, torch.device("cpu"), None) is False
    assert _said() == [], "nothing to restore must not be announced as a failure"


def test_the_rng_restore_happens_before_the_release_and_the_wait():
    """ORDER IS THE FIX, not the guard alone.

    The block used to run release -> wait -> restore. The release hands every cached block back to
    the driver; the wait then sleeps up to three minutes on a contended card while the desktop takes
    the memory; and the restore -- which needs only a few KB, but needs them on the device -- was
    left asking for a fresh cudaMalloc at the moment we had the weakest claim on the card.

    Restoring first serves that request from the allocator's own cache: the failed attempt's tensors
    were dropped when the except clause closed, so they are sitting there as free blocks.

    Asserted on PARSED source -- the comments in this region name all three calls, so a raw-text
    check would match the prose rather than the code (the lesson recorded for _local_map)."""
    src = code_only(pipeline_mod.gen_training_data)
    i_restore = src.find("_try_rng_restore(")
    i_release = src.find("_release_device_memory(device)")
    i_wait = src.find("_cancellable_wait(")
    assert i_restore != -1 and i_release != -1 and i_wait != -1, "the recovery block changed shape"
    assert i_restore < i_release, (
        "the RNG restore must happen BEFORE the release, while the allocator still holds the failed "
        "attempt's blocks -- releasing first is what killed the 2026-08-28 run")
    assert i_release < i_wait, (
        "release before the wait: sleeping while holding a cache we are not using starves the "
        "process we are waiting for")


def test_a_failed_snapshot_never_writes_a_stale_restore_point():
    """`batch_k` is bound by the `for` before the snapshot is taken, so a snapshot that fails at the
    top of batch k would leave batch k-1's state in `_pending_rng` while the rescue write records
    `batch_k = k`. A resume would then restart batch k with the streams positioned where k-1 began.

    Recording nothing is correct; recording the wrong thing is not -- but the ROWS must still be
    written either way, because they are hours of simulation and a checkpoint that resumes without
    restoring streams merely draws fresh noise from that point.

    Also pinned: the whole rescue write sits inside a ``cancel_deferred()`` section, so neither of
    its two log calls can raise between the completed batches and the write that commits them.
    Needled on ``rng=_rescue_rng`` rather than on the call's opening, because the CADENCE write two
    screens up is ``_tc.save(_ck_dir, from_batch=_ck_from, batch_k=batch_k + 1`` and would match a
    shorter needle first."""
    src = code_only(pipeline_mod.gen_training_data)
    assert "_pending_rng_at = batch_k" in src, (
        "the snapshot must be paired with the batch index it describes")
    assert "_rescue_rng = _pending_rng if _pending_rng_at == batch_k else None" in src, (
        "the rescue write must validate the snapshot against the batch it is committing")
    # The rows are saved regardless: the guard on the rescue write must NOT require an rng.
    assert "if _ck_dir is not None and batch_k > _ck_from:" in src, (
        "the rescue write must not be conditional on having an RNG snapshot -- that would throw "
        "away the completed batches to avoid an imperfect restore point")
    i_section = src.find("with cancel_deferred():")
    i_guard = src.find("if _ck_dir is not None and batch_k > _ck_from:")
    i_save = src.find("rng=_rescue_rng")
    assert i_section != -1, "the rescue write is no longer inside a cancel_deferred() section"
    assert i_section < i_guard < i_save, (i_section, i_guard, i_save)
    # ...and INSIDE it, not merely after its opening line: the section's own body holds the write and
    # both of the log calls that could otherwise raise ahead of it.
    inside = "\n".join(ast.unparse(n) for n in ast.walk(ast.parse(src)) if isinstance(n, ast.With)
                       and any(ast.unparse(i.context_expr) == "cancel_deferred()" for i in n.items))
    for needle in ("rng=_rescue_rng", "[checkpoint] no valid RNG snapshot", "[checkpoint] stopping"):
        assert needle in inside, f"{needle!r} is outside the rescue block's cancel_deferred() section"


def test_the_vram_ceiling_env_override_wins_and_tolerates_junk():
    """A per-run throttle has to be settable without editing a tracked file, so it is read live from
    the environment on every batch plan (PRISM_MEM_LOG_EVERY, by contrast, is read once at import).
    A typo in an env var must not end a multi-day run."""
    import os as _os
    saved_env = _os.environ.get(pipeline_mod.VRAM_CEILING_ENV)
    saved_cfg = config.SIM_VRAM_CEILING_GIB
    try:
        _os.environ.pop(pipeline_mod.VRAM_CEILING_ENV, None)
        config.SIM_VRAM_CEILING_GIB = 3.0
        assert pipeline_mod.vram_ceiling_gib() == 3.0, "the config constant is the fallback"
        _os.environ[pipeline_mod.VRAM_CEILING_ENV] = "6.5"
        assert pipeline_mod.vram_ceiling_gib() == 6.5, "the env override must win"
        _os.environ[pipeline_mod.VRAM_CEILING_ENV] = "not-a-number"
        assert pipeline_mod.vram_ceiling_gib() == 3.0, "junk must fall back, not raise"
        _os.environ[pipeline_mod.VRAM_CEILING_ENV] = ""
        assert pipeline_mod.vram_ceiling_gib() == 3.0, "empty means unset"
    finally:
        _os.environ.pop(pipeline_mod.VRAM_CEILING_ENV, None)
        if saved_env is not None:
            _os.environ[pipeline_mod.VRAM_CEILING_ENV] = saved_env
        config.SIM_VRAM_CEILING_GIB = saved_cfg


@pytest.mark.parametrize("raw, read", (("inf", None), ("-inf", None), ("+Infinity", None), ("nan", None),
                                       ("NaN", None), ("-nan", None), ("1e999", None), ("1e300", None),
                                       ("1e299", 1e299), ("-1e300", 0.0), ("0", 0.0), ("6.5", 6.5)))
def test_a_ceiling_that_is_no_finite_number_is_passed_over_as_a_word_is(raw, read, monkeypatch, caplog):
    """The variable holds a number when the planner can plan with it: a finite number whose GiB, counted in bytes,
    are finite too, the rule of the window's own field. An infinity, a NaN and a number too large to count in bytes
    are passed over as a word is, with the same warning, and the constant is the ceiling: an infinity was taken as
    the ceiling and the count of bytes raised at the first batch of a run, and a NaN or a negative infinity meant no
    limit without a word, the constant set aside. A number, the largest that can be counted and one that means no
    limit among them, is read as before, with nothing said; the budget never raises."""
    monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", 2.0)
    monkeypatch.setattr(pipeline_mod, "_BUDGET_CAP_ELEMENTS", None)
    monkeypatch.setenv(pipeline_mod.VRAM_CEILING_ENV, raw)
    caplog.clear()
    assert pipeline_mod.vram_ceiling_gib() == (2.0 if read is None else read), raw
    said = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == pipeline_mod.__name__]
    assert said == ([] if read is not None else [("WARNING", f"PRISM_VRAM_CEILING_GIB={raw!r} is not a number; "
                                                             f"ignoring it and using config.SIM_VRAM_CEILING_GIB "
                                                             f"instead")]), said
    budget = pipeline_mod.sim_memory_budget_elements(torch.device("cpu"), torch.float32)
    if read is None:
        assert budget == (2 * 2 ** 30) // 4, (raw, budget)
    assert pipeline_mod.vram_ceiling_from_text(raw) == read


def test_the_planner_budget_survives_an_unreadable_card():
    """Every OOM retry re-enters _max_sim_batch to re-plan, so config.memory_budget_elements' driver
    reads run on a card that is already refusing service. pipeline._free_gib_note guards the
    identical mem_get_info call; this one was bare. Falling back to a small budget is the safe
    direction -- it makes the planner split more, which costs wall-clock and cannot lose data."""
    class _FakeDevice:
        type = "cuda"

    saved = torch.cuda.mem_get_info
    try:
        def _boom(*a, **k):
            raise torch.AcceleratorError("CUDA error: out of memory")
        torch.cuda.mem_get_info = _boom
        got = config.memory_budget_elements(_FakeDevice(), torch.float32)
    finally:
        torch.cuda.mem_get_info = saved
    assert got == (1 * 1024 ** 3) // 4, f"expected the conservative fallback budget, got {got}"


def test_the_retry_does_not_wait_when_THIS_process_holds_the_card():
    """WAITING ONLY HELPS IF SOMEBODY ELSE HOLDS THE MEMORY.

    The batch retry was written for the documented failure -- a card momentarily full of the
    desktop's evictable surfaces -- where pausing is exactly right. It is exactly wrong when we are
    the holder. On 2026-08-28 a run sat at batch 93 repeating "waiting for device memory" while
    holding 15310 MB of a 16303 MB card, every other process on the machine accounting for ~270 MB
    combined. It was waiting for itself, and no delay could ever have satisfied it."""
    class _Dev:
        type = "cuda"

    saved = (torch.cuda.mem_get_info, torch.cuda.memory_reserved)
    try:
        total = 16303 * 2 ** 20
        # The real numbers from the stuck run: we hold 15310 MB, everyone else ~270 MB.
        torch.cuda.mem_get_info = lambda *a, **k: (373 * 2 ** 20, total)
        torch.cuda.memory_reserved = lambda *a, **k: 15310 * 2 ** 20
        assert pipeline_mod._we_are_the_holder(_Dev()) is True, (
            "holding 15310 of 16303 MB must be recognised as us, so the retry stops waiting")

        # And the case the wait WAS designed for: the desktop holds it, we hold almost nothing.
        torch.cuda.memory_reserved = lambda *a, **k: 200 * 2 ** 20
        torch.cuda.mem_get_info = lambda *a, **k: (300 * 2 ** 20, total)
        assert pipeline_mod._we_are_the_holder(_Dev()) is False, (
            "when another process holds the card, waiting is the right response and must happen")

        # Unknowable => fall back to waiting rather than skipping it.
        def _boom(*a, **k):
            raise torch.AcceleratorError("CUDA error: out of memory")
        torch.cuda.mem_get_info = _boom
        assert pipeline_mod._we_are_the_holder(_Dev()) is False
    finally:
        torch.cuda.mem_get_info, torch.cuda.memory_reserved = saved

    # ...and the retry must actually consult it rather than always sleeping.
    src = code_only(pipeline_mod.gen_training_data)
    assert "_we_are_the_holder(device)" in src, "the retry must ask whose memory it is"
    i_hold = src.find("_we_are_the_holder(device)")
    i_wait = src.find("_cancellable_wait(_delay")
    assert i_hold < i_wait, "the check must gate the wait, not follow it"


def test_the_mem_line_is_printed_on_every_oom_and_its_cadence_is_overridable():
    """Peak RESERVED against peak ALLOCATED is what separates 'this geometry is too big' from 'the
    allocator is fragmented and cannot hand the memory back'. A line every 250 batches told us
    nothing about a run that died at batch 93."""
    import os as _os
    src = code_only(pipeline_mod.gen_training_data)
    assert "_log_memory(device, f'after OOM on " in src or "after OOM on" in src, (
        "every OOM must emit a [mem] line -- that is the moment the numbers matter")
    assert isinstance(pipeline_mod._MEM_LOG_EVERY, int) and pipeline_mod._MEM_LOG_EVERY >= 1
    assert "PRISM_MEM_LOG_EVERY" in code_only(pipeline_mod), (
        "the cadence must be overridable for a diagnostic run without editing a tracked file")


@pytest.mark.parametrize("raw, every, warned", (
        (None, 250, False), ("", 250, False), ("  ", 250, False), ("1", 1, False), ("7", 7, False),
        (" 40 ", 40, False), ("x", 250, True), ("0", 250, True), ("-3", 250, True), ("2.5", 250, True),
        ("7.0", 250, True)))
def test_the_memory_line_cadence_is_a_whole_number_of_at_least_one_or_else_the_default(raw, every, warned, caplog):
    """The batches between memory lines, as the variable's text gives them: a whole number of at least 1 counts;
    unset or blank is the default, 250; anything else, a word, 0, a negative or a fraction, is taken as unset and
    said in one warning, never raised. It is read as the simulation pipeline is imported, where a word stopped the
    program loading, and a 0 divided by zero at the second batch."""
    caplog.clear()
    assert pipeline_mod._mem_log_every(raw) == every, raw
    said = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == pipeline_mod.__name__]
    assert said == ([("WARNING", f"PRISM_MEM_LOG_EVERY={raw!r} is not a whole number of at least 1; ignoring it and "
                                 f"writing a memory line every 250 batches")] if warned else []), said


def test_a_memory_line_cadence_that_is_no_whole_number_never_stops_the_import(tmp_path):
    """The cadence is read once, as the simulation pipeline is imported, and a word there stopped the import with a
    bare error. In a process of its own, so that the module this process holds is not imported again: the import goes
    through with the default cadence, and the warning is said on the error stream."""
    import subprocess
    environment = {**os.environ, "PRISM_MEM_LOG_EVERY": "x", "CUDA_VISIBLE_DEVICES": "-1",
                   "KMP_DUPLICATE_LIB_OK": "TRUE", "PRISM_ARTIFACTS": str(tmp_path / "Artifacts")}
    environment.pop("PRISM_VRAM_CEILING_GIB", None)
    child = subprocess.run([sys.executable, "-c", "import core.SBI.pipeline as p; print(p._MEM_LOG_EVERY)"],
                           cwd=Path(__file__).resolve().parents[1], env=environment, capture_output=True, text=True,
                           encoding="utf-8", timeout=300)
    assert child.returncode == 0, child.stderr[-2000:]
    assert child.stdout.splitlines()[-1] == "250", child.stdout[-2000:]
    assert "PRISM_MEM_LOG_EVERY='x' is not a whole number of at least 1" in child.stderr, child.stderr[-2000:]


def test_retry_on_oom_notices_releases_and_honours_the_holder_gate():
    """The reusable recovery helper for NEW call sites (the Fisher, the PPC). Its protocol must
    match the pinned ladders': notice, release, [mem] line, then wait ONLY when somebody else
    holds the card."""
    events = []
    saved = (pipeline_mod._release_device_memory, pipeline_mod._cancellable_wait,
             pipeline_mod._we_are_the_holder, pipeline_mod._log_memory)
    calls = {"n": 0}

    def _fn():
        calls["n"] += 1
        if calls["n"] <= 2:
            raise torch.OutOfMemoryError("CUDA out of memory (stub)")
        return "sentinel"

    try:
        pipeline_mod._release_device_memory = lambda d, **k: events.append("release")
        pipeline_mod._cancellable_wait = lambda s, why: events.append("wait")
        pipeline_mod._log_memory = lambda d, tag: events.append("mem")
        pipeline_mod._we_are_the_holder = lambda d: False
        out = pipeline_mod.retry_on_oom(_fn, what="stub", device=torch.device("cpu"),
                                        attempts=3, delays=(0.0,))
        assert out == "sentinel", "the successful attempt's result must be returned"
        assert events == ["release", "mem", "wait", "release", "mem", "wait"], events
        # When THIS process is the holder, waiting cannot help and must be skipped.
        events.clear(); calls["n"] = 0
        pipeline_mod._we_are_the_holder = lambda d: True
        assert pipeline_mod.retry_on_oom(_fn, what="stub", device=torch.device("cpu"),
                                         attempts=3, delays=(0.0,)) == "sentinel"
        assert "wait" not in events, "the holder gate must skip the wait"
    finally:
        (pipeline_mod._release_device_memory, pipeline_mod._cancellable_wait,
         pipeline_mod._we_are_the_holder, pipeline_mod._log_memory) = saved


def test_retry_on_oom_reraises_non_oom_and_exhaustion_and_lets_cancel_through():
    """Narrow like the ladders: a real bug re-raises immediately with no recovery theatre, an
    exhausted retry re-raises the last OOM, and a BaseException (a GUI cancel) sails through."""
    saved = (pipeline_mod._release_device_memory, pipeline_mod._cancellable_wait,
             pipeline_mod._we_are_the_holder, pipeline_mod._log_memory)
    released = []
    try:
        pipeline_mod._release_device_memory = lambda d, **k: released.append(1)
        pipeline_mod._cancellable_wait = lambda s, why: None
        pipeline_mod._log_memory = lambda d, tag: None
        pipeline_mod._we_are_the_holder = lambda d: True

        def _bug():
            raise RuntimeError("shape mismatch (stub)")
        try:
            pipeline_mod.retry_on_oom(_bug, what="stub", device=torch.device("cpu"), attempts=3)
            raise AssertionError("a non-OOM RuntimeError must re-raise")
        except RuntimeError as e:
            assert "shape mismatch" in str(e)
        assert not released, "a non-OOM failure must not trigger recovery"

        def _always_oom():
            raise torch.OutOfMemoryError("CUDA out of memory (stub)")
        try:
            pipeline_mod.retry_on_oom(_always_oom, what="stub", device=torch.device("cpu"),
                                      attempts=1, delays=(0.0,))
            raise AssertionError("an exhausted retry must re-raise the OOM")
        except torch.OutOfMemoryError:
            pass

        class _Cancel(BaseException):
            pass

        def _cancelled():
            raise _Cancel()
        try:
            pipeline_mod.retry_on_oom(_cancelled, what="stub", device=torch.device("cpu"), attempts=3)
            raise AssertionError("a BaseException must pass straight through")
        except _Cancel:
            pass

        # And the message-substring escape hatch: retryable only when named by the caller.
        calls = {"n": 0}

        def _unknown():
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("CUDA error: cudaErrorUnknown (stub)")
            return "ok"
        assert pipeline_mod.retry_on_oom(_unknown, what="stub", device=torch.device("cpu"),
                                         attempts=2, delays=(0.0,),
                                         extra_retryable=("cudaErrorUnknown",)) == "ok"
    finally:
        (pipeline_mod._release_device_memory, pipeline_mod._cancellable_wait,
         pipeline_mod._we_are_the_holder, pipeline_mod._log_memory) = saved


def test_the_fisher_wraps_each_operating_point_and_skips_on_exhausted_oom():
    """The rotation died outright on a cudaErrorUnknown from a starved card (2026-08-28) because
    its loop had no ladder. Each operating point must now ride retry_on_oom -- with
    cudaErrorUnknown retryable there and only there -- and an exhausted point must be SKIPPED
    (the all-points-failed raise still stops an empty rotation)."""
    from core.SBI import decorrelate as _dec
    src = code_only(_dec.build_latent_fisher_rotation)
    assert "retry_on_oom" in src, "the Fisher loop must ride the recovery helper"
    assert "cudaErrorUnknown" in src, "the error that actually killed a rotation must be retryable here"
    i_retry = src.find("retry_on_oom")
    i_skip = src.find("skipping it")
    assert 0 <= i_retry < i_skip, "the exhausted-retry skip must follow the wrapped call"


# ── core/SBI and the solver speak through logging ────────────────────────────────────────────────
def test_every_sbi_message_is_a_record_at_its_level_and_nothing_prints():
    """Standard logging for core/SBI and the solver. The in-stage prints of pipeline, decorrelate,
    truncate, summaries, Priors/prior and Solvers/sdeint are logging calls on each module's own
    ``log = logging.getLogger(__name__)``, each at its own level -- pinned here AS a table, one row
    per call, so a call added without a row, a row whose call went, or a level changed in passing
    fails by name.

    Severity used to come from the STREAM: every stderr print wore the window's warning triangle (the
    [mem] statistics line and the 5-s wait line among them) and every stdout print went plain (the
    near-miss account of sibling caches among them). A record carries its own level to the window's
    pane, to the tool's stdout/stderr split and into the artifact's log.txt alike.

    Parsed, not grepped: each row matches a call's STATIC template -- an f-string's literal parts,
    "{}" for each field, "{name}" for a bare variable -- so a comment or docstring that quotes a
    message cannot satisfy it. Also pinned: no print() call is left in the six modules, and the one
    message that named a window control ("the VRAM ceiling on the Config tab") names the core's own
    settings instead: a core message names no box or tab."""
    import logging

    from core.SBI import decorrelate, summaries, truncate
    from core.SBI.Priors import prior as prior_mod
    from tests._fixtures import code_only

    table = {
        pipeline_mod: (
            ("{line}", "INFO"),                                   # _log_memory's [mem] line
            ("failed during recovery and was ignored", "WARNING"),
            (" -- {}s remaining", "INFO"),                        # _cancellable_wait
            ("could not snapshot the RNG", "WARNING"),
            ("could not restore the RNG before re-running", "WARNING"),
            ("is not a whole number of at least 1", "WARNING"),       # the memory lines' cadence, at import
            ("is not a number; ignoring it", "WARNING"),
            ("config.SIM_VRAM_CEILING_GIB is not a number; treating the ceiling as off", "WARNING"),
            ("OOM at simulation batch", "WARNING"),
            ("OUTSIDE the simulator retry", "WARNING"),
            ("hit a device error", "WARNING"),
            ("anything -- retrying {} immediately.", "WARNING"),
            ("[checkpoint] resuming at batch", "INFO"),
            ("{note}", "WARNING"),                                # describe_siblings' near-miss account
            ("[checkpoint] writing to", "INFO"),
            ("[checkpoint] moved", "INFO"),                       # uncommitted shards set aside
            ("[checkpoint] state.pt could not be read", "WARNING"),   # ...or left, after a fallback read
            ("batch FAILED after both halving retries", "ERROR"),
            ("restart the run (it resumes from its checkpoint)", "WARNING"),
            ("new pathological trajectorie(s)", "WARNING"),
            ("[checkpoint] deferring the write at batch", "WARNING"),
            ("[checkpoint] no valid RNG snapshot for batch", "WARNING"),
            ("[checkpoint] stopping: saving", "INFO"),
            ("[checkpoint] could not save on the way out", "ERROR"),
            ("[patho] run total:", "INFO"),
            ("{masked_line}", "INFO"),                            # the masked-probe run total
            ("[tsnpe] post-override containment:", "INFO"),
            ("[checkpoint] complete:", "INFO"),
        ),
        decorrelate: (
            ("failed on device memory after retries", "WARNING"),
            ("gave non-finite features; skipping", "WARNING"),
            ("[fisher] averaged simulation Fisher over", "INFO"),
        ),
        truncate: (
            ("NOT truncated:", "WARNING"),
            ("directions are eligible for truncation.", "WARNING"),
            ("[tsnpe] fraction of the t_scale axis inside the truncated subspace:", "INFO"),
        ),
        summaries: (("[winsor] clipped", "INFO"),),
        prior_mod: (
            ("falling back to the CPU.", "WARNING"),
            ("No clusters found. Defaulting to 1 cluster", "WARNING"),
            ("clusters (in latent space)", "INFO"),
            ("[prior] stability sweep:", "INFO"),
            ("[prior] fill:", "INFO"),
        ),
        _sdeint_mod: (("[solver] CUDA graph capture unavailable", "WARNING"),),
    }
    assert sum(len(rows) for rows in table.values()) == 41

    def _template(node) -> str:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.JoinedStr):
            return "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
        if isinstance(node, ast.Name):
            return "{" + node.id + "}"
        return "{?}"

    templates = {}
    for mod, rows in table.items():
        assert isinstance(getattr(mod, "log", None), logging.Logger), \
            f"{mod.__name__} has no module logger `log`"
        assert mod.log.name == mod.__name__, (mod.log.name, mod.__name__)
        assert mod.log.getEffectiveLevel() == logging.INFO, (
            f"{mod.__name__}'s information records would be dropped at the logger: the ``core`` "
            f"level is set once, by core/runs.py at import")
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        prints = sorted(n.lineno for n in ast.walk(tree)
                        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print")
        assert prints == [], f"{mod.__name__} still prints at lines {prints}"
        calls = [(n.func.attr.upper(), _template(n.args[0]) if n.args else "")
                 for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and isinstance(n.func.value, ast.Name) and n.func.value.id == "log"]
        assert len(calls) == len(rows), f"{mod.__name__}: {len(calls)} log calls for {len(rows)} rows: {calls}"
        for _level, text in calls:
            owners = [needle for needle, _ in rows if needle in text]
            assert len(owners) == 1, f"{mod.__name__}: the call {text!r} matches the rows {owners}"
        for needle, level in rows:
            levels = sorted({lv for lv, text in calls if needle in text})
            assert levels == [level], f"{mod.__name__}: {needle!r} is logged at {levels}; the table says {level}"
        templates[mod] = [text for _, text in calls]

    holder = [t for t in templates[pipeline_mod] if "restart the run" in t]
    assert len(holder) == 1 and "config.SIM_VRAM_CEILING_GIB" in holder[0], holder
    assert "Config tab" not in code_only(pipeline_mod), "a pipeline message names a window control"


def test_nothing_prints_or_logs_inside_a_checkpoint_commit():
    """training_checkpoint's module docstring: never print or log between steps 1 and 3 of a
    checkpoint save. Under the window every print passes _SignalStream.write and every ``core``
    record passes _PumpLogHandler.emit; both call CancelToken.check(), so a helpful
    ``log.info("[checkpoint] committed ...")`` inside the commit would let a Cancel raise
    WorkerCancelled between the shard fsync and the state replace. No suite runs a GUI cancel at that
    moment, so the rule is pinned here, on the code: no print, no ``log.*``/``logging.*`` call and no
    ``sys.stdout``/``sys.stderr`` write in the commit's functions or the atomic helpers they call.
    Parsed (code_only), so a docstring that quotes the rule cannot trip it. Walked from the commit's two
    entries through every function of the program's own they call by name, a name a function imports
    inside itself among them, so that a helper the commit gains and calls so is read too; a call through a
    module's name and a method are not followed."""
    from core.SBI import training_checkpoint as tc
    from tests._fixtures import calls_that_speak, run_by

    # Every function of the program's own the commit's two entries call by name, and the ones those call
    # in turn. The ones named below must be among them, so that a helper renamed away fails here instead
    # of leaving its code unread; the atomic writer's rename and clean-up live in helpers of their own, and
    # the store's manifest writer is imported inside the manifest's refresh.
    saved = run_by(tc.save)
    commit = saved + [fn for fn in run_by(tc.mark_complete) if fn not in saved]
    reached = {f"{fn.__module__}.{fn.__name__}" for fn in commit}
    named = {f"core.SBI.training_checkpoint.{name}" for name in ("save", "mark_complete", "_refresh_manifest",
                                                                  "_shard", "peek", "read_header")}
    named |= {f"core.Helpers.file_manager.{name}" for name in ("atomic_torch_save", "_atomic_write",
                                                                "_replace_retrying", "_discard")}
    named |= {f"core.artifacts.store.{name}" for name in ("write_simulation_manifest", "_write_manifest")}
    assert named <= reached, f"the walk from the commit no longer reaches {sorted(named - reached)}"
    for fn in commit:
        said = calls_that_speak(code_only(fn))
        assert said == [], f"{fn.__module__}.{fn.__name__} speaks inside a checkpoint commit: {said}"
    # non-vacuous: the scan does see each kind of call it should flag
    assert len(calls_that_speak("def f():\n    log.info('x')\n    print('y')\n    sys.stderr.write('z')\n")) == 3


def test_the_sbi_records_carry_their_levels_at_run_time(monkeypatch, caplog):
    """A sample per level, RUN rather than parsed (the test above parses every call): the winsor
    census at information, the two VRAM-ceiling notices the planner gives on junk at warning, and the
    one error a CPU box can reach for real -- the batch-level retry after both halving ladders, driven
    through gen_training_data with _rows_with_oom_retry failing once and the wait stubbed. The run
    completes; the failed attempt is an ERROR record, the run total an INFO one.

    No caplog.set_level: the ``core`` logger is at INFO by import (core/runs.py), and a sample that
    only passed with the fixture's help would hide a window and a log.txt that drop every information
    record. The learned budget cap the stubbed OOM teaches is put back by monkeypatch, so no later
    test plans against it."""
    from core.SBI import summaries

    def _said(name):
        return [(r.levelname, r.getMessage()) for r in caplog.records if r.name == name]

    # information: the winsor census, once per training round
    torch.manual_seed(5)
    data = torch.randn(5000, 6)
    data[0, 0] = 1e29
    caplog.clear()
    pipeline_mod.winsorize_summary_block(data, 6)
    said = _said(summaries.__name__)
    assert len(said) == 1 and said[0][0] == "INFO" and said[0][1].startswith("[winsor] clipped "), said

    # warning: junk in the live VRAM ceiling, from either source, is announced and survived
    caplog.clear()
    monkeypatch.setenv(pipeline_mod.VRAM_CEILING_ENV, "not-a-number")
    pipeline_mod.vram_ceiling_gib()
    monkeypatch.delenv(pipeline_mod.VRAM_CEILING_ENV)
    monkeypatch.setattr(config, "SIM_VRAM_CEILING_GIB", "not-a-number")
    assert pipeline_mod.vram_ceiling_gib() == 0.0, "a junk config ceiling reads as off"
    said = _said(pipeline_mod.__name__)
    assert [lv for lv, _ in said] == ["WARNING", "WARNING"], said
    assert "'not-a-number' is not a number; ignoring it" in said[0][1], said
    assert said[1][1] == "config.SIM_VRAM_CEILING_GIB is not a number; treating the ceiling as off", said
    monkeypatch.undo()

    # error: the whole-batch retry, on the CPU, through the real loop
    monkeypatch.setattr(pipeline_mod, "_BUDGET_CAP_ELEMENTS", pipeline_mod._BUDGET_CAP_ELEMENTS)
    monkeypatch.setattr(pipeline_mod, "_budget_clean_runs", pipeline_mod._budget_clean_runs)
    real_rows, calls, waits = pipeline_mod._rows_with_oom_retry, [], []

    def _oom_once(fn, lo, hi, **kw):
        calls.append((lo, hi))
        if len(calls) == 1:
            raise torch.OutOfMemoryError("CUDA out of memory (stub)")
        return real_rows(fn, lo, hi, **kw)

    monkeypatch.setattr(pipeline_mod, "_rows_with_oom_retry", _oom_once)
    monkeypatch.setattr(pipeline_mod, "_cancellable_wait", lambda seconds, why: waits.append(why))
    monkeypatch.setattr(pipeline_mod, "_we_are_the_holder", lambda device: False)
    caplog.clear()
    x, _th = _gen_td("spontaneous", seed=0, n_runs=1, run_size=2)
    assert x.shape[0] == 2 and len(calls) == 2 and len(waits) == 1, (tuple(x.shape), calls, waits)
    said = _said(pipeline_mod.__name__)
    failed = [(lv, m) for lv, m in said if "batch FAILED after both halving retries" in m]
    assert len(failed) == 1 and failed[0][0] == "ERROR", said
    assert failed[0][1].startswith("training batch 1/1 [") and \
        "Original: OutOfMemoryError: CUDA out of memory (stub)" in failed[0][1], failed
    assert any(lv == "INFO" and m.startswith("[patho] run total: ") for lv, m in said), said


def test_the_mem_and_wait_lines_reach_the_window_plain_and_the_wait_still_checks_cancel(monkeypatch):
    """The [mem] lines reach the pane plain, and so do the wait lines, checked offscreen. Both lines
    were stderr prints, and stderr is the window's WARNING stream, so a healthy multi-day run wore a
    triangle on every [mem] statistics line and on every 5-s wait line. As information records they
    land plain, through the window's logging handler.

    The wait line has a second duty: _cancellable_wait LOGS between its 1-s slices precisely so the
    stop button has a checkpoint during a multi-minute pause, and a handler that did not check the
    token would have removed that checkpoint without a single test noticing. The window's handler
    checks the token before it sinks the record, as the stream's write() did -- pinned by requesting
    a cancel and asking for an eight-second wait: the raise must come after the first slice, not
    after eight.

    No caplog here and no caplog.set_level: the ``core`` logger is at INFO by import."""
    import time as _time

    from core.gui.streams import CancelToken, WorkerCancelled, redirect_streams
    from core.gui.worker import WorkerSignals
    from tests._fixtures import pump, qt_app

    class _FakeDevice:
        type = "cuda"

    app = qt_app()
    signals = WorkerSignals()
    lines = []
    # the RAW payload: the assertions below unpack (text, level), log_batch's own order, not
    # PaneCapture's (level, text)
    signals.log_batch.connect(lambda batch: lines.extend(batch))
    signals.rows.connect(lambda _s: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (3 * 2 ** 30, 16 * 2 ** 30))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 2 ** 30)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *a, **k: 2 * 2 ** 30)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    why = "waiting for device memory before re-running this batch"

    with redirect_streams(signals):
        pipeline_mod._log_memory(_FakeDevice(), "training batch 1/5000")
        pipeline_mod._cancellable_wait(0.2, why)
    pump(app)
    mem = [(t, lv) for t, lv in lines
           if t.startswith("[mem] training batch 1/5000: peak allocated 1.00 GiB, peak reserved 2.00 GiB, "
                           "3.00/16.00 GiB reported free")]
    wait = [(t, lv) for t, lv in lines if t.endswith(f"{why} -- 0s remaining")]
    assert len(mem) == 1 and mem[0][1] == "info", lines
    assert len(wait) == 1 and wait[0][1] == "info", lines

    token = CancelToken()
    t0 = _time.monotonic()
    with redirect_streams(signals, token):
        token.requested.set()
        with pytest.raises(WorkerCancelled):
            pipeline_mod._cancellable_wait(8.0, why)
    elapsed = _time.monotonic() - t0
    pump(app)
    assert token.fired and elapsed < 4.0, f"the wait line stopped being a cancel checkpoint ({elapsed:.1f}s)"


def _toy_training(tmp_path, monkeypatch):
    """The cheapest REAL train_nn: gen_training_data is replaced by 64 rows of a 2-parameter toy
    (train.py calls it through the pipeline module object, so the monkeypatch takes effect), and
    everything from the trainer's construction through sbi's fit loop runs for real, with the working
    directory at tmp_path. Returns ``run(**kwargs)``, which trains once. About a second on the CPU."""
    from sbi.utils import BoxUniform

    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    prior = BoxUniform(torch.zeros(2), torch.ones(2))

    import weakref
    generated = []

    def fake_gen(*args, **kwargs):
        theta = prior.sample((64,))
        x = torch.cat([theta, theta.sum(1, keepdim=True)], 1) + 0.05 * torch.randn(64, 3)
        generated.append(weakref.ref(x))
        return x, theta

    monkeypatch.setattr(pipeline_mod, "gen_training_data", fake_gen)
    plan = pipeline_mod.TrainingPlan(model="toy", prior=prior, t=torch.zeros(1), run_size=64, num_runs=1,
                                     steady_idx=0, dt_nd_min=1.0, dt_exp=1.0, t_min_exp=1.0,
                                     t_max_exp=1.0, t_scale_bounds=(1.0, 1.0), dtype=torch.float32,
                                     device=torch.device("cpu"))
    knobs = dict(hidden_features=8, num_transforms=1, stop_after_epochs=1, max_num_epochs=1, batch_size=16)

    def run(embedding=None, **kwargs):
        net = torch.nn.Identity() if embedding is None else embedding
        return pipeline_mod.train_nn(plan, "nsf", prior, net, None, 2, {}, {}, **knobs, **kwargs)
    run.generated = generated
    return run


def test_training_creates_no_sbi_logs_directory(tmp_path, monkeypatch):
    """Unless it is handed a tracker, sbi's trainer builds a TensorBoard writer under
    <cwd>/sbi-logs/NPE_C/<timestamp>/ the moment the trainer is constructed. That is one directory per
    training, left in whatever directory the process started from: 1359 of them had piled up at the
    repo root before this was stopped (1360 directories with NPE_C), none ever read. The curves
    PRISM keeps are the ones train_nn returns in its diagnostics, which build_posterior writes into
    the posterior artifact (loss.npz and the "Training loss" figure). train_nn hands sbi
    core.SBI.train._NoTracker, which discards them.

    sbi 0.26 takes a ``tracker``; its older ``summary_writer`` argument still works but warns on every
    construction, so no warning naming it may appear. The second call passes a recording tracker: it
    shows the argument is forwarded and that sbi really reports its curves through
    ``log_metric(name, value, step)`` and ``flush()``, so the absence after the first call is not
    vacuous."""
    from sbi.inference import DirectPosterior

    run = _toy_training(tmp_path, monkeypatch)
    logs = tmp_path / "sbi-logs"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        post = run()
    assert isinstance(post, DirectPosterior), type(post)
    assert not logs.exists(), f"train_nn created {logs}: {sorted(p.name for p in logs.iterdir())}"
    said = [str(w.message) for w in caught if "summary_writer" in str(w.message)]
    assert not said, f"train_nn still hands sbi the deprecated summary_writer: {said}"

    class Recording:
        log_dir = None

        def __init__(self):
            self.names, self.flushed = [], 0

        def log_metric(self, name, value, step=None):
            self.names.append(name)

        def log_metrics(self, metrics, step=None):
            self.names.extend(metrics)

        def log_params(self, params):
            pass

        def add_figure(self, name, figure, step=None):
            pass

        def flush(self):
            self.flushed += 1

    tracker = Recording()
    run(tracker=tracker)
    assert {"training_loss", "validation_loss", "epochs_trained"} <= set(tracker.names), tracker.names
    assert tracker.flushed >= 1, "sbi's _summarize ends with flush(); the recorder must have seen it"
    assert not logs.exists(), f"an explicit tracker must be used instead of sbi's default: {logs}"


def test_a_non_finite_loss_during_the_fit_is_a_failure_not_a_refusal(tmp_path, monkeypatch):
    """sbi 0.26 reports a non-finite training loss as a ValueError ("NPE loss"). The command-line tool
    reads a ValueError as a refusal made before anything was spent and prints one 'refused:' line, but
    this one arrives after the whole generation and part of the fit. train_nn re-raises any error from
    the fit as a RuntimeError, which the tool reports as a failure with its traceback."""
    from sbi.inference import SNPE

    run = _toy_training(tmp_path, monkeypatch)

    def blow_up(self, *args, **kwargs):
        raise ValueError("NPE loss")

    monkeypatch.setattr(SNPE, "train", blow_up)
    with pytest.raises(RuntimeError, match="the flow's fit failed") as err:
        run()
    assert isinstance(err.value.__cause__, ValueError), repr(err.value.__cause__)


def _crash_batch_3_with_a_cancel_pending(monkeypatch, crash):
    """Run a checkpointed chi generation that crashes in batch 3 with a cancel REQUESTED AND NOT YET
    FIRED, and assert what every such crash owes: the ORIGINAL exception escapes, the latch is never
    consumed, the rescue write commits batch 2, and the cancel is deferred rather than discarded --
    the first record afterwards still raises it. Returns the lines the window's handler carried, as
    ``(text, level)``, for the caller's own assertions.

    ``crash(token)`` runs at the first ``gen_stats`` call of batch 3 and must raise ``_KillRun``.

    Driven through the window's THIRD channel rather than a stream swap: ``_PumpLogHandler`` is the
    handler the window puts on the ``core`` logger for a run, and it checks the same token the streams
    do, so installing it alone makes the pipeline's records the ONLY cancel checkpoint in the process
    -- which is what makes this deterministic. ``sys.stdout``/``sys.stderr`` are untouched, so no tqdm
    teardown write can consume the latch on the way out; the assertion on ``token.fired`` is what
    keeps that true, and a future seam change fails loudly instead of quietly measuring nothing.

    Cadence 2 over 4 batches: [0,2) is committed at the end of batch 1, batch 2 completes uncommitted,
    and batch 3 crashes -- so the rescue write owes exactly batch 2 and ``batches_done`` must be 3.
    """
    import logging
    import tempfile

    from core.gui.streams import CancelToken, WorkerCancelled, _PumpLogHandler
    from core.SBI import training_checkpoint as tc

    tmp = Path(tempfile.mkdtemp()) / "rescue"
    token = CancelToken()
    token.arm()                                # redirect_streams does this on the worker thread

    class _FakePump:
        def __init__(self):
            self.logs = []

        def sink(self, kind, payload):
            self.logs.append(payload)

    fake = _FakePump()
    handler = _PumpLogHandler(fake, token)
    core_logger = logging.getLogger("core")
    real = pipeline_mod.gen_stats
    seen = {"n": -1, "last": None}

    def _crash_in_batch_3(x_spont, *a, **k):
        if seen["last"] is not pipeline_mod._BATCH_TAG:
            seen["last"] = pipeline_mod._BATCH_TAG
            seen["n"] += 1
        if seen["n"] >= 3:
            crash(token)
            raise AssertionError("crash() must raise _KillRun")
        return real(x_spont, *a, **k)

    monkeypatch.setattr(pipeline_mod, "gen_stats", _crash_in_batch_3)
    core_logger.addHandler(handler)
    try:
        with pytest.raises(_KillRun):
            _gen_td("chi", seed=11, n_runs=4, run_size=2, checkpoint=_ck(tmp, resume="never"))

        assert token.requested.is_set() and token.fired is False, (
            "a cancel checkpoint fired on the way out -- the crash was replaced by a cancel, or "
            "something else consumed the latch and this test is measuring nothing")
        st = tc.peek(tmp)
        assert st and st["batches_done"] == 3, (
            f"the rescue write did not run: {st}. The cadence write covered [0,2); batch 2 completed "
            f"and must be committed on the way out even with a cancel requested")
        assert any("[checkpoint] stopping: saving 1 completed batches" in text
                   for text, _level in fake.logs), fake.logs

        # DEFERRED, never discarded: the first record in normal flow still raises.
        with pytest.raises(WorkerCancelled):
            logging.getLogger("core.probe").info("the first record after the rescue write")
        assert token.fired is True
        return list(fake.logs)
    finally:
        core_logger.removeHandler(handler)


def test_a_crash_with_a_cancel_pending_still_saves_the_rows_and_raises_the_original(monkeypatch):
    """THE collision no gate can provoke. The run crashes with the cancel token REQUESTED AND NOT YET
    FIRED -- a stop asked for in the moment before the failure -- and the rescue block's own
    announcement is then the next cancel checkpoint. Before the repair that announcement raised
    WorkerCancelled from inside the ``except BaseException`` handler: ``_tc.save`` was skipped, the
    re-raise at the end of the block was never reached, and every batch since the last cadence write
    was lost while the window reported a clean cancellation.

    Both halves of the repair are pinned here: the rows are committed, AND the original exception is
    what escapes. The second half is what lets the window report the crash through its ordinary crash
    path (tests/test_worker_dispatch.py::test_a_cancel_never_reports_a_failure_as_a_clean_stop, leg
    (a)). Two rules now cover the block, deliberately: its explicit ``cancel_deferred()`` section (pinned
    in source by test_a_failed_snapshot_never_writes_a_stale_restore_point) and the raise-time
    deferral, since the block is an ``except`` clause and a checkpoint reached while an exception is
    being handled does not fire."""
    def crash(token):
        token.requested.set()                  # a stop asked for; the latch has NOT fired
        raise _KillRun("the batch failed")

    _crash_batch_3_with_a_cancel_pending(monkeypatch, crash)


def test_a_crash_unwinding_through_a_finally_that_speaks_still_saves_and_raises_the_original(monkeypatch):
    """THE RACE THE REPAIR'S FIRST DESIGN CALLED RESIDUAL, and it is not rare.
    ``sdeint.euler_compiled`` wraps the graphed CUDA solver -- the likeliest place for a GPU run to
    crash -- in ``try ... finally: bar.close()``, and the bar's closing write is a cancel checkpoint
    reached while the crash unwinds. With a cancel requested and not yet fired, that checkpoint used to
    raise: WorkerCancelled REPLACED the crash (chained to it as ``__context__``), the rescue block saved
    the rows and re-raised the cancel, and the window called a run that had crashed a stopped one,
    with the crash only in the log pane.

    The raise-time deferral (``core.runs.cancel_is_deferred``: no checkpoint fires while this thread is
    handling an exception) keeps the crash the crash: the ``finally``'s record is carried, the ORIGINAL
    exception reaches the rescue block, the rows are committed, the original escapes -- and the cancel
    is still taken at the first record in normal flow. The shape is the solver's: a record in a
    ``finally`` the crash passes through, inside the batch."""
    import logging

    def crash(token):
        token.requested.set()
        try:
            raise _KillRun("the graphed solver failed")
        finally:
            logging.getLogger("core.Solvers.sdeint").info("closing the solver's bar")

    said = _crash_batch_3_with_a_cancel_pending(monkeypatch, crash)
    assert ("closing the solver's bar", "info") in said, said
