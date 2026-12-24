"""Any typed model, at the frames its own experiment records: what a run reads of the model and of the experiment in
place of the hair bundle's numbers.

WHAT THESE LOCK DOWN.
    * the frame interval of the experiment in use reaches the configuration, the prior's screen and every record, as the
      training on that experiment reads it; with no experiment it is 1 ms, and the hair bundle's configuration is what it
      always was, number for number; a time scale too long to simulate is told at the interval it is too long for;
    * a prior says the interval it was screened at, one made before it said any is read as screened at 1 ms, and a run
      at another interval says so with both;
    * the screen of a prior keeps a candidate only when every variable of it stays finite, over the whole length asked for
      however slow the model, and keeps of the hair bundle what it always kept, along the same times bit for bit, made
      without the configuration's whole grid;
    * a temperature is what the model declares, an input in kelvin of a scale worked out from it, whatever its name;
    * the predictive check's reference tone keeps under the highest frequency the frames can show, a table of bench
      recordings takes a frame interval typed to six digits, a model never driven has no drive among the parts of its
      input, and a step coarse for the model is said.

The models are typed here, small, and saved in a folder of each test's own; the hair bundle's is the suites' own.
"""
import json
import math
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import cli, config, experiments, registry
from core.artifacts import ArtifactStore
from core.artifacts import manifest as mf
from core.Helpers import model_store
from core.refusals import Refusal
from core.rng import seeded
from core.SBI import (derived, frame_steps, local_map, set_average, set_calibration, set_checks, set_inference,
                      set_pass_rule, set_predictive, set_prior, set_records, set_report, set_rounds, set_training)
from core.SBI.Priors import user_prior
from core.sim_config import SimConfig
from core.Solvers import cpu_kernel
from tests._fixtures import TYPED_MODEL, _prior_artifact, models_of_your_own

_UNITS = ("nm", "ms", "pN")
_CPU = torch.device("cpu")


# ── small models, typed here ─────────────────────────────────────────────────────────────────────────────────────────
def _variable(name: str, drift: str, noise: str = "0", start: float = 1.0) -> dict:
    return {"name": name, "drift": drift, "D": noise, "init": start}


def _parameter(value: float, lo: float, hi: float) -> dict:
    return {"value": value, "lo": lo, "hi": hi, "box": "linear"}


def _scale(value: float, lo: float, hi: float, unit: str) -> dict:
    return {"value": value, "lo": lo, "hi": hi, "unit": unit}


def _doc(name: str, variables=None, *, params=None, time=(10.0, 5.0, 20.0), scales=None, **parts) -> dict:
    """A model as its file holds it: one variable that decays at the rate k, unless ``variables`` and ``params`` give
    others; its time scale ``time``, a value and two limits in ms."""
    return {"schema_version": 5, "name": name,
            "variables": variables or [_variable("x", "-k*x", "d")],
            "params": params or {"k": _parameter(1.0, 0.5, 2.0), "d": _parameter(0.1, 0.01, 1.0)},
            "rescale": {"x_scale": _scale(10.0, 1.0, 100.0, "nm"), "t_scale": _scale(*time, "ms"), **(scales or {})},
            **parts}


@contextmanager
def _typed(root, doc: dict, units=_UNITS):
    """The model of ``doc`` saved in a folder of its own under ``root``, where every model's folder is found for the
    block, and registered from its file; gives the registry's entry of it."""
    held, before = config.MODELS_PATH, set(registry.user_model_names())
    config.MODELS_PATH = root
    try:
        model_store.save_user_model(doc, units=units)
        registry.load_user_models()
        assert doc["name"] in registry.user_model_names(), registry.load_errors
        yield registry.get(doc["name"])
    finally:
        config.MODELS_PATH = held
        for name in set(registry.user_model_names()) - before:
            registry.unregister(name)


def _config(name: str, bounds=None, *, device: str = "cpu", units=None, **given) -> SimConfig:
    """The configuration of the registered model ``name`` over its bounds file ``bounds`` (the one a save writes when
    None), as the front ends build one."""
    spec = registry.get(name)
    hw = config.DeviceConfig(device=torch.device(device), dtype=torch.float32, batch_size=8)
    return cli.make_sim_config(name, list(spec.labels), registry.state_dep_drift(name),
                               str(bounds or config.bounds_folder(name) / "default.json"), units_override=units, hw=hw,
                               **given)


def _experiment(name: str, frame_interval: float, *, first: str = "x"):
    """The default experiment of the model ``name``, recorded a frame every ``frame_interval`` seconds."""
    return replace(experiments.default_experiment(name, first), frame_interval=frame_interval)


@pytest.fixture(scope="module")
def hair():
    """Every model of one's own registered from its file, the suites' hair bundle among them, for the module."""
    with models_of_your_own():
        yield registry.get(TYPED_MODEL)


# ── the frame interval ───────────────────────────────────────────────────────────────────────────────────────────────
def test_a_configuration_takes_the_experiments_frame_interval(tmp_path):
    """Ten milliseconds a frame are 10 of a model whose time is in ms, and its fine step and settling are those a
    training on that experiment reads; a time scale up to 5 s, which 1 ms a frame could not settle, settles there."""
    with _typed(tmp_path, _doc("ANYSLOW", time=(2500.0, 1000.0, 5000.0))):
        cfg = _config("ANYSLOW", frame_interval=0.01)
        assert cfg.dt_exp == 10.0 and cfg.dt_nd_min == 10.0 / 5000.0
        assert cfg.steady_idx == 50_000
        assert set_training._clock_of(cfg, _experiment("ANYSLOW", 0.01)) == (cfg.dt_exp, cfg.dt_nd_min, cfg.steady_idx)
        assert (cfg.t_min_exp, cfg.t_max_exp) == (1000.0, 60_000.0), "the recordings' lengths are no frame's"
        block = mf.config_from_cfg(cfg)
        assert (block["dt_exp"], block["dt_nd_min"], block["steady_idx"]) == (10.0, 0.002, 50_000)


@pytest.mark.parametrize("time_unit, frame", [("s", 0.01), ("us", 0.01), ("ms", 1.0 / 2400.0), ("min", 1.0 / 2400.0)])
def test_the_frame_in_any_unit_of_time_is_the_trainings(tmp_path, time_unit, frame):
    """The configuration's clock is the training's to the last bit in whatever unit of time the model counts, the
    prior's screen steps at the box's own step, and the interval is told back in seconds."""
    with _typed(tmp_path, _doc("ANYCLOCK"), units=("nm", time_unit, "pN")):
        cfg = _config("ANYCLOCK", frame_interval=frame)
        assert set_training._clock_of(cfg, _experiment("ANYCLOCK", frame)) == (cfg.dt_exp, cfg.dt_nd_min, cfg.steady_idx)
        assert cfg.frame_interval == pytest.approx(frame, rel=1e-12)


def test_the_hair_bundles_configuration_is_what_it_was(hair):
    """The hair bundle records a frame a millisecond, so every number of its configuration, given that interval or none,
    is what it was before a configuration took any."""
    for bounds in ("master.txt", "master_spont.txt", "master_tier1.txt"):
        path = config.bounds_folder(TYPED_MODEL) / bounds
        none, given = _config(TYPED_MODEL, path), _config(TYPED_MODEL, path, frame_interval=0.001)
        for cfg in (none, given):
            assert (cfg.dt_exp, cfg.dt_nd_min, cfg.steady_idx, cfg.t_nd_max) == (1.0, 0.025, 4000, 60_000.0), bounds
            assert (cfg.t_min_exp, cfg.t_max_exp, cfg.t.shape[0]) == (1000.0, 60_000.0, 2_400_000), bounds
            assert cfg.frame_interval == 0.001
        assert mf.config_from_cfg(none) == mf.config_from_cfg(given), bounds
        assert torch.equal(none.t, given.t), bounds


def test_a_configuration_at_another_interval_is_a_copy(hair):
    """A configuration put at an experiment's frames is another one, its grid made anew; at its own frames it is itself."""
    cfg = _config(TYPED_MODEL, config.bounds_folder(TYPED_MODEL) / "master.txt")
    grid = cfg.t
    assert cfg.at_frame_interval(0.001) is cfg
    slower = cfg.at_frame_interval(0.01)
    assert (slower.dt_exp, cfg.dt_exp) == (10.0, 1.0) and cfg.t is grid
    assert slower.t.shape[0] == 240_000 and slower.dt_nd_min == 0.25
    assert {key: value for key, value in vars(slower).items() if key not in ("dt_exp", "t")} == {
        key: value for key, value in vars(cfg).items() if key not in ("dt_exp", "t")}


def test_a_time_scale_too_long_for_the_frames_is_refused_under_the_ranges(tmp_path):
    """A time scale up to 5 s settles in 500,000 steps at 1 ms a frame, more than a simulation takes, and is refused
    under the ranges at that interval, before a prior is built, with both numbers; at 10 ms it is taken. Where no
    interval is known nothing is refused: which frames it will be recorded at is not known yet."""
    with _typed(tmp_path, _doc("ANYSLOW", time=(2500.0, 1000.0, 5000.0))):
        with pytest.raises(Refusal) as refused:
            _config("ANYSLOW", frame_interval=0.001)
        assert refused.value.field == "bounds"
        for said in ("t_scale", "3 s", "5 s", "1 ms", "300,000"):
            assert said in str(refused.value), refused.value
        assert _config("ANYSLOW", frame_interval=0.01).steady_idx == 50_000
        assert _config("ANYSLOW").dt_exp == 1.0


def test_the_longest_time_scale_is_told_as_the_settling_counts_it():
    """The limit is where the settling reaches the most steps a simulation takes, at any interval, and the limit itself
    is past it, whatever a division leaves in the last bit."""
    assert frame_steps.longest_time_scale(0.001) == pytest.approx(3.0)
    for interval in (0.001, 0.01, 0.05, 1.0 / 2400.0, 1e-4, 0.003, 0.007):
        limit = frame_steps.longest_time_scale(interval)
        assert frame_steps.too_slow(limit, interval) and frame_steps.too_slow(1.01 * limit, interval), interval
        assert frame_steps.too_slow(0.999 * limit, interval) == "", interval
        assert int(config.TRANSIENT_ND_UNITS / (interval / (0.999 * limit))) < config.N_ND_MAX, interval


#: Each public stage that reads a set posterior, and how it is called with one: nothing past the frames is reached.
_STAGES = {
    "a calibration": lambda cfg, held: set_calibration.calibrate_sets(cfg, held, None),
    "a step check": lambda cfg, held: set_checks.step_check_sets(cfg, held, None),
    "an input use": lambda cfg, held: set_checks.input_use_sets(cfg, held),
    "a predictive check": lambda cfg, held: set_predictive.predictive_check_sets(cfg, held, design=object()),
    "an inference": lambda cfg, held: set_inference.infer_sets(cfg, held, None, ()),
    "an inference of a cell": lambda cfg, held: set_inference.infer_cell_sets(cfg, held, None, None),
    "a pass rule": lambda cfg, held: set_pass_rule.pass_rule_sets(cfg, held),
    "a report": lambda cfg, held: set_report.report_sets(cfg, held),
    "a map": lambda cfg, held: local_map.map_sets(cfg, held, None),
    "a rough report": lambda cfg, held: local_map.rough_sets(cfg, held.experiment),
    "a round": lambda cfg, held: set_rounds.round_sets(cfg, held, None, None, seed=0),
    "a training": lambda cfg, held: set_average.train_averaged_sets(cfg, None, held.experiment),
}


@pytest.mark.parametrize("stage", _STAGES)
def test_every_record_is_of_the_experiments_frames(hair, monkeypatch, stage):
    """Each stage that writes a record puts its configuration at the frames of the experiment its posterior was trained
    for, or that it trains on, once its own arguments are checked and before the configuration is read, whatever interval
    step 1's experiment gave it."""

    class _Asked(Exception):
        """Raised in place of the configuration at another interval, which it holds."""

    def asked(cfg, seconds):
        raise _Asked(seconds)

    cfg = _config(TYPED_MODEL, config.bounds_folder(TYPED_MODEL) / "master.txt")
    monkeypatch.setattr(SimConfig, "at_frame_interval", asked)
    held = SimpleNamespace(experiment=_experiment(TYPED_MODEL, 0.01))
    with pytest.raises(_Asked) as reached:
        _STAGES[stage](cfg, held)
    assert reached.value.args == (0.01,)


# ── the prior ────────────────────────────────────────────────────────────────────────────────────────────────────────
class _Screen:
    """A prior's screen standing in, which keeps every candidate and holds each horizon it was asked for."""

    asked: list = []

    def __init__(self, compiled):
        pass

    def __call__(self, params, starts, t, segs):
        type(self).asked.append(set_prior.horizon(t, segs))
        return torch.ones(int(params.shape[0]), dtype=torch.bool)


#: A tiny build: its candidates, its walk and its groups.
_TINY = dict(global_batch_size=64, local_batch_size=32, num_iterations=2, n_max=150, step=0.01, min_cluster_size=5,
             min_samples=2, seed=1)


def _built(cfg, root, monkeypatch, **knobs):
    """A prior of ``cfg`` built with the screen standing in, and the horizons it was screened over."""
    _Screen.asked = []
    monkeypatch.setattr(set_prior, "KernelScreen", _Screen)
    made = set_prior.build_set_prior(cfg, store=ArtifactStore(root / "store"), **{**_TINY, **knobs})
    return made, _Screen.asked


def test_a_prior_is_screened_at_the_step_its_training_takes(tmp_path, monkeypatch):
    """At 10 ms a frame a training of a model whose longest time scale is 20 ms steps by half a model time unit, and so
    does the screen of its prior, over the length asked; the record holds that clock and says the interval."""
    with _typed(tmp_path, _doc("ANYCOARSE")):
        cfg = _config("ANYCOARSE", frame_interval=0.01)
        _dt_exp, step, _settling = set_training._clock_of(cfg, _experiment("ANYCOARSE", 0.01))
        made, screened = _built(cfg, tmp_path, monkeypatch, stability_units=1000.0)
        assert step == 0.5 and screened
        for n_steps, taken in screened:
            assert taken == pytest.approx(step, rel=1e-3) and n_steps * taken == pytest.approx(1000.0, rel=1e-3)
        body = made.manifest.body["stability"]
        assert body["frame_interval"] == 0.01 and made.manifest.config["dt_exp"] == 10.0
        assert frame_steps.screened_at(made.manifest) == 0.01


def test_a_prior_that_says_no_interval_was_screened_at_a_millisecond(hair, tmp_path):
    """A prior's record made before a record said the interval was screened at 1 ms, and is read so; and what a run at
    another interval says of it gives both, with why it matters, which way round it is."""
    store = ArtifactStore(tmp_path / "store")
    cfg = _config(TYPED_MODEL, config.bounds_folder(TYPED_MODEL) / "master.txt")
    ref = _prior_artifact(store, cfg, name="before", screen="kernel").id
    manifest = store.get("prior", ref)
    assert "frame_interval" not in manifest.body["stability"]
    assert frame_steps.screened_at(manifest) == 0.001
    assert store.load_prior(cfg.at_frame_interval(0.01), ref).id == ref, "loaded all the same"
    assert frame_steps.other_interval(0.001, 0.001) == frame_steps.other_interval(1 / 2400, 0.000416667) == ""
    coarser, finer = frame_steps.other_interval(0.001, 0.01), frame_steps.other_interval(0.01, 0.001)
    for said in (coarser, finer):
        assert "1 ms" in said and "10 ms" in said, said
    assert "longer" in coarser and "shorter" in finer


def test_a_training_on_a_prior_of_another_interval_warns(hair, tmp_path, monkeypatch, caplog):
    """A training says once, as it starts, that its prior was screened at another interval than its experiment's, and
    trains; at the interval the prior was screened at it says nothing."""
    store = ArtifactStore(tmp_path / "store")
    cfg = _config(TYPED_MODEL, config.bounds_folder(TYPED_MODEL) / "master.txt")
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p", screen="kernel").id)
    trained = []
    monkeypatch.setattr(set_training, "train_sets", lambda cfg, *args, **kwargs: trained.append(cfg.dt_exp))
    caplog.set_level("WARNING", logger="core")
    for interval, warned in ((0.001, 0), (0.01, 1)):
        caplog.clear()
        set_average.train_averaged_sets(cfg, prior, _experiment(TYPED_MODEL, interval), seed=1, store=store)
        said = [record.getMessage() for record in caplog.records if "1 ms" in record.getMessage()]
        assert len(said) == warned, said
    assert trained == [1.0, 10.0], "the configuration trained on is at the experiment's frames"


def _screened(spec, cfg, params, *, units: float, seed: int, spy=None):
    """Which of the candidates ``params`` the screen keeps over ``units`` of model time on the processor, their starts and
    noise under ``seed``; ``spy`` is handed each simulation's result."""
    real = cpu_kernel.simulate

    def watched(*args, **kwargs):
        result = real(*args, **kwargs)
        if spy is not None:
            spy(result)
        return result

    n_fine = int(units / cfg.dt_nd_min)
    with pytest.MonkeyPatch.context() as patched, seeded(seed, _CPU):
        patched.setattr(cpu_kernel, "simulate", watched)
        starts = user_prior.drawn_inits(spec, len(params), np.random.RandomState(seed), device=_CPU)
        prior = user_prior.UserPrior(spec, torch.float32, _CPU, screen=set_prior.KernelScreen(spec.compiled),
                                     param_keys=list(cfg.params_dict))
        return prior.finite(params, starts, set_prior.screen_grid(cfg, n_fine), math.ceil(n_fine / config.CHUNK_LEN))


def _uniform(cfg, n: int, seed: int) -> torch.Tensor:
    """``n`` candidates drawn evenly in the box of ``cfg``."""
    lo, hi = torch.tensor(cfg.nd_params_bounds, dtype=torch.float64).T
    drawn = torch.rand(n, len(lo), dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
    return (lo + drawn * (hi - lo)).to(torch.float32)


def test_a_model_whose_second_variable_alone_grows_is_screened_out(tmp_path):
    """A variable that grows without end and that the first never reads is no model to train on, whatever the first does:
    y' = a y keeps no candidate whose a is above 0, and every one whose a is below."""
    grows = _doc("ANYGROWS", [_variable("x", "-k*x", "0.1"), _variable("y", "a*y")],
                 params={"k": _parameter(1.0, 0.5, 2.0), "a": _parameter(0.0, -1.0, 1.0)})
    with _typed(tmp_path, grows) as spec:
        cfg, seen = _config("ANYGROWS"), []
        params = torch.tensor([[1.0, 1.0], [1.0, -1.0], [2.0, 0.5], [0.5, -0.5]])
        kept = _screened(spec, cfg, params, units=1000.0, seed=3, spy=lambda result: seen.append(result.final.cpu()))
        assert torch.isfinite(torch.cat(seen)[:, 0]).all(), "x is finite in every one"
        assert kept.tolist() == [False, True, False, True]


def test_the_hair_bundles_screen_keeps_what_it_kept(hair):
    """Looking at every variable moves no candidate of the hair bundle: of 512 at a fixed seed the screen keeps the 508 it
    kept when it looked at the first alone, on the grid it always stepped along."""
    cfg = _config(TYPED_MODEL, config.bounds_folder(TYPED_MODEL) / "master.txt")
    seen = []
    kept = _screened(hair, cfg, _uniform(cfg, 512, 7), units=1000.0, seed=7,
                     spy=lambda result: seen.append(result.final.cpu()))
    assert torch.equal(kept.cpu(), torch.isfinite(torch.cat(seen)[:, 0]))
    assert (~kept).nonzero().flatten().tolist() == [42, 99, 222, 325]
    grid = set_prior.screen_grid(cfg, 40_000)
    assert torch.equal(grid, cfg.t[:40_000]) and grid.dtype == cfg.t.dtype


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_the_screens_grid_is_the_configurations_own_and_is_made_without_it(hair, tmp_path, device):
    """The screen's grid is made from its step and its length alone, the configuration's, which can be a hundred times as
    long, never made; and its times are the configuration's first, bit for bit, for the hair bundle's boxes, at frames of
    no short decimal, for a slow model, whose screen passes the middle of that grid, and for the grid whole."""

    def same(cfg, units=1000.0):
        for n_fine in (int(units / cfg.dt_nd_min), cfg.n_grid):
            grid = set_prior.screen_grid(cfg, n_fine)
            assert "t" not in vars(cfg), "the configuration's whole grid was made"
            whole = torch.linspace(0, cfg.t_nd_max, cfg.n_grid, dtype=cfg.hw.dtype, device=cfg.hw.device)
            assert grid.dtype == whole.dtype and torch.equal(grid, whole[:n_fine]), (cfg.model, n_fine, cfg.n_grid)
        assert torch.equal(cfg.t, whole)

    for bounds in ("master.txt", "master_spont.txt", "master_tier1.txt"):
        same(_config(TYPED_MODEL, config.bounds_folder(TYPED_MODEL) / bounds, device=device))
    for at, (time, interval) in enumerate([((10.0, 5.0, 20.0), 1 / 2400), ((10.0, 3.0, 30.0), 1e-4),
                                           ((50.0, 35.0, 90.0), 0.001), ((50.0, 41.0, 77.0), 1 / 2400)]):
        with _typed(tmp_path / str(at), _doc(f"ANYGRID{at}", time=time)):
            cfg = _config(f"ANYGRID{at}", device=device, frame_interval=interval)
            assert (int(1000.0 / cfg.dt_nd_min) > cfg.n_grid // 2) == (at > 1)
            same(cfg)


def test_a_slow_model_is_screened_over_its_whole_length(tmp_path, monkeypatch):
    """A time scale up to 1.4 s leaves the longest recording 86 units of model time, and the screen takes the 1,000 it is
    asked for all the same, at the step of the box."""
    with _typed(tmp_path, _doc("ANYLONG", time=(1000.0, 700.0, 1400.0))):
        cfg = _config("ANYLONG", frame_interval=0.001)
        assert cfg.t_nd_max == pytest.approx(85.7, abs=0.1)
        _made, screened = _built(cfg, tmp_path, monkeypatch, stability_units=1000.0)
        assert screened
        for n_steps, step in screened:
            assert step == pytest.approx(cfg.dt_nd_min, rel=1e-3) and n_steps * step == pytest.approx(1000.0, rel=1e-3)


# ── the temperature ──────────────────────────────────────────────────────────────────────────────────────────────────
#: Boltzmann's constant, as a model file gives it.
_K_B = {"k_B": {"value": 1.380649e-23, "unit": "J/K"}}


def _warm(name: str = "ANYWARM", temperature: str = "Temp") -> dict:
    """A driven model whose force scale is worked out from a temperature of the name given."""
    return _doc(name, [_variable("x", "-k*x + F", "d")], constants=_K_B,
                entry_points=[{"name": "F", "unit": "N", "scale": "f_scale",
                               "derived": {"expr": f"k*k_B*{temperature}/x_scale", "inputs": {temperature: "K"}}}],
                scales={temperature: _scale(300.0, 280.0, 310.0, "K")})


def test_a_temperature_is_what_the_model_declares(tmp_path):
    """An input in kelvin that a scale is worked out from is a temperature under any name: assumed, marked in a report,
    left out of the floor and named in the record, with the relation the model gives. A scale of the name T that nothing
    is worked out from, a force here, is none."""
    with _typed(tmp_path, _warm()):
        cfg = _config("ANYWARM")
        assert cfg.assumed_params == ("Temp",)
        assert cfg.report_labels[-1] == "$Temp$ (assumed input, K)"
        assert derived.uses_derived_f_scale(cfg.rescale_idx, cfg.entry_points)
        block = mf.config_from_cfg(cfg)
        assert block["assumed_params"] == ["Temp"] and block["tier1"]["T_range"] == [280.0, 310.0]
        assert block["tier1"]["k_b_cell"] == cfg.k_b_cell
        for part in ("f_scale", "k_B", "Temp", "x_scale", "k"):
            assert part in block["tier1"]["relation"], block["tier1"]
        assert "beta" not in block["tier1"]["relation"]
        copied = cfg.copy_for_run()
        assert copied.assumed_params == ("Temp",) and copied.entry_points == cfg.entry_points
    other = _doc("ANYTENSION", [_variable("x", "-k*x + G", "d")],
                 entry_points=[{"name": "G", "unit": "N", "scale": "T"}], scales={"T": _scale(5.0, 1.0, 10.0, "pN")})
    with _typed(tmp_path, other):
        cfg = _config("ANYTENSION")
        assert "T" in cfg.rescale_params and cfg.assumed_params == () and cfg.report_labels == cfg.inferred_labels
        assert not derived.uses_derived_f_scale(cfg.rescale_idx, cfg.entry_points)
        assert not {"tier1", "assumed_params"} & set(mf.config_from_cfg(cfg))


def test_a_temperature_stands_only_where_the_scale_is_worked_out_from_it(tmp_path):
    """Ranges that give the drive's scale itself, beside the temperature or without it, work nothing out, so nothing is
    assumed; and the configuration keeps what the model declared once the model is no longer registered."""
    with _typed(tmp_path, _warm()):
        path = tmp_path / "itself.txt"
        path.write_text("# Non-dimensional Parameters\nk in (0.5, 2)\nd in (0.01, 1)\n\n# Dimensional Parameters\n"
                        "x_scale in (1, 100)\nt_scale in (5, 20)\nf_scale in (1, 10)\nTemp in (280, 310)\n",
                        encoding="utf-8")
        assert _config("ANYWARM", path).assumed_params == ()
        kept = _config("ANYWARM")
    assert registry.get("ANYWARM") is None and kept.assumed_params == ("Temp",)


def test_the_hair_bundles_temperature_is_recorded_as_it_was(hair):
    """The record of the hair bundle's box on the temperature says the relation, the constant and the range it always
    said, and marks T as it did."""
    cfg = _config(TYPED_MODEL, config.bounds_folder(TYPED_MODEL) / "master_tier1.txt")
    block = mf.config_from_cfg(cfg)
    assert list(block["tier1"].items()) == [("relation", "f_scale = N * beta * k_B * T / x_scale"),
                                            ("k_b_cell", cfg.k_b_cell), ("T_range", [280.0, 310.0])]
    assert block["assumed_params"] == ["T"] and cfg.assumed_params == ("T",)


def test_a_temperature_on_units_with_no_force_is_refused_by_its_own_name(tmp_path):
    """Units that name no force cannot give the force a temperature implies: the prior is refused under the units before
    anything is screened, and the bounds file is told, each naming the temperature as the model does."""
    with _typed(tmp_path, _warm()):
        cfg = _config("ANYWARM", units=("nm", "ms"))
        with pytest.raises(Refusal) as refused:
            set_prior.build_set_prior(cfg, store=ArtifactStore(tmp_path / "store"), **_TINY)
        assert refused.value.field == "units" and "temperature Temp" in str(refused.value)
        doc = model_store.load_user_model(config.model_file("ANYWARM"))
        said = model_store.bounds_trouble(doc, config.bounds_folder("ANYWARM") / "default.json", ("nm", "ms"))
        assert "Temp" in said and "force" in said, said


def test_a_temperature_names_the_scale_it_stands_for(tmp_path):
    """Where units cannot give the scale a temperature stands for, the prior and the bounds file name that scale: the force
    scale for a force's f_scale, and any other as the model does."""
    entry = {"name": "V", "unit": "m/s", "scale": "v_scale", "derived": {"expr": "k*k_B*Temp/drag", "inputs": {"Temp": "K"}}}
    slow = _doc("ANYDRAG", [_variable("x", "-k*x + V", "d")], entry_points=[entry],
                constants={**_K_B, "drag": {"value": 1e-9, "unit": "N*s"}},
                scales={"Temp": _scale(300.0, 280.0, 310.0, "K")})
    for doc, scale, other in ((slow, "v_scale", "force scale"), (_warm(), "force scale", "f_scale")):
        with _typed(tmp_path, doc):
            with pytest.raises(Refusal) as refused:
                set_prior.build_set_prior(_config(doc["name"], units=("nm", "ms")), store=ArtifactStore(tmp_path / "store"),
                                          **_TINY)
            held = model_store.load_user_model(config.model_file(doc["name"]))
            said = model_store.bounds_trouble(held, config.bounds_folder(doc["name"]) / "default.json", ("nm", "ms"))
            for words in (str(refused.value), said):
                assert "Temp" in words and scale in words and other not in words, words


def test_a_temperature_that_implies_no_force_needs_none(tmp_path):
    """A temperature that sets the size of a speed is on units with no force as it stands: its record gives the relation
    and no constant that needs one."""
    warm = _doc("ANYFLOW", [_variable("x", "-k*x + V", "d")], constants={"v_T": {"value": 1e-9, "unit": "m/s/K"}},
                entry_points=[{"name": "V", "unit": "m/s", "scale": "v_scale",
                               "derived": {"expr": "k*v_T*Temp", "inputs": {"Temp": "K"}}}],
                scales={"Temp": _scale(300.0, 280.0, 310.0, "K")})
    with _typed(tmp_path, warm, units=("nm", "ms")):
        cfg = _config("ANYFLOW")
        assert cfg.assumed_params == ("Temp",)
        block = mf.config_from_cfg(cfg)["tier1"]
        assert "k_b_cell" not in block and "v_scale" in block["relation"] and block["T_range"] == [280.0, 310.0]
        set_prior._refuse_units_with_no_force(cfg)
        doc = model_store.load_user_model(config.model_file("ANYFLOW"))
        assert model_store.bounds_trouble(doc, config.bounds_folder("ANYFLOW") / "default.json", ("nm", "ms")) == ""


def test_the_floor_leaves_out_the_temperature_the_model_declares():
    """The narrowing's average is over the box's parameters but the temperatures, whatever they are called: a parameter
    named T that is none stands in the average."""
    ranks = torch.zeros((4, 3), dtype=torch.int64)
    spreads = torch.tensor([[0.2, 0.4, 1.0]] * 4, dtype=torch.float64)

    def floor(names, **given):
        return set_calibration.calibration_results(names, ranks, spreads, n_samples=10, simulated=4, redrawn=0,
                                                   **given)["floor"]

    warm = floor(["k", "x_scale", "Temp"], temperatures=("Temp",))
    assert warm["parameters"] == ["k", "x_scale"] and warm["spread"] == pytest.approx(0.3)
    assert warm["temperature"] == pytest.approx(1.0)
    none = floor(["k", "x_scale", "T"])
    assert none["parameters"] == ["k", "x_scale", "T"] and none["temperature"] is None
    assert none["spread"] == pytest.approx(1.6 / 3)


# ── the checks and the table ─────────────────────────────────────────────────────────────────────────────────────────
def test_the_reference_tone_follows_the_frames():
    """The predictive check's tone for a design with none is a fixed share of the highest frequency the frames can show:
    31.64 Hz at 1 ms, as it was to the last bit, and under half the frame rate at any other interval."""
    assert set_predictive.reference_tone(0.001) == 31.64
    for interval in (0.05, 0.01, 1.0 / 2400.0, 1e-5):
        tone = set_predictive.reference_tone(interval)
        assert 0 < tone < 0.5 / interval and tone * interval == pytest.approx(0.03164), interval


def test_a_model_never_driven_has_no_drive_among_its_inputs(hair, tmp_path):
    """The use of each part of the input reads the parts there are: a family that drives nothing has none for a drive,
    whether the model has no drive or its experiment uses none, and a family that drives one, the hair bundle's, keeps
    it. What the network holds is not changed."""
    def encoder(experiment):
        shape = set_training.encoder_shape(experiment, (), learned=True, n_params=3)
        return set_records.build_networks(shape, (), _CPU)[0]

    driven = _doc("ANYDRIVEN", [_variable("x", "-k*x + F", "d")], entry_points=[{"name": "F"}])
    for doc in (_doc("ANYQUIET"), driven):
        with _typed(tmp_path, doc):
            quiet = _experiment(doc["name"], 0.001)
            made = encoder(quiet)
            assert "drive" in made.parts
            assert set_checks.parts_read(made, quiet.family) == [part for part in made.parts if part != "drive"]
    pushed = experiments.read_experiment(config.experiments_folder(TYPED_MODEL) / "development.json")
    # and a family that names a drive's place and draws no drive has none either
    named = replace(pushed, family=replace(pushed.family, conditions=(0, 0)))
    assert named.family.entry_points and "drive" not in set_checks.parts_read(encoder(named), named.family)
    made = encoder(pushed)
    assert set_checks.parts_read(made, pushed.family) == list(made.parts) and "drive" in made.parts


def test_an_interval_of_no_short_decimal_is_typed_back():
    """A recording at 2,400 frames a second has its interval typed as 0.416667 ms, which is the interval trained for: the
    table takes it, as the inference does, and the experiment it writes is at the training's own. An interval further off
    than the inference allows is refused with two numbers that differ."""
    trained = _experiment("ANYCLOCK", 1.0 / 2400.0)
    typed = float("0.416667") / 1000.0
    assert typed != trained.frame_interval
    made = experiments.bench_experiment("bench_1", trained_for=trained, recordings=[
        experiments.BenchRecording("a.npy", 4800, (), typed)])
    assert made.frame_interval == trained.frame_interval and made.recordings[0].length == pytest.approx(2.0)
    assert experiments.experiment_text(made)
    assert set_inference.INTERVAL_TOLERANCE == experiments.INTERVAL_TOLERANCE == 0.01
    for off in (0.98, 1.02):
        with pytest.raises(Refusal) as refused:
            experiments.bench_experiment("bench_1", trained_for=trained, recordings=[
                experiments.BenchRecording("a.npy", 4800, (), off * trained.frame_interval)])
        said = str(refused.value)
        assert refused.value.field == "recordings" and "0.000416667" in said, said
        assert f"{off * trained.frame_interval:g}" in said and "1 %" in said, said


def test_a_coarse_step_is_said():
    """One frame of half a model's longest time scale is said, with both numbers and what to do; the hair bundle's, a
    fortieth of it, is not, nor one of exactly a tenth."""
    assert frame_steps.COARSE_STEP == 0.1
    said = frame_steps.coarse_step(0.010, 0.020)
    assert "10 ms" in said and "20 ms" in said, said
    assert frame_steps.coarse_step(0.001, 0.040) == "", "the hair bundle's"
    assert frame_steps.coarse_step(0.001, 0.010) == ""
    assert frame_steps.coarse_step(0.001, 0.002), "one frame of half the longest time scale"


def test_a_training_says_that_its_step_is_coarse(hair, monkeypatch, caplog):
    """A training of the hair bundle, whose longest time scale is 40 ms, at frames 10 ms apart says once, as it starts, that
    its longest step is coarse for the model, in the words the window says it in; at 1 ms it says nothing."""
    cfg = _config(TYPED_MODEL, config.bounds_folder(TYPED_MODEL) / "master.txt")
    monkeypatch.setattr(set_training, "train_sets", lambda *args, **kwargs: None)
    caplog.set_level("WARNING", logger="core")
    for interval, warned in ((0.001, []), (0.01, [f"[sets] {frame_steps.coarse_step(0.01, 0.04)}"])):
        caplog.clear()
        set_average.train_averaged_sets(cfg, SimpleNamespace(manifest=None), _experiment(TYPED_MODEL, interval), seed=1)
        assert [record.getMessage() for record in caplog.records if "One frame" in record.getMessage()] == warned


def test_the_words_on_steps_load_no_torch():
    """What is said of a step is read by pages and by the reader of experiments' own checks, before anything heavy."""
    import subprocess
    import sys
    script = ("import sys\nfrom core.SBI import frame_steps\nassert frame_steps.coarse_step(0.01, 0.02)\n"
              "assert 'torch' not in sys.modules, 'torch was loaded'\nprint('ok')")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=str(config.REPO_ROOT),
                          timeout=120)
    assert done.returncode == 0 and "ok" in done.stdout, done.stderr


# ── the command line ─────────────────────────────────────────────────────────────────────────────────────────────────
def _write_experiment(name: str, frame_interval: float, file: str = "slow") -> None:
    folder = config.experiments_folder(name)
    folder.mkdir(parents=True, exist_ok=True)
    made = replace(_experiment(name, frame_interval), name=file)
    (folder / f"{file}.json").write_text(experiments.experiment_text(made), encoding="utf-8")


def test_the_prior_command_takes_the_experiment_it_is_for(tmp_path, monkeypatch):
    """``prior --experiment NAME`` screens at that experiment's frames, named as ``sets train`` names one; with none it
    is 1 ms, as it was. An experiment that is not there is refused under its flag before anything is built, and a time
    scale too long for its frames under the bounds."""
    from core.tool import prior as prior_tool
    from core.tool import build_parser
    built = []
    monkeypatch.setattr(set_prior, "build_set_prior", lambda cfg, **kwargs: built.append(cfg.dt_exp) or SimpleNamespace(
        kind="prior", path=tmp_path / "p"))
    with _typed(tmp_path, _doc("ANYSLOW", time=(2500.0, 1000.0, 5000.0))):
        _write_experiment("ANYSLOW", 0.01)
        _write_experiment("ANYSLOW", 0.001, "default")
        bounds = str(config.bounds_folder("ANYSLOW") / "default.json")

        def run(*more):
            args = build_parser().parse_args(["prior", "--bounds", bounds, "--device", "cpu", *more])
            return prior_tool._prior(args, None)

        assert run("--experiment", "slow") == 0 and run() == 0
        assert built == [10.0, 1.0]
        for name, field in (("missing", "experiment"), ("default", "bounds")):
            with pytest.raises(Refusal) as refused:
                run("--experiment", name)
            assert refused.value.field == field, refused.value
        assert built == [10.0, 1.0]


def test_the_prior_command_says_to_name_the_experiment_of_a_slow_model(tmp_path):
    """A model too slow to settle at 1 ms a frame, the frames a prior is screened at with no experiment named, is refused
    with what is missing: the experiment, under its flag. With one named whose frames are as short, it is not said."""
    from core.tool import build_parser
    from core.tool import prior as prior_tool
    with _typed(tmp_path, _doc("ANYSLOW", time=(2500.0, 1000.0, 5000.0))):
        _write_experiment("ANYSLOW", 0.001, "default")
        bounds = str(config.bounds_folder("ANYSLOW") / "default.json")
        for more, said in (((), True), (("--experiment", "default"), False)):
            args = build_parser().parse_args(["prior", "--bounds", bounds, "--device", "cpu", *more])
            with pytest.raises(Refusal) as refused:
                prior_tool._prior(args, None)
            assert refused.value.field == "bounds" and "must be below 3 s" in str(refused.value), refused.value
            assert ("name the experiment it is for with --experiment" in str(refused.value)) is said, refused.value


def test_an_older_record_keeps_the_clock_it_was_written_with(hair, tmp_path):
    """A record's configuration is what it was written with: reading it at another experiment's frames changes nothing of
    it, and nothing refuses it."""
    store = ArtifactStore(tmp_path / "store")
    cfg = _config(TYPED_MODEL, config.bounds_folder(TYPED_MODEL) / "master.txt")
    ref = _prior_artifact(store, cfg, name="p", screen="kernel").id
    held = json.loads((store.path("prior", ref) / "manifest.json").read_text(encoding="utf-8"))
    store.load_prior(cfg.at_frame_interval(0.05), ref)
    assert json.loads((store.path("prior", ref) / "manifest.json").read_text(encoding="utf-8")) == held
    assert held["config"]["dt_exp"] == 1.0
