"""The prior of a model of one's own built on its own kernel (core/SBI/set_prior.py): the stability screen of the set path.

WHAT THESE LOCK DOWN.
For the typed 3D model over its own bounds files, on the processor (the kernel's processor copy) and on the card (the
fused simulator):
    * the screen keeps a cell whose plain stepping in double precision stays finite and drops one whose stepping
      diverges, each from the same start, over today's screen's horizon at today's screen's fine step;
    * the screen takes each parameter by its name, whatever the bounds file's order: the model's master box and a copy
      of it with its non-dimensional lines reordered, in a model folder of its own, give the same verdict on each of a
      fixed set of candidates, put in each file's order; and a prior built on the reordered copy names its parameters
      in that copy's order;
    * a built prior is a prior record that the set training's prior loader reads back whole, its manifest marking the
      kernel's screen, its knobs and its seed recorded;
    * a bounds file of the built-in model's folder whose parameters the typed model shares is refused under the
      bounds, and a model that is not typed under the model,
      each before anything is screened; a horizon the kernel cannot integrate is refused under its length;
    * the stage leaves the configuration it is handed as it was;
    * the prior of a model of one's own holds no simulator of its own: its screen is handed to it.

Everything is written to a store of each test's own; the models are registered from their files and taken out again.
"""
import ast
import inspect

import numpy as np
import pytest
import torch

from core import cli, config, registry
from core.artifacts import ArtifactStore
from core.Helpers import file_manager
from core.Models import stepping
from core.refusals import Refusal
from core.rng import seeded
from core.SBI import set_prior, set_records
from core.SBI.Priors import user_prior
from core.SBI.Priors.user_prior import UserPrior, drawn_inits
from core.Simulator.simulator import Simulator
from tests._fixtures import assert_cfg_unchanged, snapshot_cfg

_NAME = "HAIRBUNDLEGATINGSPRING3D"
_CPU = torch.device("cpu")
_DEVICES = ("cpu", pytest.param("cuda", marks=pytest.mark.gpu))
#: The sizes of a tiny build: a few hundred candidates, a horizon of 200 fine points.
_TINY = dict(global_batch_size=64, local_batch_size=32, num_iterations=2, n_max=150, step=0.01, min_cluster_size=5,
             min_samples=2, stability_units=5.0, seed=1)


@pytest.fixture(scope="module")
def models():
    """Every model of one's own registered from its file, the typed 3D model among them; the models this registered are
    taken out again when the module ends."""
    before = set(registry.user_model_names())
    registry.load_user_models()
    try:
        assert _NAME in set(registry.user_model_names()), registry.load_errors
        yield registry.get(_NAME)
    finally:
        for name in set(registry.user_model_names()) - before:
            registry.unregister(name)


def _config(bounds, device: str = "cpu", model: str = _NAME):
    """The model's configuration over the bounds file ``bounds``, on ``device``."""
    hw = config.DeviceConfig(device=torch.device(device), dtype=torch.float32, batch_size=8)
    return cli.make_sim_config(model, list(registry.get(model).labels), registry.state_dep_drift(model), str(bounds),
                               hw=hw)


def _reordered(tmp_path) -> "tuple[object, list]":
    """A copy of the model's master box with its non-dimensional lines turned by one, the first of them put last, in a
    model folder of the model's own name under ``tmp_path``; the copy's path and its parameters' order. The master box
    lists them in the model's own order, so the copy's order is a turn of the model's, which, unlike a reversal, is not
    its own inverse: a mapping from the copy's order to the model's that ran backwards would put the columns in another
    order than the right one."""
    lines = (config.bounds_folder(_NAME) / "master.txt").read_text(encoding="utf-8").splitlines()
    start = lines.index("# Non-dimensional Parameters") + 1
    end = lines.index("", start)
    lines[start:end] = lines[start + 1:end] + [lines[start]]
    folder = tmp_path / _NAME.lower() / "bounds"
    folder.mkdir(parents=True)
    path = folder / "master_turned.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, [line.split(" in ")[0].strip() for line in lines[start:end]]


def _cells(spec, keys: list) -> torch.Tensor:
    """Two cells of the model in the order ``keys``: its spontaneous cell, which is stable, and the same cell with the
    motor's time constant at the box's low end, whose plain stepping diverges at the screen's step."""
    values = file_manager.parse_values_file(str(config.cells_folder(_NAME) / "master_spont.txt"))[1]
    stable = [float(values[k]) for k in keys]
    diverging = [1e-4 if k == "tau" else float(values[k]) for k in keys]
    return torch.tensor([stable, diverging], dtype=torch.float32)


# ── the screen ───────────────────────────────────────────────────────────────────────────────────────────────────────
def test_the_screen_integrates_todays_horizon_at_todays_step():
    """The kernel's screen takes every interval of the grid as a fine step, each the step today's screen takes: the
    first segment's single-precision linspace over its end points, whatever the number of segments."""
    t = torch.linspace(0.0, 1000.0, 40_000)
    for n, segs in ((40_000, 1), (2_001, 1), (40_000, 2), (40_000, 3)):
        grid = t[:n]
        plan = Simulator.legacy_plan(type("Held", (), {"t": grid, "segs": segs, "_device": grid.device})())
        assert set_prior.horizon(grid, segs) == (n - 1, plan[0][2]), (n, segs)
        assert {dt for _a, _b, dt in plan} == {plan[0][2]} and plan[-1][1] == n - 1


@pytest.mark.parametrize("device", _DEVICES)
def test_a_parameter_set_that_diverges_is_screened_out_and_one_that_is_stable_is_kept(models, device):
    """Two cells of the typed model, each from the same start: its spontaneous cell, and the same cell with its motor's
    time constant at the box's low end. The plain stepping in double precision (core/Models/stepping.py), over the
    screen's horizon at its step, keeps the first finite and sends the second's first variable past every finite
    value; the screen, handed the two in the bounds file's order, keeps the first and drops the second. The stepping's
    unit normals are its own: the verdict on these two does not hang on the noise."""
    cfg = _config(config.bounds_folder(_NAME) / "master.txt", device)
    keys = list(cfg.params_dict)
    thetas = _cells(models, keys).to(device)
    starts = drawn_inits(models, 2, np.random.RandomState(0), device=torch.device(device))
    grid = cfg.t[:2_001].to(device)
    n_steps, dt = set_prior.horizon(grid, 1)
    names = models.compiled.param_names
    params = torch.tensor([[float(row[keys.index(p)]) for p in names] for row in thetas.tolist()], dtype=torch.float64)
    normals = torch.randn(n_steps, 2, len(models.compiled.var_names), dtype=torch.float64,
                          generator=torch.Generator().manual_seed(0))
    path = stepping.integrate(models.compiled, starts.cpu().double(), params, n_steps, dt, normals=normals,
                              corrected=False)
    assert torch.isfinite(path[:, 0, :]).all(dim=1).tolist() == [True, False]
    prior = UserPrior(models, torch.float32, torch.device(device), screen=set_prior.KernelScreen(models.compiled),
                      param_keys=keys)
    kept = prior.finite(thetas, starts, grid, 1)
    assert kept.device.type == torch.device(device).type and kept.dtype == torch.bool
    assert kept.tolist() == [True, False]


def test_the_screen_takes_each_parameter_by_its_name_whatever_the_files_order(models, tmp_path):
    """The model's master box and a copy with its non-dimensional lines turned by one, in a model folder of its own: a
    fixed set of candidates drawn in the master box's order, some with the motor's time constant at the box's low end,
    and the same candidates with their columns put in the copy's order, are kept and dropped alike by the screen built
    on each, each screened under the same seed, so that the two draw the same noise. A prior built over the copy names
    its parameters in the copy's order, and is read back over it."""
    master = _config(config.bounds_folder(_NAME) / "master.txt")
    path, order = _reordered(tmp_path)
    copy = _config(path)
    keys = list(master.params_dict)
    assert list(copy.params_dict) == order and order != keys and sorted(order) == sorted(keys)
    turn = [order.index(p) for p in keys]
    assert turn != [keys.index(p) for p in order], "the copy's order is its own inverse"
    generator = torch.Generator().manual_seed(4)
    lows = torch.tensor([lo for lo, _hi in master.nd_params_bounds])
    highs = torch.tensor([hi for _lo, hi in master.nd_params_bounds])
    candidates = lows + torch.rand(64, len(keys), generator=generator) * (highs - lows)
    candidates[::4, keys.index("tau")] = 1e-4
    starts = drawn_inits(models, 64, np.random.RandomState(1))
    grid = master.t[:400]
    verdicts = []
    for cfg, columns in ((master, keys), (copy, order)):
        prior = UserPrior(models, screen=set_prior.KernelScreen(models.compiled), param_keys=list(cfg.params_dict))
        with seeded(7, _CPU):
            verdicts.append(prior.finite(candidates[:, [keys.index(p) for p in columns]], starts, grid, 1))
    assert torch.equal(verdicts[0], verdicts[1]), (verdicts[0] ^ verdicts[1]).nonzero()
    assert 0 < int(verdicts[0].sum()) < 64, "the candidates hold no kept one or no dropped one"

    store = ArtifactStore(tmp_path / "store")
    made = set_prior.build_set_prior(copy, store=store, **_TINY)
    body = store.get("prior", made.id).body
    assert body["gmm"]["param_keys"] == order
    assert body["gmm"]["box"]["nd_lows"] == [float(copy.params_dict[p][1][0]) for p in order]
    again = store.load_prior(copy, made.id)
    assert again.fingerprint == made.fingerprint


@pytest.fixture(scope="module")
def built(models, tmp_path_factory):
    """A tiny prior built on the processor over the model's master box, the configuration it was handed, a snapshot of
    that configuration taken before the build, and the store it was written to."""
    cfg = _config(config.bounds_folder(_NAME) / "master.txt")
    held = snapshot_cfg(cfg)
    store = ArtifactStore(tmp_path_factory.mktemp("set_prior") / "store")
    made = set_prior.build_set_prior(cfg, name="tiny", store=store, **_TINY)
    return cfg, held, made, store


def test_the_prior_record_is_what_load_training_prior_reads(built):
    """The record is a prior of the model over its own box: the set training's loader (set_records.load_training_prior)
    reads it back with its mixture whole, the same draws under one seed, and its manifest marks the kernel's screen,
    the simulator that ran it, the sets it kept and every knob it was built with, the seed among them."""
    cfg, _held, made, store = built
    read = set_records.load_training_prior(store, cfg, made.id)
    assert read.id == made.id and read.fingerprint == made.fingerprint
    with seeded(3, _CPU):
        first = read.prior.sample((16,))
    with seeded(3, _CPU):
        second = made.prior.sample((16,))
    assert torch.equal(first, second)
    manifest = store.get("prior", made.id)
    stability = manifest.body["stability"]
    assert stability["screen"] == "kernel" and stability["simulator"] == "fused/1"
    assert stability["accepted_sets"] > _TINY["n_max"] and 0 < stability["swept_kept"] <= 128
    assert manifest.body["gmm"]["param_keys"] == list(cfg.params_dict)
    assert {k: manifest.config[k] for k in ("num_iterations", "sweep_batch", "walk_batch", "max_sets", "walk_step",
                                            "stability_units", "min_cluster_size", "min_samples", "seed")} == {
        "num_iterations": 2, "sweep_batch": 64, "walk_batch": 32, "max_sets": 150, "walk_step": 0.01,
        "stability_units": 5.0, "min_cluster_size": 5, "min_samples": 2, "seed": 1}
    assert manifest.figures, "the prior's figure was not written"


def test_build_set_prior_mutates_nothing_it_is_handed(built):
    """The stage works on a copy of the configuration it is handed: after a build, the caller's is as it was."""
    cfg, held, _made, _store = built
    assert_cfg_unchanged(cfg, held)


def test_the_same_seed_builds_the_same_prior(built, tmp_path):
    """Seeded, the sweep's points, the starts, the screen's noise and the walk are drawn alike: a second build at the
    same seed is the same mixture."""
    cfg, _held, made, _store = built
    again = set_prior.build_set_prior(cfg, store=ArtifactStore(tmp_path / "store"), **_TINY)
    assert again.fingerprint == made.fingerprint


def _nothing_screened(monkeypatch):
    def screened(*_args, **_kwargs):
        raise AssertionError("the sweep ran")
    monkeypatch.setattr(UserPrior, "construct_prior", screened)


def test_a_built_in_models_box_is_refused(models, monkeypatch, tmp_path):
    """The typed model configured over a bounds file of the folder of the built-in model whose parameters it shares,
    which names the same parameters in that model's order, is refused under the bounds; a built-in model is refused
    under the model; each before anything is screened, and nothing is written."""
    _nothing_screened(monkeypatch)
    store = ArtifactStore(tmp_path / "store")
    over_its_box = _config(config.bounds_folder("nadrowski") / "master_tier1.txt")
    with pytest.raises(Refusal) as refused:
        set_prior.build_set_prior(over_its_box, store=store, **_TINY)
    assert refused.value.field == "bounds" and "nadrowski" in str(refused.value)
    built_in = _config(config.bounds_folder("nadrowski") / "master.txt", model="NADROWSKI")
    with pytest.raises(Refusal) as refused:
        set_prior.build_set_prior(built_in, store=store, **_TINY)
    assert refused.value.field == "model"
    assert not (tmp_path / "store").exists() or not any((tmp_path / "store").rglob("manifest.json"))


@pytest.mark.parametrize("units, why", ((0.01, "one fine step"), (1.0e6, r"2\^24")),
                         ids=("no fine step", "past the fine-step guard"))
def test_a_horizon_the_kernel_cannot_integrate_is_refused(models, monkeypatch, tmp_path, units, why):
    """A screen of no fine step, and one of as many fine steps as the kernel's single-precision count of them cannot
    hold, are refused under the screen's length before anything is screened."""
    _nothing_screened(monkeypatch)
    cfg = _config(config.bounds_folder(_NAME) / "master.txt")
    with pytest.raises(Refusal, match=why) as refused:
        set_prior.build_set_prior(cfg, store=ArtifactStore(tmp_path / "store"), **{**_TINY, "stability_units": units})
    assert refused.value.field == "stability_units"


@pytest.mark.gpu
def test_a_prior_built_on_the_card_is_read_back_as_the_processors_is(models, tmp_path):
    """On the card the fused simulator screens: a tiny build there writes a prior record the set training's loader
    reads back, marked as the kernel's screen."""
    cfg = _config(config.bounds_folder(_NAME) / "master.txt", "cuda")
    store = ArtifactStore(tmp_path / "store")
    made = set_prior.build_set_prior(cfg, store=store, **_TINY)
    read = set_records.load_training_prior(store, cfg, made.id)
    assert read.fingerprint == made.fingerprint
    assert store.get("prior", made.id).body["stability"]["screen"] == "kernel"


def test_the_prior_of_a_model_of_ones_own_holds_no_simulator():
    """The sweep and the walk of a model of one's own hand each candidate to the screen they are given; the module
    builds no simulator: it names neither today's simulator nor the kernel."""
    tree = ast.parse(inspect.getsource(user_prior))
    named = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    named |= {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
                for alias in node.names}
    assert not named & {"make_user_simulator", "fused", "cpu_kernel"}, named & {"make_user_simulator", "fused",
                                                                               "cpu_kernel"}
    assert "registry" not in imported
