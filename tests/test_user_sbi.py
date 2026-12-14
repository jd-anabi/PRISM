"""The priors' sweep and fill, the box bijection, the checkpoint files' atomic save, the memory planner's budget and
the summary statistics' step: what stays of the end-to-end test of today's design, whose training, calibration and
inference went with its training engine, and whose simulator and solver went with its built-in models.
"""
import ast
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib                                                 # noqa: E402
matplotlib.use("Agg")

import torch                                                      # noqa: E402

from core import config                                           # noqa: E402
from tests._fixtures import code_only  # noqa: E402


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

    scalar = SummaryStatistics(x, dt)
    uniform = SummaryStatistics(x, torch.full((B,), dt))
    # Approximate, not exact: a float32 tensor cannot hold 1e-3 exactly, so the tensor path yields
    # 0.0010000000474974513 where the Python scalar is 0.001. That gap is the dtype, not the logic
    # (the previous .mean().item() had it too).
    assert abs(uniform.dt - scalar.dt) <= 1e-7 * scalar.dt, \
        f"a uniform dt tensor must match the scalar: {uniform.dt!r} vs {scalar.dt!r}"

    bad = torch.full((B,), dt)
    bad[2] = dt * 2.0
    try:
        SummaryStatistics(x, bad)
        raise AssertionError("a non-uniform per-sample dt must raise, but was accepted")
    except ValueError as e:
        assert "non-uniform" in str(e), f"unexpected message: {e}"


def test_box_roundtrip_never_yields_a_nonfinite_latent_target():
    """The latent training target must stay finite for ANY physical theta, however extreme.

    gen_training_data records theta_transform.inv(theta) as the flow's target. A non-finite one
    would NaN the NPE loss for a whole training round, and the data-side filter cannot see it
    (the corresponding data row stays perfectly finite).

    The invariant currently holds because torch's SigmoidTransform._inverse clamps its argument to
    [tiny, 1-eps], so even a theta sitting exactly on -- or outside -- a box bound inverts finitely.
    That is a property of TORCH, not of this repo, so it is pinned here: if a version bump or a
    transform-stack change removes it, this fires instead of a silently poisoned multi-hour run.
    Covers the linear box, the log box and out-of-box values.
    """
    from core.SBI.reparam import build_box_bijection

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


def test_the_local_sweep_is_not_pinned_to_the_cpu_in_any_prior():
    """THE FLOOD-FILL HAD BEEN ON THE CPU IN EVERY PRIOR while the global census ran on the GPU --
    which is backwards, because the flood-fill is the larger half of the work.

    ``_local_map`` was a @staticmethod in the priors of the models PRISM once shipped, so it could not see
    self.device even in principle, and every one of them opened by hardcoding torch.device('cpu').
    UserPrior's, the prior of a model of one's own, was an instance method and hardcoded it anyway. Measured on the real inner loop
    (1024 trajectories x 40,000 steps): 6.32 s per iteration on the CPU against 0.357 s on CUDA, a
    17.7x difference; end to end on a small build, 9.01 s -> 2.83 s.

    Asserted on PARSED source, never raw text -- see tests/_fixtures.code_only.
    """
    from core.SBI.Priors.user_prior import UserPrior as _UserPrior
    import inspect as _inspect

    for cls in (_UserPrior,):
        fn = cls.__dict__.get("_local_map")
        assert fn is not None, f"{cls.__name__} has no _local_map of its own"
        assert not isinstance(fn, staticmethod), (
            f"{cls.__name__}._local_map is a @staticmethod, so it cannot see self.sweep_device -- "
            f"that is how the CPU hardcode once survived in three priors at once")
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
    """A concrete prior whose shared walk can be driven with a stand-in stability test: the prior of a model of one's
    own of one variable, as a loaded model's spec carries it."""
    from types import SimpleNamespace
    from core.Models.user_model import parse_user_model
    from core.SBI.Priors.user_prior import UserPrior
    p = UserPrior(SimpleNamespace(n_vars=1, variables=[{"init": 0.0}],
                                  compiled=parse_user_model([{"name": "x", "drift": "-a*x", "D": "b"}])),
                  torch.float32, torch.device("cpu"))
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
    """One walk, the base prior's, serves every prior class, so the box check and the even spread cannot drift
    apart between them; each class supplies only its own simulation. A model of one's own's prior is the one class
    left."""
    from types import SimpleNamespace
    from core.Models.user_model import parse_user_model
    from core.SBI.Priors import prior as prior_mod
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
    for p in (user,):
        p.sweep_device = torch.device("cpu")
        out = p._local_map(t, seeds, 4, 2, 10, 0.01, 1, False, False, bounds)
        assert out == sorted(tuple(s) for s in seeds), type(p).__name__
    assert [s[0] for s in seen] == ["UserPrior"], seen
    assert all(s[1] == bounds and s[2] for s in seen), seen


def test_the_prior_sweep_constants_are_named_in_config():
    """The literals that used to be buried now have names, and the GUI binds to these."""
    for name in ("PRIOR_SWEEP_MAX_SETS", "PRIOR_SWEEP_STEP", "PRIOR_CLUSTER_MIN_SIZE", "PRIOR_CLUSTER_MIN_SAMPLES"):
        assert hasattr(config, name), f"config.{name} is missing; the GUI field has nothing to bind to"
    assert config.PRIOR_SWEEP_MAX_SETS == 175_000, "the historical max-sets value must be preserved"
    assert config.PRIOR_CLUSTER_MIN_SIZE == 50 and config.PRIOR_CLUSTER_MIN_SAMPLES == 10, (
        "HDBSCAN's two decide the GMM's component count, so changing their defaults changes what "
        "prior a default build produces -- keep them at the measured historical values")


def test_the_planner_budget_survives_an_unreadable_card():
    """Every OOM retry re-plans, so config.memory_budget_elements' driver reads run on a card that is
    already refusing service. Falling back to a small budget is the safe direction -- it makes the
    planner split more, which costs wall-clock and cannot lose data."""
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


# ── core/SBI speaks through logging ──────────────────────────────────────────────────────────────
def test_every_sbi_message_is_a_record_at_its_level_and_nothing_prints():
    """Standard logging for the memory planner and the prior's screen: each
    module's messages are logging calls on its own ``log = logging.getLogger(__name__)``, each at its own level --
    pinned here AS a table, one row per call, so a call added without a row, a row whose call went, or a level changed
    in passing fails by name. A record carries its own level to the window's pane, to the tool's stdout/stderr split
    and into the artifact's log.txt alike.

    Parsed, not grepped: each row matches a call's STATIC template -- an f-string's literal parts, "{}" for each field,
    "{name}" for a bare variable -- so a comment or docstring that quotes a message cannot satisfy it. Also pinned: no
    print() call is left in these modules."""
    import logging

    from core.SBI import memory as memory_mod
    from core.SBI.Priors import prior as prior_mod

    table = {
        memory_mod: (
            ("failed during recovery and was ignored", "WARNING"),
            ("is not a whole number of at least 1", "WARNING"),       # the memory lines' cadence, at import
            ("is not a number; ignoring it", "WARNING"),
            ("config.SIM_VRAM_CEILING_GIB is not a number; treating the ceiling as off", "WARNING"),
        ),
        prior_mod: (
            ("falling back to the CPU.", "WARNING"),
            ("No clusters found. Defaulting to 1 cluster", "WARNING"),
            ("clusters (in latent space)", "INFO"),
            ("[prior] stability sweep:", "INFO"),
            ("[prior] fill:", "INFO"),
        ),
    }
    assert sum(len(rows) for rows in table.values()) == 9

    def _template(node) -> str:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.JoinedStr):
            return "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
        if isinstance(node, ast.Name):
            return "{" + node.id + "}"
        return "{?}"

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

