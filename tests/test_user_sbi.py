"""Today's simulator and its solver, the priors' stability screens and fill, the box bijection and the simulation
set's checkpoint files: what stays of the end-to-end test of today's design, whose training, calibration and inference
went with its training engine.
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

import pytest  # noqa: E402
import torch                                                      # noqa: E402

from core import config, registry, cli                         # noqa: E402
from core.Solvers import sdeint as _sdeint_mod              # noqa: E402
from core.config import VALID_MODELS, VALID_LABELS               # noqa: E402
from tests._fixtures import code_only  # noqa: E402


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

    # Every call of the simulator in the program hands it a plan, but the prior's stability screens, which hand none:
    # the built-in models' priors' own. A call of the fused simulator's kernels (fused.simulate, cpu_kernel.simulate) is another
    # simulator's, which counts its own memory and takes no plan: the scan spares it, and the trainer's simulation call
    # holds one.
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
    assert len(screens) >= 5 and all(p.startswith("core/SBI/Priors/") for p, _ in screens), \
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
def test_dropping_the_graph_cache_is_available_and_empties_it():
    """The OOM path drops captured graphs because their memory lives in a PRIVATE pool that
    empty_cache() cannot reclaim -- and the halving retry that follows is about to capture ANOTHER
    at the reduced width, since the batch shape is part of the graph key."""
    _sdeint_mod._GRAPH_CACHE[("fake", (1, 2), 1, 50, "f32", "cuda", 0.1)] = {"graph": object()}
    assert len(_sdeint_mod._GRAPH_CACHE) >= 1
    dropped = _sdeint_mod.drop_graph_cache()
    assert dropped >= 1, "drop_graph_cache must report what it dropped"
    assert len(_sdeint_mod._GRAPH_CACHE) == 0, "the cache must be empty afterwards"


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


# ── core/SBI and the solver speak through logging ────────────────────────────────────────────────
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


def test_every_sbi_message_is_a_record_at_its_level_and_nothing_prints():
    """Standard logging for the memory planner, the truncation, the summaries, the prior's screen and the solver: each
    module's messages are logging calls on its own ``log = logging.getLogger(__name__)``, each at its own level --
    pinned here AS a table, one row per call, so a call added without a row, a row whose call went, or a level changed
    in passing fails by name. A record carries its own level to the window's pane, to the tool's stdout/stderr split
    and into the artifact's log.txt alike.

    Parsed, not grepped: each row matches a call's STATIC template -- an f-string's literal parts, "{}" for each field,
    "{name}" for a bare variable -- so a comment or docstring that quotes a message cannot satisfy it. Also pinned: no
    print() call is left in these modules."""
    import logging

    from core.SBI import memory as memory_mod, summaries, truncate
    from core.SBI.Priors import prior as prior_mod

    table = {
        memory_mod: (
            ("failed during recovery and was ignored", "WARNING"),
            ("is not a whole number of at least 1", "WARNING"),       # the memory lines' cadence, at import
            ("is not a number; ignoring it", "WARNING"),
            ("config.SIM_VRAM_CEILING_GIB is not a number; treating the ceiling as off", "WARNING"),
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
    assert sum(len(rows) for rows in table.values()) == 14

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
