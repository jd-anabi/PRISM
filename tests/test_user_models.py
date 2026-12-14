"""User-defined model tests: parser/codegen, forcing kinds, registry, persistence,
and the appearance: the palette and the sheet from the look's table, and the application's font.

WHAT THESE LOCK DOWN
    * The sympy parse -> torch compile path reproduces a hand-written model (HopfModel) numerically,
      rejects everything outside the locked-down namespace, and pins g = sqrt(2*D).
    * A recorded channel's expression, compiled over a model's names, is evaluated over a whole
      trajectory: a variable is its row, exactly; an intermediate is computed elementwise by the model's
      own function, only those the channel needs; a parameter holds for its row; and a name that is no
      variable, intermediate or parameter of the model is refused, keyed to the experiment.
    * pipeline.build_nondim_sin_force_tensor's refactor onto core/forcing.py stays NUMERICALLY
      IDENTICAL to the original math (SBI training data depends on it), and the new step/triangular/
      exponential kinds follow the same nondimensionalization.
    * registry appends user models WITHOUT moving the built-ins (positional VALID_LABELS consumers),
      and model_store's emitted bounds/cells/units triple round-trips through the untouched config path.
    * model_store reads the model file's versions 1 to 4 -- an older file checked by the rules it has
      always been checked by, then migrated in memory, nothing on disk rewritten; a version-4 file
      checked strictly -- and writes version 4; the builder opens a model that uses a part it cannot
      show yet read-only.

Round-trip tests write a throwaway model (name UMTEST*) into the real Resources tree and remove it in
a finally -- the exact code path the app takes, no path monkey-patching.

Run:  pytest tests/test_user_models.py
      (or just: pytest tests/test_user_models.py)
"""
import copy
import dataclasses
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # must precede any PySide6 import
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib                                                 # noqa: E402
matplotlib.use("Agg")                                            # match the app (core/gui/__main__.py forces it)

import numpy as np                                                # noqa: E402
import pytest                                                     # noqa: E402
import sympy                                                      # noqa: E402
import torch                                                      # noqa: E402
from PySide6.QtGui import QPalette                                # noqa: E402

from core import config, forcing, registry                        # noqa: E402
from core.Helpers import file_manager, model_store                # noqa: E402
from core.Models.hopf_model import HopfModel                      # noqa: E402
from core.Models.user_model import (ModelParseError, UserModel,   # noqa: E402
                                    compile_channel, parse_user_model)
from core.SBI import pipeline                                     # noqa: E402
from tests._fixtures import build_part, build_window, qt_app      # noqa: E402


def _remove_user_model(name: str):
    try:
        model_store.delete_user_model(name)
    except Exception:                                             # noqa: BLE001 -- cleanup best-effort
        pass
    registry.unregister(name)


# ── parser / codegen ─────────────────────────────────────────────────────────────────────────────
def test_user_model_parse_matches_hopf():
    """A typed Hopf reproduces HopfModel.f/g numerically, and D -> sqrt(2*D) pins the noise map."""
    compiled = parse_user_model([
        {"name": "x", "drift": "mu*x - y - (x - beta*y)*(x^2 + y^2)", "D": "sx^2/2"},
        {"name": "y", "drift": "x + mu*y - (beta*x + y)*(x^2 + y^2)", "D": "sy^2/2"},
    ])
    assert compiled.var_names == ["x", "y"]
    assert compiled.param_names == ["mu", "beta", "sx", "sy"]     # first-appearance order (ctor order)

    torch.manual_seed(0)
    batch = 4
    mu, beta = torch.rand(batch), torch.rand(batch)
    sx, sy = torch.rand(batch) + 0.1, torch.rand(batch) + 0.1
    force = torch.randn(batch, 2, 5)
    um = UserModel(compiled, (mu, beta, sx, sy), force, batch_size=batch)
    hm = HopfModel(mu, beta, sx, sy, force, batch_size=batch)
    x = torch.randn(batch, 2)
    for t in range(5):
        assert torch.allclose(um.f(x, t), hm.f(x, t), atol=1e-6)
    assert torch.allclose(um.g(), hm.g(), atol=1e-6)              # sqrt(2 * s^2/2) == s


def test_user_model_parser_rejects_bad_input():
    bad_definitions = (
        [{"name": "x", "drift": "__import__('os').system('x')", "D": "0"}],   # attribute/dunder
        [{"name": "x", "drift": "x.diff(x)", "D": "0"}],                      # attribute access
        [{"name": "x", "drift": "foo(x)", "D": "0"}],                         # unknown function
        [{"name": "x", "drift": "lambda: 1", "D": "0"}],                      # not an expression
        [{"name": "x", "drift": "a[0]", "D": "0"}],                           # brackets
        [{"name": "t", "drift": "-t", "D": "0"}],                             # reserved name
        [{"name": "x", "drift": "", "D": "0"}],                               # empty drift
    )
    for variables in bad_definitions:
        try:
            parse_user_model(variables)
        except ModelParseError:
            pass
        else:
            raise AssertionError(f"not rejected: {variables}")


def test_state_dependent_noise_detection_and_gx():
    """A D that references state -> state_dep_noise True, g(None)==None cache skipped, g(x)=sqrt(2 D(x))
    per column, and state_dep_drift=True integrates finitely. Additive models keep g() cached and
    x-invariant (backward compatible)."""
    # multiplicative: D = 0.5*x^2 -> g = sqrt(2*0.5*x^2) = |x|
    c = parse_user_model([{"name": "x", "drift": "-k*x", "D": "0.5*x^2"}])
    assert c.state_dep_noise is True and c.param_names == ["k"]
    m = UserModel(c, (torch.ones(3),), torch.zeros(3, 1, 4), batch_size=3)
    assert m._g is None                                              # nothing cached for state-dep
    xq = torch.tensor([[2.0], [3.0], [-4.0]])
    assert torch.allclose(m.g(xq)[:, 0], xq[:, 0].abs())
    # a transient negative D is clamped, never NaN
    cneg = parse_user_model([{"name": "x", "drift": "-x", "D": "x"}])   # D=x can go negative
    mneg = UserModel(cneg, (), torch.zeros(2, 1, 4), batch_size=2)
    assert torch.isfinite(mneg.g(torch.tensor([[-5.0], [5.0]]))).all()
    # euler runs finite under the state-dependent branch
    from core.Solvers import sdeint
    res = sdeint.Solver().euler(
        UserModel(c, (torch.ones(1),), torch.zeros(1, 1, 101), batch_size=1),
        torch.tensor([[0.1]]), torch.full((1, 1), 0.5 / 100), 101, state_dep_drift=True)
    assert torch.isfinite(res).all()

    # additive stays False + cached + x-invariant
    c2 = parse_user_model([{"name": "x", "drift": "-k*x", "D": "d0"}])
    assert c2.state_dep_noise is False
    m2 = UserModel(c2, (torch.ones(3), torch.full((3,), 0.02)), torch.zeros(3, 1, 4), batch_size=3)
    assert m2._g is not None and torch.allclose(m2.g(xq), m2.g())


def test_compiled_step_matches_eager():
    """The @torch.jit.script compiled_step (euler_compiled fast path) must reproduce the eager `euler`
    trajectory for additive AND state-dependent models -- same seed => same dW => identical math. Also:
    a model whose step wasn't built (None) exposes no compiled_step attr and falls back to eager."""
    from core.Models.user_model import build_compiled_step
    from core.Solvers import sdeint
    solver = sdeint.Solver()
    cases = [
        ([{"name": "x", "drift": "mu*x - x^3", "D": "d0"}], [0.5, 0.05], False),
        ([{"name": "x", "drift": "v", "D": "0"},
          {"name": "v", "drift": "-k*x - c*v", "D": "d0"}], [1.0, 0.2, 0.05], False),
        ([{"name": "x", "drift": "-k*x", "D": "0.5*x^2 + d0"}], [1.0, 0.01], True),
    ]
    for variables, pvals, sdd in cases:
        c = parse_user_model(variables)
        c.compiled_step_fn = build_compiled_step(c)
        assert c.compiled_step_fn is not None, variables
        n_vars, B = len(c.var_names), 5
        um = UserModel(c, tuple(torch.full((B,), v) for v in pvals), torch.zeros(B, n_vars, 50),
                       batch_size=B)
        assert hasattr(um, "compiled_step") and um.compiled_params() == um.params
        inits = torch.full((B, n_vars), 0.2)
        torch.manual_seed(3); a = solver.euler(um, inits, 0.25 / 49, 50, state_dep_drift=sdd)
        torch.manual_seed(3); b = solver.euler_compiled(um, inits, 0.25 / 49, 50, state_dep_drift=sdd)
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (variables, (a - b).abs().max().item())

    # No compiled step built -> no compiled_step attr -> __sols stays on eager euler (safe fallback).
    c0 = parse_user_model([{"name": "x", "drift": "-x", "D": "d0"}])   # compiled_step_fn stays None
    um0 = UserModel(c0, (torch.full((4,), 0.02),), torch.zeros(4, 1, 10), batch_size=4)
    assert not hasattr(um0, "compiled_step")
    assert torch.isfinite(solver.euler(um0, torch.zeros(4, 1), 0.05 / 9, 10)).all()


def test_a_user_model_takes_the_corrected_step_unless_a_noise_names_its_own_variable(monkeypatch):
    """A model of your own takes the corrected step unless the noise strength D of some variable names that
    variable itself: averaging such a noise over the step would integrate another equation than the one typed,
    so that model keeps the plain step. Read off the typed expressions when the model is parsed; a D that names
    another variable is fine. Simulator.simulate follows it, and a model that keeps the plain step has no
    compiled corrected step."""
    from core.Models.user_model import build_corrected_step
    from core.Simulator.user_simulator import UserSimulator
    from core.Solvers import sdeint

    cases = {
        "additive noise": ([{"name": "x", "drift": "-k*x", "D": "d0"}], True),
        "no noise": ([{"name": "x", "drift": "v", "D": "0"}, {"name": "v", "drift": "-k*x", "D": "0"}], True),
        "noise of another variable": ([{"name": "x", "drift": "v", "D": "0"},
                                       {"name": "v", "drift": "-k*x - c*v", "D": "d0*x^2"}], True),
        "noise of its own variable": ([{"name": "x", "drift": "-k*x", "D": "0.5*x^2 + d0"}], False),
        "one noise of its own variable": ([{"name": "x", "drift": "v", "D": "d0*x^2"},
                                           {"name": "v", "drift": "-k*x", "D": "d0"}], False),
    }
    calls = []
    real = sdeint.Solver

    class Recording:
        def __init__(self):
            self._real = real()

        def __getattr__(self, method):
            fn = getattr(self._real, method)

            def recorded(*a, **k):
                calls.append(method)
                return fn(*a, **k)
            return recorded

    monkeypatch.setattr(sdeint, "Solver", Recording)
    B, n = 3, 30
    for what, (variables, takes) in cases.items():
        c = parse_user_model(variables)
        assert c.self_dependent_noise is (not takes), what
        assert (build_corrected_step(c) is None) is (not takes), what
        params = torch.full((B, len(c.param_names)), 0.5)
        um = UserModel(c, torch.unbind(params, dim=1), torch.zeros(B, len(variables), 4), batch_size=B)
        assert um.admits_corrected_step is takes, what
        calls.clear()
        sim = UserSimulator(c, params, torch.zeros(B, len(variables), n), torch.full((B, len(variables)), 0.2),
                            torch.zeros(n), segs=1, batch_size=B)
        out = sim.simulate(state_dep_drift=c.state_dep_noise, plan=[(0, n - 1, 0.01)])
        assert torch.isfinite(out).all(), what
        assert calls == ["heun" if takes else "euler"], (what, calls)


def test_the_compiled_corrected_step_matches_the_eager_one():
    """The @torch.jit.script corrected step (the heun_compiled fast path) reproduces the eager corrected step under a
    changing drive, for additive noise and for a noise that depends on another variable: same seed => same dW =>
    the same arithmetic; the drive is read at each step's start and at its end in both."""
    from core.Models.user_model import build_corrected_step
    from core.Solvers import sdeint
    solver = sdeint.Solver()
    cases = [
        ([{"name": "x", "drift": "mu*x - x^3", "D": "d0"}], [0.5, 0.05], False),
        ([{"name": "x", "drift": "v", "D": "0"},
          {"name": "v", "drift": "-k*x - c*v", "D": "d0"}], [1.0, 0.2, 0.05], False),
        ([{"name": "x", "drift": "v", "D": "0"},
          {"name": "v", "drift": "-k*x - c*v", "D": "d0*x^2 + d1"}], [1.0, 0.2, 0.05, 0.01], True),
    ]
    T = 50
    for variables, pvals, sdd in cases:
        c = parse_user_model(variables)
        c.corrected_step_fn = build_corrected_step(c)
        assert c.corrected_step_fn is not None, variables
        n_vars, B = len(c.var_names), 5
        drive = (0.2 * torch.sin(torch.arange(T) * 0.3)).reshape(1, 1, T).repeat(B, n_vars, 1)
        um = UserModel(c, tuple(torch.full((B,), v) for v in pvals), drive, batch_size=B)
        assert hasattr(um, "compiled_corrected_step") and um.compiled_params() == um.params
        inits = torch.full((B, n_vars), 0.2)
        torch.manual_seed(3); a = solver.heun(um, inits, 0.25 / 49, T, state_dep_drift=sdd)
        torch.manual_seed(3); b = solver.heun_compiled(um, inits, 0.25 / 49, T, state_dep_drift=sdd)
        assert float((a[-1] - a[0]).abs().max()) > 1e-3, variables
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5), (variables, (a - b).abs().max().item())


# Two models that declare no intermediate and no entry point, and the source TorchScript prints for their two
# generated steps, recorded from the generators before either part existed.
_PINNED_STEP_MODELS = {
    "noise of another variable": [{"name": "x", "drift": "-k*x + y", "D": "d0"},
                                  {"name": "y", "drift": "x - y", "D": "0.5*x^2"}],
    "additive noise": [{"name": "x", "drift": "-k*x", "D": "d0"}],
}
_PINNED_PLAIN_STEPS = {
    "noise of another variable": """\
def _user_step(x: Tensor,
    force_step: Tensor,
    dW: Tensor,
    p0: Tensor,
    p1: Tensor,
    dt: Tensor,
    sqrt_dt: Tensor) -> Tensor:
  x0 = torch.select(torch.slice(x), 1, 0)
  x1 = torch.select(torch.slice(x), 1, 1)
  _0 = torch.add(x1, torch.mul(torch.mul(p0, -1.), x0))
  _1 = torch.select(torch.slice(force_step), 1, 0)
  dx0 = torch.add(_0, _1)
  _2 = torch.add(x0, torch.mul(x1, -1.))
  _3 = torch.select(torch.slice(force_step), 1, 1)
  dx1 = torch.add(_2, _3)
  drift = torch.stack([dx0, dx1], 1)
  _4 = torch.mul(p1, 2.)
  _5 = torch.zeros_like(torch.select(torch.slice(x), 1, 0))
  g0 = torch.sqrt(torch.clamp(torch.add(_4, _5), 0.))
  _6 = torch.mul(torch.mul(torch.pow(x0, 2.), 0.5), 2.)
  _7 = torch.zeros_like(torch.select(torch.slice(x), 1, 0))
  g1 = torch.sqrt(torch.clamp(torch.add(_6, _7), 0.))
  g = torch.stack([g0, g1], -1)
  _8 = torch.add(torch.add(x, torch.mul(drift, dt)), torch.mul(torch.mul(g, dW), sqrt_dt))
  return _8
""",
    "additive noise": """\
def _user_step(x: Tensor,
    force_step: Tensor,
    dW: Tensor,
    p0: Tensor,
    p1: Tensor,
    dt: Tensor,
    sqrt_dt: Tensor) -> Tensor:
  x0 = torch.select(torch.slice(x), 1, 0)
  _0 = torch.mul(torch.mul(p0, -1.), x0)
  _1 = torch.select(torch.slice(force_step), 1, 0)
  dx0 = torch.add(_0, _1)
  drift = torch.stack([dx0], 1)
  _2 = torch.mul(p1, 2.)
  _3 = torch.zeros_like(torch.select(torch.slice(x), 1, 0))
  g0 = torch.sqrt(torch.add(_2, _3))
  g = torch.stack([g0], -1)
  _4 = torch.add(torch.add(x, torch.mul(drift, dt)), torch.mul(torch.mul(g, dW), sqrt_dt))
  return _4
""",
}
_PINNED_CORRECTED_STEPS = {
    "noise of another variable": """\
def _user_corrected_step(x: Tensor,
    force_now: Tensor,
    force_next: Tensor,
    dW: Tensor,
    p0: Tensor,
    p1: Tensor,
    dt: Tensor,
    sqrt_dt: Tensor) -> Tensor:
  x0 = torch.select(torch.slice(x), 1, 0)
  x1 = torch.select(torch.slice(x), 1, 1)
  _0 = torch.add(x1, torch.mul(torch.mul(p0, -1.), x0))
  _1 = torch.select(torch.slice(force_now), 1, 0)
  dx0 = torch.add(_0, _1)
  _2 = torch.add(x0, torch.mul(x1, -1.))
  _3 = torch.select(torch.slice(force_now), 1, 1)
  dx1 = torch.add(_2, _3)
  drift = torch.stack([dx0, dx1], 1)
  _4 = torch.mul(p1, 2.)
  _5 = torch.zeros_like(torch.select(torch.slice(x), 1, 0))
  g0 = torch.sqrt(torch.clamp(torch.add(_4, _5), 0.))
  _6 = torch.mul(torch.mul(torch.pow(x0, 2.), 0.5), 2.)
  _7 = torch.zeros_like(torch.select(torch.slice(x), 1, 0))
  g1 = torch.sqrt(torch.clamp(torch.add(_6, _7), 0.))
  g = torch.stack([g0, g1], -1)
  e0 = torch.mul(torch.mul(g, dW), sqrt_dt)
  xp = torch.add(torch.add(x, torch.mul(drift, dt)), e0)
  x00 = torch.select(torch.slice(xp), 1, 0)
  x10 = torch.select(torch.slice(xp), 1, 1)
  _8 = torch.add(x10, torch.mul(torch.mul(p0, -1.), x00))
  _9 = torch.select(torch.slice(force_next), 1, 0)
  dx00 = torch.add(_8, _9)
  _10 = torch.add(x00, torch.mul(x10, -1.))
  _11 = torch.select(torch.slice(force_next), 1, 1)
  dx10 = torch.add(_10, _11)
  drift_end = torch.stack([dx00, dx10], 1)
  _12 = torch.mul(p1, 2.)
  _13 = torch.zeros_like(torch.select(torch.slice(xp), 1, 0))
  g00 = torch.sqrt(torch.clamp(torch.add(_12, _13), 0.))
  _14 = torch.mul(torch.mul(torch.pow(x00, 2.), 0.5), 2.)
  _15 = torch.zeros_like(torch.select(torch.slice(xp), 1, 0))
  g10 = torch.sqrt(torch.clamp(torch.add(_14, _15), 0.))
  g_end = torch.stack([g00, g10], -1)
  _16 = torch.mul(torch.add(drift, drift_end), 0.5)
  _17 = torch.add(x, torch.mul(_16, dt))
  _18 = torch.mul(torch.mul(g_end, dW), sqrt_dt)
  _19 = torch.add(_17, torch.mul(torch.add(e0, _18), 0.5))
  return _19
""",
    "additive noise": """\
def _user_corrected_step(x: Tensor,
    force_now: Tensor,
    force_next: Tensor,
    dW: Tensor,
    p0: Tensor,
    p1: Tensor,
    dt: Tensor,
    sqrt_dt: Tensor) -> Tensor:
  x0 = torch.select(torch.slice(x), 1, 0)
  _0 = torch.mul(torch.mul(p0, -1.), x0)
  _1 = torch.select(torch.slice(force_now), 1, 0)
  dx0 = torch.add(_0, _1)
  drift = torch.stack([dx0], 1)
  _2 = torch.mul(p1, 2.)
  _3 = torch.zeros_like(torch.select(torch.slice(x), 1, 0))
  g0 = torch.sqrt(torch.add(_2, _3))
  g = torch.stack([g0], -1)
  e0 = torch.mul(torch.mul(g, dW), sqrt_dt)
  xp = torch.add(torch.add(x, torch.mul(drift, dt)), e0)
  x00 = torch.select(torch.slice(xp), 1, 0)
  _4 = torch.mul(torch.mul(p0, -1.), x00)
  _5 = torch.select(torch.slice(force_next), 1, 0)
  dx00 = torch.add(_4, _5)
  drift_end = torch.stack([dx00], 1)
  _6 = torch.mul(p1, 2.)
  _7 = torch.zeros_like(torch.select(torch.slice(xp), 1, 0))
  g00 = torch.sqrt(torch.add(_6, _7))
  g_end = torch.stack([g00], -1)
  _8 = torch.mul(torch.add(drift, drift_end), 0.5)
  _9 = torch.add(x, torch.mul(_8, dt))
  _10 = torch.mul(torch.mul(g_end, dW), sqrt_dt)
  _11 = torch.add(_9, torch.mul(torch.add(e0, _10), 0.5))
  return _11
""",
}


def test_the_generated_steps_of_a_model_without_the_new_parts_are_unchanged():
    """A model that declares no intermediate and no entry point compiles to the steps it compiled to before either
    was added: the source TorchScript prints for its plain step and for its corrected step equals the literal
    recorded from the generators as they stood, for a model whose noise depends on the state but on no variable's
    own and for one whose noise is additive. So every model saved before the two parts existed runs the same
    arithmetic, in the same order, with its drive added after each drift as before."""
    from core.Models.user_model import build_compiled_step, build_corrected_step
    for what, variables in _PINNED_STEP_MODELS.items():
        compiled = parse_user_model(variables)
        assert build_compiled_step(compiled).code == _PINNED_PLAIN_STEPS[what], what
        assert build_corrected_step(compiled).code == _PINNED_CORRECTED_STEPS[what], what


# ── intermediates, entry points, derived scales and constants ───────────────────────────────────────
# The typed three-variable hair-bundle model's texts, as its model file declares them: the bundle x, the motor xa
# and the calcium c; the channels' energy factor a, their open probability p and the gating-spring extension x_gs;
# the one force F, scaled by f_scale or, failing that, by the force the bath temperature T derives.
_HAIR_BUNDLE_VARIABLES = [
    {"name": "x", "drift": "-(x_gs + k*x) + F", "D": "1/(n*beta)"},
    {"name": "xa", "drift": "(x_gs - f_max*(1 - s*c))/lam", "D": "temp/(n*beta*lam)"},
    {"name": "c", "drift": "(p - c)/tau", "D": "tau_c*p*(1 - p)/(n*tau^2)"},
]
_HAIR_BUNDLE_INTERMEDIATES = [
    {"name": "a", "expr": "exp(delta_E + beta/2)"},
    {"name": "p", "expr": "1/(1 + a*exp(-beta*(x - xa)))"},
    {"name": "x_gs", "expr": "x - xa - p"},
]
_HAIR_BUNDLE_ENTRY_POINTS = [
    {"name": "F", "unit": "N", "scale": "f_scale",
     "derived": {"expr": "n*beta*k_B*T/x_scale", "inputs": {"T": "K"}}},
]
_HAIR_BUNDLE_CONSTANTS = {"k_B": {"value": 1.380649e-23, "unit": "J/K"}}


def _hair_bundle(**changes):
    """The compiled hair-bundle model, any of its four parts (variables, intermediates, entry_points, constants)
    replaced by ``changes``. Each part is copied, so that no compilation can reach another test's texts."""
    parts = {"variables": _HAIR_BUNDLE_VARIABLES, "intermediates": _HAIR_BUNDLE_INTERMEDIATES,
             "entry_points": _HAIR_BUNDLE_ENTRY_POINTS, "constants": _HAIR_BUNDLE_CONSTANTS}
    parts.update(changes)
    parts = copy.deepcopy(parts)
    return parse_user_model(parts["variables"], parts["intermediates"], parts["entry_points"], parts["constants"])


def _force_entry(expr, unit="N", inputs=None):
    """The hair bundle's entry point F with its derived scale written as ``expr``."""
    return [{"name": "F", "unit": unit, "scale": "f_scale",
             "derived": {"expr": expr, "inputs": {"T": "K"} if inputs is None else inputs}}]


# A model with two entry points on the default scale: F, which two drifts name (as F/m and as -F), and G.
_TWO_ENTRY_VARIABLES = [{"name": "x", "drift": "v", "D": "0"},
                        {"name": "v", "drift": "-k*x - c*v + F/m", "D": "d0"},
                        {"name": "y", "drift": "-y - F + G", "D": "d0"}]
_TWO_ENTRY_POINTS = [{"name": "F"}, {"name": "G"}]


def test_intermediates_are_evaluated_in_order_and_feed_drifts_and_noise():
    """Each intermediate is evaluated in its declared order, from the state, the parameters and the intermediates
    listed before it, and the drifts and the noise strengths read them: at random states, a model's drift and noise
    equal those of the same model with every intermediate written out by hand where it is named. The hair bundle
    chains three (p reads a, x_gs reads p) and drives through an entry point; the second model chains two, keeps
    one drive channel per variable, and its noises read both."""
    f64 = torch.float64
    p = "(1/(1 + exp(delta_E + beta/2)*exp(-beta*(x - xa))))"
    x_gs = f"(x - xa - {p})"
    r = "(1/(1 + exp(-x)))"
    q = f"(a*{r}*(1 - {r}) + y)"
    cases = {
        "the hair bundle": (
            _hair_bundle(),
            parse_user_model([{"name": "x", "drift": f"-({x_gs} + k*x) + F", "D": "1/(n*beta)"},
                              {"name": "xa", "drift": f"({x_gs} - f_max*(1 - s*c))/lam", "D": "temp/(n*beta*lam)"},
                              {"name": "c", "drift": f"({p} - c)/tau", "D": f"tau_c*{p}*(1 - {p})/(n*tau^2)"}],
                             (), [{"name": "F"}])),
        "a chain of two": (
            parse_user_model([{"name": "x", "drift": "-k*x + q", "D": "d0*r"},
                              {"name": "y", "drift": "x - y*r", "D": "0.5*q^2"}],
                             [{"name": "r", "expr": "1/(1 + exp(-x))"}, {"name": "q", "expr": "a*r*(1 - r) + y"}]),
            parse_user_model([{"name": "x", "drift": f"-k*x + {q}", "D": f"d0*{r}"},
                              {"name": "y", "drift": f"x - y*{r}", "D": f"0.5*{q}^2"}])),
    }
    for what, (model, by_hand) in cases.items():
        assert sorted(model.param_names) == sorted(by_hand.param_names), what
        generator = torch.Generator().manual_seed(0)      # its own: torch's global stream is never seeded here
        B, T = 6, 4
        value = {name: torch.rand(B, generator=generator, dtype=f64) + 0.5 for name in model.param_names}
        force = torch.randn(B, model.n_drive_channels, T, generator=generator, dtype=f64)
        um = UserModel(model, tuple(value[n] for n in model.param_names), force, batch_size=B, dtype=f64)
        hm = UserModel(by_hand, tuple(value[n] for n in by_hand.param_names), force, batch_size=B, dtype=f64)
        for t in range(T):
            state = torch.randn(B, len(model.var_names), generator=generator, dtype=f64)
            assert torch.allclose(um.f(state, t), hm.f(state, t), rtol=0, atol=1e-12), (what, t)
            assert torch.allclose(um.g(state), hm.g(state), rtol=0, atol=1e-12), (what, t)


def test_an_intermediate_may_use_only_those_listed_before_it():
    """An intermediate reads the state, the parameters and the intermediates listed before it, so that no cycle can
    be written: one that names an intermediate listed after it, or itself, is refused, the message naming both."""
    variables = [{"name": "x", "drift": "-k*x + p", "D": "d0"}, {"name": "xa", "drift": "x_gs - xa", "D": "d0"}]
    with pytest.raises(ModelParseError) as later:
        parse_user_model(variables, [{"name": "p", "expr": "x_gs/2"}, {"name": "x_gs", "expr": "x - xa"}])
    assert "'p'" in str(later.value) and "'x_gs'" in str(later.value), later.value
    with pytest.raises(ModelParseError) as itself:
        parse_user_model([{"name": "x", "drift": "-k*x + a", "D": "d0"}], [{"name": "a", "expr": "a + 1"}])
    assert str(itself.value).count("'a'") == 2, itself.value
    # the same two in the order that reads each from those before it compile
    parse_user_model(variables, [{"name": "x_gs", "expr": "x - xa"}, {"name": "p", "expr": "x_gs/2"}])


def test_an_intermediate_that_nothing_reads_is_refused():
    """An intermediate is there to be read. One that no drift, no noise strength and no intermediate listed after it
    reads, directly or through another, would change nothing, and a parameter that it alone names would still be a
    column of the bounds file, which a training would infer to no purpose. So it is refused when the model is
    compiled, the message naming it: q = mu*2, which nothing reads; q again, read only by r, which nothing reads, both
    named; and q read by a drift that cancels it out. Read by a drift, by a noise strength, or by a later intermediate
    that is read, the same intermediate compiles, its parameter a column."""
    variables = [{"name": "x", "drift": "-k*x", "D": "d0"}]
    with pytest.raises(ModelParseError) as unread:
        parse_user_model(variables, [{"name": "q", "expr": "mu*2"}])
    assert "'q'" in str(unread.value), unread.value
    with pytest.raises(ModelParseError) as through_another:
        parse_user_model(variables, [{"name": "q", "expr": "mu*2"}, {"name": "r", "expr": "q + x"}])
    assert "'q'" in str(through_another.value) and "'r'" in str(through_another.value), through_another.value
    with pytest.raises(ModelParseError) as cancelled:
        parse_user_model([{"name": "x", "drift": "-k*x + q - q", "D": "d0"}], [{"name": "q", "expr": "mu*x"}])
    assert "'q'" in str(cancelled.value), cancelled.value

    read = {
        "by a drift": ([{"name": "x", "drift": "-k*x + q", "D": "d0"}], [{"name": "q", "expr": "mu*2"}]),
        "by a noise strength": ([{"name": "x", "drift": "-k*x", "D": "d0*q"}], [{"name": "q", "expr": "mu^2"}]),
        "by a later one that is read": ([{"name": "x", "drift": "-k*x + r", "D": "d0"}],
                                        [{"name": "q", "expr": "mu*2"}, {"name": "r", "expr": "q*x"}]),
    }
    for how, (texts, intermediates) in read.items():
        assert parse_user_model(texts, intermediates).param_names == ["k", "d0", "mu"], how


def test_a_name_may_be_used_only_once():
    """A name means one thing in a model: an intermediate named like a variable, an entry point named like an
    intermediate, a constant named like the input of a derived scale, and an entry point named x_scale, the
    model's length scale, are each refused, the message naming the name."""
    with pytest.raises(ModelParseError) as like_a_variable:
        parse_user_model([{"name": "x", "drift": "-k*x", "D": "d0"}], [{"name": "x", "expr": "2*k"}])
    assert "'x'" in str(like_a_variable.value), like_a_variable.value
    with pytest.raises(ModelParseError) as like_an_intermediate:
        parse_user_model([{"name": "x", "drift": "-k*x + q", "D": "d0"}], [{"name": "q", "expr": "2*x"}],
                         [{"name": "q"}])
    assert "'q'" in str(like_an_intermediate.value), like_an_intermediate.value
    with pytest.raises(ModelParseError) as like_an_input:
        _hair_bundle(constants={**_HAIR_BUNDLE_CONSTANTS, "T": {"value": 300.0, "unit": "K"}})
    assert "'T'" in str(like_an_input.value), like_an_input.value
    with pytest.raises(ModelParseError) as the_length_scale:
        parse_user_model([{"name": "x", "drift": "-k*x + x_scale", "D": "d0"}], (), [{"name": "x_scale"}])
    assert "'x_scale'" in str(the_length_scale.value), the_length_scale.value


def test_entry_points_may_share_a_scale_or_an_input_they_declare_alike():
    """Several entry points may share a scale, or an input of their derived scales, when they declare it alike: a
    shared scale with the same unit and the same derived form (the same expression and inputs, or none at all), a
    shared input with the same unit. Two forces on one force scale compile, the derived form written either way
    round. Declared otherwise, a shared scale or input is refused, the message naming it and both entry points. A
    name still never names two kinds of thing: a scale named like a parameter, an input named like an intermediate
    and a scale named like an input are each refused, the message naming it."""
    variables = [{"name": "x", "drift": "-k*x + F", "D": "1/(n*beta)"},
                 {"name": "y", "drift": "-y + G - q", "D": "1/(n*beta)"}]
    intermediates = [{"name": "q", "expr": "x*y"}]

    def force(name, unit="N", scale="f_scale", expr="n*beta*k_B*T/x_scale", inputs=None):
        entry = {"name": name, "unit": unit, "scale": scale}
        if expr is not None:
            entry["derived"] = {"expr": expr, "inputs": {"T": "K"} if inputs is None else inputs}
        return entry

    def compile_with(*entries, constants=_HAIR_BUNDLE_CONSTANTS):
        return parse_user_model(*copy.deepcopy((variables, intermediates, list(entries), constants)))

    alike = compile_with(force("F"), force("G"))
    assert [entry.scale for entry in alike.entry_points] == ["f_scale", "f_scale"]
    assert alike.entry_points[0].derived == alike.entry_points[1].derived
    compile_with(force("F"), force("G", expr="beta*n*T*k_B/x_scale"))           # the same expression, reordered
    compile_with(force("F", expr=None), force("G", expr=None), constants=None)  # both without a derived form
    compile_with(force("F"), force("G", scale="g_scale", expr="2*n*beta*k_B*T/x_scale"))   # one input, two scales

    otherwise = {
        "another unit": (force("F"), force("G", unit="pN")),
        "no derived form": (force("F"), force("G", expr=None)),
        "another expression": (force("F"), force("G", expr="2*n*beta*k_B*T/x_scale")),
        "other inputs": (force("F"), force("G", inputs={"T": "K", "U": "K"})),
        "another unit for the input": (force("F"), force("G", scale="g_scale", expr="2*n*beta*k_B*T/x_scale",
                                                        inputs={"T": "degC"})),
    }
    for what, entries in otherwise.items():
        with pytest.raises(ModelParseError) as refused:
            compile_with(*entries)
        shared = "T" if what == "another unit for the input" else "f_scale"
        assert all(f"'{name}'" in str(refused.value) for name in (shared, "F", "G")), (what, refused.value)

    kinds = {
        "k": (force("F", scale="k"), force("G")),
        "q": (force("F", expr="n*beta*k_B*q/x_scale", inputs={"q": "K"}), force("G")),
        "T": (force("F"), force("G", scale="T", expr=None)),
    }
    for name, entries in kinds.items():
        with pytest.raises(ModelParseError) as clash:
            compile_with(*entries)
        assert f"'{name}'" in str(clash.value), (name, clash.value)


def test_entry_points_appear_only_in_drifts():
    """A drive enters a model only through its drifts: an entry point named in a noise strength or in an
    intermediate is refused, the message naming it and the noise strength or the intermediate that names it, and so
    is one that no drift names, the message naming it."""
    with pytest.raises(ModelParseError) as in_a_noise:
        parse_user_model([{"name": "x", "drift": "-k*x + F", "D": "d0*F"}], (), [{"name": "F"}])
    assert "'F'" in str(in_a_noise.value) and "D of x" in str(in_a_noise.value), in_a_noise.value
    with pytest.raises(ModelParseError) as in_an_intermediate:
        parse_user_model([{"name": "x", "drift": "-k*x + q + F", "D": "d0"}], [{"name": "q", "expr": "x + F"}],
                         [{"name": "F"}])
    assert "'F'" in str(in_an_intermediate.value) and "Intermediate 'q'" in str(in_an_intermediate.value), (
        in_an_intermediate.value)
    with pytest.raises(ModelParseError) as in_no_drift:
        parse_user_model([{"name": "x", "drift": "-k*x + F", "D": "d0"}], (), [{"name": "F"}, {"name": "G"}])
    assert "'G'" in str(in_no_drift.value), in_no_drift.value


def test_constants_appear_only_in_derived_scales():
    """A constant (Boltzmann's, say) belongs to the physical units a derived scale is computed in, never to the
    non-dimensional equations: one named in a drift is refused, the message naming it and the drift, and so is a
    declared constant that no derived scale uses, the message naming it."""
    with pytest.raises(ModelParseError) as in_a_drift:
        _hair_bundle(variables=[{**v, "drift": v["drift"] + " + k_B"} if v["name"] == "x" else v
                                for v in _HAIR_BUNDLE_VARIABLES])
    assert "'k_B'" in str(in_a_drift.value) and "dx/dt" in str(in_a_drift.value), in_a_drift.value
    with pytest.raises(ModelParseError) as unused:
        parse_user_model([{"name": "x", "drift": "-k*x + F", "D": "d0"}], (), [{"name": "F"}],
                         {"k_B": {"value": 1.380649e-23, "unit": "J/K"}})
    assert "'k_B'" in str(unused.value), unused.value


def test_a_derived_scale_names_only_parameters_scales_inputs_and_constants():
    """A derived scale is computed from the box and the constants alone: the model's parameters, x_scale, t_scale,
    its own inputs and the constants. A name it does not know is refused, and so is a variable; and a model with a
    parameter named x_scale cannot use that name in a derived scale, where it would mean two things."""
    _hair_bundle()                                                # the declared scale compiles
    with pytest.raises(ModelParseError) as unknown:
        _hair_bundle(entry_points=_force_entry("n*beta*k_B*Q/x_scale"))
    assert "'Q'" in str(unknown.value), unknown.value
    with pytest.raises(ModelParseError) as a_variable:
        _hair_bundle(entry_points=_force_entry("x*k_B*T/x_scale"))
    assert "'x'" in str(a_variable.value), a_variable.value
    with pytest.raises(ModelParseError) as ambiguous:
        parse_user_model([{"name": "x", "drift": "-x_scale*x + F", "D": "d0"}], (), _force_entry("k_B*T/x_scale"),
                         _HAIR_BUNDLE_CONSTANTS)
    assert "'x_scale'" in str(ambiguous.value), ambiguous.value


def test_a_derived_scale_must_have_its_entry_points_dimension():
    """A derived scale is checked against its entry point's unit when the model is compiled, the parameters
    dimensionless, x_scale a length, t_scale a time, and the inputs and constants as declared. n*beta*k_B*T is an
    energy, not a force: it is refused with both dimensions named, rather than left to scale every drive by the
    length scale's magnitude. With /x_scale it is a force: it compiles, and its function computes it from the
    values it is handed, the constant's among them; one left out is refused, never filled in from the model file,
    whose units need not be those the caller computes in. A unit pint cannot read is refused, and named."""
    with pytest.raises(ModelParseError) as energy:
        _hair_bundle(entry_points=_force_entry("n*beta*k_B*T"))
    message = str(energy.value)
    assert "[mass] * [length] ** 2 / [time] ** 2" in message, message        # an energy
    assert "[mass] * [length] / [time] ** 2" in message, message             # a force

    compiled = _hair_bundle()
    (entry,) = compiled.entry_points
    assert (entry.name, entry.unit, entry.scale, entry.inputs) == ("F", "N", "f_scale", {"T": "K"})
    assert compiled.constants == {"k_B": (1.380649e-23, "J/K")}
    f64 = torch.float64
    n, beta = torch.tensor([50.0, 20.0], dtype=f64), torch.tensor([14.1, 7.0], dtype=f64)
    temp, length = torch.tensor([300.0, 290.0], dtype=f64), torch.tensor([62.14e-9, 50e-9], dtype=f64)
    k_b = 1.380649e-23
    got = entry.derived_fn({"n": n, "beta": beta, "T": temp, "x_scale": length, "k_B": k_b})
    assert torch.allclose(got, n * beta * k_b * temp / length, rtol=1e-12, atol=0), got
    with pytest.raises(KeyError, match="k_B"):
        entry.derived_fn({"n": n, "beta": beta, "T": temp, "x_scale": length})

    with pytest.raises(ModelParseError) as unit:
        _hair_bundle(entry_points=_force_entry("n*beta*k_B*T/x_scale", unit="furlongz"))
    assert "'furlongz'" in str(unit.value), unit.value
    with pytest.raises(ModelParseError) as input_unit:
        _hair_bundle(entry_points=_force_entry("n*beta*k_B*T/x_scale", inputs={"T": "kelvinz"}))
    assert "'kelvinz'" in str(input_unit.value), input_unit.value
    with pytest.raises(ModelParseError) as constant_unit:
        _hair_bundle(constants={"k_B": {"value": 1.380649e-23, "unit": "J/kelvinz"}})
    assert "'J/kelvinz'" in str(constant_unit.value), constant_unit.value


def test_a_temperature_input_of_a_derived_scale_is_declared_in_kelvin():
    """A derived scale reads its inputs from the bounds file as they stand, in the cell's units, and a cell's
    temperature is always in kelvin. A temperature input declared in any other unit, mK, degC or degF, would put every
    drive on its entry point off by the ratio or the offset between the two, with no error: it is refused when the
    model is compiled, the message naming the entry point, the input and the unit. Declared in K, or in kelvin, it
    compiles, as declared."""
    for unit in ("mK", "degC", "degF"):
        with pytest.raises(ModelParseError) as refused:
            _hair_bundle(entry_points=_force_entry("n*beta*k_B*T/x_scale", inputs={"T": unit}))
        said = str(refused.value)
        assert all(needle in said for needle in ("'F'", "'T'", f"in {unit}")), said
    for unit in ("K", "kelvin"):
        (entry,) = _hair_bundle(entry_points=_force_entry("n*beta*k_B*T/x_scale", inputs={"T": unit})).entry_points
        assert entry.inputs == {"T": unit}, unit


def test_parameter_order_is_the_variables_then_the_intermediates():
    """The parameters are ordered by first appearance in the variables' texts (each drift, then its noise, in
    declared order), and then in the intermediates' expressions, in their order: delta_E, which only the first
    intermediate names, comes last. A model without intermediates keeps the order it always had."""
    assert _hair_bundle().param_names == ["k", "n", "beta", "f_max", "s", "lam", "temp", "tau", "tau_c", "delta_E"]
    plain = parse_user_model([{"name": "x", "drift": "-k*x + b*y", "D": "d0"},
                              {"name": "y", "drift": "c - y", "D": "a*x^2"}])
    assert plain.param_names == ["k", "b", "d0", "c", "a"]


def test_noise_read_through_intermediates_sets_the_noise_flags():
    """A noise strength depends on the state, and on its own variable, through the intermediates it names, however
    deep: one naming an intermediate that depends on x is state-dependent; one that depends on its own variable
    through two intermediates keeps the plain step; and the hair bundle's, whose channel noise reads the open
    probability of the bundle and the motor, is state-dependent but depends on no variable's own."""
    another = parse_user_model([{"name": "x", "drift": "v", "D": "0"}, {"name": "v", "drift": "-k*x", "D": "q"}],
                               [{"name": "q", "expr": "d0*x^2"}])
    assert another.state_dep_noise and not another.self_dependent_noise
    its_own = parse_user_model([{"name": "x", "drift": "-k*x", "D": "w"}],
                               [{"name": "q", "expr": "d0*x^2"}, {"name": "w", "expr": "q + d1"}])
    assert its_own.state_dep_noise and its_own.self_dependent_noise
    hair_bundle = _hair_bundle()
    assert hair_bundle.state_dep_noise and not hair_bundle.self_dependent_noise


def test_the_additive_noise_cache_reads_the_noise_through_its_intermediates():
    """A noise strength that reads no state once its intermediates are written out in their places is additive, and
    its amplitude is computed once, for every step, from that written-out noise: the expression the flag that chose
    it was read from. Computed from the noise as typed, at a zero state, an intermediate that reads the state would be
    evaluated where it may have no value: D = d0 + q - r, with q and r both 1/x, is d0 written out, and additive, but
    q - r at x = 0 is inf - inf. The eager model caches sqrt(2 d0), and the generated step, which evaluates the noise
    as typed at the state, takes the eager model's step at the states here, each one where the noise as typed has a
    value: the computer and the card compute one noise wherever the noise as typed has a value, and at x = 0, where it
    has none, the card's would be no number."""
    from core.Models.user_model import build_compiled_step
    f64 = torch.float64
    compiled = parse_user_model([{"name": "x", "drift": "-k*x", "D": "d0 + q - r"}],
                                [{"name": "q", "expr": "1/x"}, {"name": "r", "expr": "1/x"}])
    assert compiled.param_names == ["k", "d0"] and not compiled.state_dep_noise
    B = 4
    k, d0 = torch.full((B,), 0.8, dtype=f64), torch.tensor([0.01, 0.02, 0.05, 0.1], dtype=f64)
    um = UserModel(compiled, (k, d0), torch.zeros(B, 1, 2, dtype=f64), batch_size=B, dtype=f64)
    torch.testing.assert_close(um.g()[:, 0], torch.sqrt(2.0 * d0), rtol=1e-15, atol=0.0)

    plain = build_compiled_step(compiled)
    assert plain is not None
    x = torch.tensor([[0.5], [-1.2], [2.0], [0.7]], dtype=f64)
    dW = torch.tensor([[0.3], [-0.4], [1.1], [-2.0]], dtype=f64)
    dt = torch.full((B, 1), 1e-3, dtype=f64)
    got = plain(x, torch.zeros(B, 1, dtype=f64), dW, *um.compiled_params(), dt, dt.sqrt())
    want = x + um.f(x, 0) * dt + um.g(x) * dW * dt.sqrt()
    torch.testing.assert_close(got, want, rtol=1e-12, atol=0.0)


def test_a_model_with_entry_points_reads_its_drive_where_the_drifts_name_it():
    """A model with entry points takes one drive channel per entry point, in declared order, read where the drifts
    name it, and adds nothing after a drift: F, named in two drifts as F/m and -F, reads channel 0, and G channel 1.
    A drive as wide as the variables, which a model without entry points takes, is refused."""
    compiled = parse_user_model(_TWO_ENTRY_VARIABLES, (), _TWO_ENTRY_POINTS)
    assert compiled.entry_names == ["F", "G"] and not compiled.implicit_drive
    assert compiled.n_drive_channels == 2
    assert compiled.param_names == ["k", "c", "m", "d0"]
    generator = torch.Generator().manual_seed(1)          # its own: torch's global stream is never seeded here
    B, T = 4, 5
    k, c, m, d0 = (torch.rand(B, generator=generator) + 0.5 for _ in range(4))
    force = torch.randn(B, 2, T, generator=generator)
    um = UserModel(compiled, (k, c, m, d0), force, batch_size=B)
    for t in range(T):
        state = torch.randn(B, 3, generator=generator)
        x, v, y = state[:, 0], state[:, 1], state[:, 2]
        F, G = force[:, 0, t], force[:, 1, t]
        want = torch.stack([v, -k * x - c * v + F / m, -y - F + G], dim=1)
        assert torch.allclose(um.f(state, t), want, atol=1e-6), t
    with pytest.raises(ValueError):
        UserModel(compiled, (k, c, m, d0), torch.zeros(B, 3, T), batch_size=B)


def test_a_model_without_entry_points_keeps_one_drive_channel_per_variable():
    """A model that declares no entry point keeps the drive it always had, the one chi mode fills: one channel per
    variable, added after that variable's drift, whether the model has intermediates or not."""
    cases = {
        "without intermediates": (
            parse_user_model([{"name": "x", "drift": "-k*x + y", "D": "d0"},
                              {"name": "y", "drift": "x - y", "D": "0"}]),
            lambda k, x, y: (-k * x + y, x - y)),
        "with an intermediate": (
            parse_user_model([{"name": "x", "drift": "-k*x + q", "D": "d0"},
                              {"name": "y", "drift": "x - q", "D": "0"}],
                             [{"name": "q", "expr": "y^2"}]),
            lambda k, x, y: (-k * x + y ** 2, x - y ** 2)),
    }
    for what, (compiled, drift) in cases.items():
        assert compiled.implicit_drive and compiled.entry_names == [], what
        assert compiled.n_drive_channels == len(compiled.var_names) == 2, what
        assert compiled.param_names == ["k", "d0"], what
        generator = torch.Generator().manual_seed(2)      # its own: torch's global stream is never seeded here
        B, T = 3, 4
        k, d0 = torch.rand(B, generator=generator) + 0.5, torch.full((B,), 0.02)
        force = torch.randn(B, 2, T, generator=generator)
        um = UserModel(compiled, (k, d0), force, batch_size=B)
        for t in range(T):
            state = torch.randn(B, 2, generator=generator)
            dx, dy = drift(k, state[:, 0], state[:, 1])
            want = torch.stack([dx + force[:, 0, t], dy + force[:, 1, t]], dim=1)
            assert torch.allclose(um.f(state, t), want, atol=1e-6), (what, t)


def test_the_unit_helpers_read_dimensions():
    """dimension reads a unit's physical dimension through pint, and expression_dimension an expression's from its
    symbols' units, a symbol with no unit being dimensionless. A sum of unlike dimensions, a function of a
    dimensional argument and a power of a dimensional base that is not a number have no dimension, and raise; so
    does a unit pint cannot read, which is named."""
    from pint.util import UnitsContainer

    from core.Helpers import units
    force = UnitsContainer({"[mass]": 1, "[length]": 1, "[time]": -2})
    assert units.dimension("N") == force
    assert units.dimension("J/K") == units.dimension("N*m/K")
    n, beta, k_B, T, x_scale = sympy.symbols("n beta k_B T x_scale")
    symbol_units = {"k_B": "J/K", "T": "K", "x_scale": "m"}
    assert units.expression_dimension(n * beta * k_B * T / x_scale, symbol_units) == units.dimension("N")
    assert units.expression_dimension(n * beta * k_B * T / x_scale, {**symbol_units, "n": None}) == force
    assert (units.expression_dimension(sympy.sqrt(T) * sympy.exp(n) + 2 * sympy.sqrt(T), symbol_units)
            == UnitsContainer({"[temperature]": 0.5}))
    assert units.expression_dimension(n ** beta + 1, symbol_units) == UnitsContainer()
    for bad in (sympy.exp(x_scale), x_scale + T, x_scale ** n):
        with pytest.raises(ValueError):
            units.expression_dimension(bad, symbol_units)
    with pytest.raises(ValueError, match="furlongz"):
        units.dimension("furlongz")


def test_the_generated_steps_match_the_eager_model_with_intermediates_and_entry_points():
    """The generated steps compute what the eager model computes, for a model with intermediates and an entry point
    (the hair bundle, whose noise depends on the state), for one with two entry points (whose noise is additive),
    and for two whose parts are numbers: with an entry point, a drift that is a number, another that is an
    intermediate whose value is one, and intermediates that are numbers, one through the other, read inside a
    function and by a noise; and with the drive implicit, a number intermediate read inside functions, the absolute
    value among them, which TorchScript does not take of a float. Each takes its steps without falling back to the
    eager loop. On the CPU, in float32 and in float64, at random states,
    increments, drives at the step's two ends and steps, the plain step is x + f dt + g dW sqrt(dt) from the eager
    drift and noise under the drive at the start, and the corrected step is the stochastic Heun step built from them
    at its two ends on the same increment, the drive at the start, then the drive at the end."""
    from core.Models.user_model import build_compiled_step, build_corrected_step
    cases = {"the hair bundle": _hair_bundle(),
             "two entry points": parse_user_model(_TWO_ENTRY_VARIABLES, (), _TWO_ENTRY_POINTS),
             "numbers with an entry point": parse_user_model(
                 [{"name": "x", "drift": "-k*x + exp(a)*F", "D": "d0*b"},
                  {"name": "v", "drift": "1.5", "D": "d0"},
                  {"name": "y", "drift": "b", "D": "0"}],
                 [{"name": "a", "expr": "exp(1)/2"}, {"name": "b", "expr": "2*a + 1"}], [{"name": "F"}]),
             "a number with the drive implicit": parse_user_model(
                 [{"name": "x", "drift": "-k*x + sin(a) + abs(a - 1)", "D": "d0"}], [{"name": "a", "expr": "pi/6"}])}
    for what, compiled in cases.items():
        plain, corrected = build_compiled_step(compiled), build_corrected_step(compiled)
        assert plain is not None and corrected is not None, what
        n_vars, n_drive = len(compiled.var_names), compiled.n_drive_channels
        for dtype, rtol in ((torch.float32, 1e-5), (torch.float64, 1e-12)):
            # its own generator: torch's global stream is never seeded here
            drawn = {"generator": torch.Generator().manual_seed(7), "dtype": dtype}
            B = 8
            params = tuple(torch.rand(B, **drawn) + 0.5 for _ in compiled.param_names)
            x, dW = torch.randn(B, n_vars, **drawn), torch.randn(B, n_vars, **drawn)
            force_now, force_next = torch.randn(B, n_drive, **drawn), torch.randn(B, n_drive, **drawn)
            dt = 1e-3 + 1e-2 * torch.rand(B, 1, **drawn)
            sqrt_dt = dt.sqrt()
            um = UserModel(compiled, params, torch.stack([force_now, force_next], dim=2), batch_size=B, dtype=dtype)

            got = plain(x, force_now, dW, *um.compiled_params(), dt, sqrt_dt)
            want = x + um.f(x, 0) * dt + um.g(x) * dW * sqrt_dt
            assert torch.allclose(got, want, rtol=rtol, atol=0), (what, dtype, float((got - want).abs().max()))

            e0 = um.g(x) * dW * sqrt_dt
            xp = x + um.f(x, 0) * dt + e0
            want = x + 0.5 * (um.f(x, 0) + um.f(xp, 1)) * dt + 0.5 * (e0 + um.g(xp) * dW * sqrt_dt)
            got = corrected(x, force_now, force_next, dW, *um.compiled_params(), dt, sqrt_dt)
            assert torch.allclose(got, want, rtol=rtol, atol=0), (what, dtype, float((got - want).abs().max()))
            assert float((um.f(xp, 1) - um.f(xp, 0)).abs().max()) > 1e-3, what   # the two ends' drives differ


def test_user_model_constant_and_zero_noise_normalization():
    """Constant/param-only expressions come back as scalars -- they must normalize to (batch,), zero-D
    channels must zero-pad g (the BP convention), and a negative constant D yields NaN g (so the SBI
    stability screen / builder smoke test drops that parameter set, rather than raising per-batch)."""
    compiled = parse_user_model([{"name": "x", "drift": "-x", "D": "0"},
                                 {"name": "y", "drift": "1.5", "D": "d0"}])
    d0 = 0.02
    um = UserModel(compiled, (torch.full((3,), d0),), torch.zeros(3, 2, 4), batch_size=3)
    assert um.g().shape == (3, 2)
    assert torch.all(um.g()[:, 0] == 0)
    assert torch.allclose(um.g()[:, 1], torch.full((3,), math.sqrt(2 * d0)))
    fx = um.f(torch.randn(3, 2), 0)
    assert fx.shape == (3, 2) and torch.all(fx[:, 1] == 1.5)
    # negative constant D -> NaN in that channel (screened downstream), no raise
    umn = UserModel(compiled, (torch.full((3,), -1.0),), torch.zeros(3, 2, 4), batch_size=3)
    assert torch.isnan(umn.g()[:, 1]).all()


def test_parameter_discovery_ignores_numeric_literals():
    """Scientific-notation literals ('1e-3') must not shed phantom parameters (e/e3/...) out of the
    mantissa tail, and parameters sympy simplifies away must be dropped from the positional list."""
    compiled = parse_user_model([{"name": "x", "drift": "-k*x + 1e-3", "D": "2.5e-4"}])
    assert compiled.param_names == ["k"], compiled.param_names
    um = UserModel(compiled, (torch.ones(2),), torch.zeros(2, 1, 3), batch_size=2)
    assert torch.allclose(um.f(torch.zeros(2, 1), 0)[:, 0], torch.full((2,), 1e-3))
    assert torch.allclose(um.g()[:, 0], torch.full((2,), math.sqrt(2 * 2.5e-4)))

    compiled = parse_user_model([{"name": "x", "drift": "2.5e-3*x", "D": "0"}])
    assert compiled.param_names == []
    compiled = parse_user_model([{"name": "x", "drift": "a - a + b*x", "D": "0"}])
    assert compiled.param_names == ["b"]                          # 'a' simplified away -> no dead column


def test_E_is_an_ordinary_parameter():
    """'E' must be a user parameter, not silently Euler's constant (physics names E are common)."""
    compiled = parse_user_model([{"name": "x", "drift": "E*x", "D": "0"}])
    assert compiled.param_names == ["E"]
    um = UserModel(compiled, (torch.full((2,), 3.0),), torch.zeros(2, 1, 3), batch_size=2)
    assert torch.allclose(um.f(torch.full((2, 1), 2.0), 0)[:, 0], torch.full((2,), 6.0))
    # exp() still covers the constant: exp(1) folds to Euler's number in the compiled tree.
    compiled = parse_user_model([{"name": "x", "drift": "exp(1) + 0*x", "D": "0"}])
    um = UserModel(compiled, (), torch.zeros(1, 1, 3), batch_size=1)
    assert abs(um.f(torch.zeros(1, 1), 0)[0, 0].item() - math.e) < 1e-6


def test_parser_internal_names_are_rejected():
    """Identifiers that shadow parse_expr's constructors (Float/Integer/...) must be refused with a
    clear message, not break every numeric literal downstream."""
    for bad in ("Float*x", "Integer + 2*x", "Rational*x", "Symbol*x", "Function*x"):
        try:
            parse_user_model([{"name": "x", "drift": bad, "D": "0"}])
        except ModelParseError as e:
            assert "reserved" in str(e), e
        else:
            raise AssertionError(f"not rejected: {bad}")
    try:
        parse_user_model([{"name": "Integer", "drift": "-Integer", "D": "0"}])
    except ModelParseError:
        pass
    else:
        raise AssertionError("variable named Integer not rejected")


# ── a channel's expression over a trajectory ─────────────────────────────────────────────────────
def _typed_model():
    """The typed three-variable hair-bundle model, compiled from its model file as the registry compiles every model of
    one's own, and registered nowhere."""
    return model_store.compile_model(model_store.load_user_model(config.model_file("HairBundleGatingSpring3D")))


def _trajectory(compiled, rows: int, frames: int, seed: int, dtype=torch.float64):
    """A random trajectory of ``compiled``, (rows, its variables, frames), and its parameters for each row, (rows, its
    parameters), each in [0.5, 1.5): drawn from a generator of their own, so torch's global stream is never seeded."""
    generator = torch.Generator().manual_seed(seed)
    states = torch.randn(rows, len(compiled.var_names), frames, generator=generator, dtype=dtype)
    params = torch.rand(rows, len(compiled.param_names), generator=generator, dtype=dtype) + 0.5
    return states, params


def test_a_channel_of_a_variable_is_that_variable():
    """A channel that is one of the model's variables is that variable's row of the trajectory, exactly: for the typed
    hair-bundle model, over a random trajectory of 4 rows of its 3 variables at 50 frames, the channels x, xa and c
    are the bundle's, the motor's and the channels' rows, each (4, 50), in float64 and in float32. The trajectory is
    (rows, the model's variables, frames) and the parameters one row of the model's for each of its rows: anything
    else whose shape tells it, a caller's mistake, is a plain ValueError and no refusal, rather than a channel read from
    the wrong columns. The solver's (variables, rows, frames) is one such only where the rows are not as many as the
    variables, as here, 4 rows against 3; with as many, no shape tells the two orders apart, and the recordings path
    hands the channels its own order (tests/test_recordings.py)."""
    compiled = _typed_model()
    for dtype in (torch.float64, torch.float32):
        states, params = _trajectory(compiled, 4, 50, 0, dtype)
        for j, variable in enumerate(compiled.var_names):
            got = compile_channel(compiled, variable, variable)(states, params)
            assert got.shape == (4, 50) and got.dtype == dtype, (variable, dtype)
            assert torch.equal(got, states[:, j, :]), (variable, dtype)
    channel = compile_channel(compiled, "x", "x")
    mistakes = {"a variable short": (states[:, :2], params),
                "the solver's order": (states.transpose(0, 1), params),
                "a parameter short": (states, params[:, 1:]),
                "a row short": (states, params[:3])}
    for what, (wrong_states, wrong_params) in mistakes.items():
        with pytest.raises(ValueError) as mistaken:
            channel(wrong_states, wrong_params)
        assert type(mistaken.value) is ValueError, (what, mistaken.value)


def test_a_channel_may_read_an_intermediate():
    """A channel may read the model's intermediates, each computed over the whole trajectory, elementwise, by the
    model's own compiled function. For the typed model, the open probability p equals
    1/(1 + exp(delta_E + beta/2)*exp(-beta*(x - xa))) and the gating-spring extension x_gs equals x - xa - p, each
    worked out by hand from its row's parameters, to 1e-12 in float64. Only the intermediates a channel needs are
    computed, those it names and those they name in turn, in their declared order: none for x, the energy factor a
    and then p for p, all three for x_gs, and a alone for k*x + a."""
    compiled = _typed_model()
    states, params = _trajectory(compiled, 4, 50, 1)
    value = {name: params[:, [k]] for k, name in enumerate(compiled.param_names)}      # each (rows, 1)
    x, xa = states[:, 0, :], states[:, 1, :]
    p = 1 / (1 + torch.exp(value["delta_E"] + value["beta"] / 2) * torch.exp(-value["beta"] * (x - xa)))
    torch.testing.assert_close(compile_channel(compiled, "p", "p")(states, params), p, rtol=1e-12, atol=0.0)
    torch.testing.assert_close(compile_channel(compiled, "x_gs", "x_gs")(states, params), x - xa - p,
                               rtol=1e-12, atol=1e-12)

    computed = []

    def watched(name, fn):
        def spy(args):
            computed.append(name)
            return fn(args)
        return spy

    spied = dataclasses.replace(compiled, intermediate_fns=[
        watched(name, fn) for name, fn in zip(compiled.intermediate_names, compiled.intermediate_fns)])
    for expr, needs in {"x": [], "p": ["a", "p"], "x_gs": ["a", "p", "x_gs"], "k*x + a": ["a"]}.items():
        computed.clear()
        compile_channel(spied, "recorded", expr)(states, params)
        assert computed == needs, (expr, computed)


def test_a_channel_of_the_parameters_alone_is_one_value_per_row():
    """A parameter is one value for each row of the trajectory, read as a column (rows, 1), so a channel of the
    parameters alone, or of a number, still spans the trajectory, (rows, frames), each row holding its own value at
    every frame: for the typed model, k, the energy factor a (an intermediate that reads the parameters alone,
    exp(delta_E + beta/2)) and 2*pi. A channel is in the trajectory's dtype, its parameters taken to it: float32
    parameters with a float64 trajectory give a float64 channel."""
    compiled = _typed_model()
    rows, frames = 3, 7
    states, params = _trajectory(compiled, rows, frames, 2)
    value = {name: params[:, [k]] for k, name in enumerate(compiled.param_names)}      # each (rows, 1)
    per_row = {"k": value["k"], "a": torch.exp(value["delta_E"] + value["beta"] / 2),
               "2*pi": torch.full((rows, 1), 2 * math.pi, dtype=torch.float64)}
    for expr, want in per_row.items():
        got = compile_channel(compiled, "recorded", expr)(states, params)
        assert got.shape == (rows, frames) and got.dtype == torch.float64, expr
        torch.testing.assert_close(got, want.expand(rows, frames), rtol=1e-15, atol=0.0)
    single = params.to(torch.float32)
    got = compile_channel(compiled, "recorded", "k")(states, single)
    k = compiled.param_names.index("k")
    assert got.dtype == torch.float64 and torch.equal(got, single[:, [k]].to(torch.float64).expand(rows, frames))


def test_a_channel_names_only_state_intermediates_and_parameters():
    """A channel is computed from the trajectory and the parameters alone, in the model's own units, its scale giving
    it a unit afterwards, so its expression may name only the model's variables, intermediates and parameters. For the
    typed model, a channel that names its entry point F (even where F cancels out), its constant k_B, the length scale
    x_scale, the time scale t_scale, or y, which the model does not declare, is refused when it is compiled: a
    ModelParseError keyed to the experiment, naming the channel and the name. So is x_scale in a model with a parameter
    of that name, and so is an expression the model's own parser refuses, which names the channel. And a channel is
    handed no drive, so one that needs an intermediate that reads an entry point is refused, naming the channel, the
    intermediate and the entry point: the compiler never lets an intermediate read one, so the typed model's p is made
    to read F by hand, after it is compiled; a channel that does not need p is not refused."""
    compiled = _typed_model()

    def refused_by(model, expr):
        with pytest.raises(ModelParseError) as refused:
            compile_channel(model, "recorded", expr)
        assert refused.value.field == "experiment" and "'recorded'" in str(refused.value), (expr, refused.value)
        return str(refused.value)

    for name, expr in (("F", "x + F"), ("F", "x + F - F"), ("k_B", "k_B*x"), ("x_scale", "x*x_scale"),
                       ("t_scale", "x/t_scale"), ("y", "y")):
        assert f"'{name}'" in refused_by(compiled, expr), (name, expr)
    own_scale = parse_user_model([{"name": "x", "drift": "-x_scale*x", "D": "d0"}])
    assert own_scale.param_names == ["x_scale", "d0"]
    assert "'x_scale'" in refused_by(own_scale, "x*x_scale")
    for unparsed in ("", "x[0]", "foo(x)", "x.real"):
        refused_by(compiled, unparsed)

    drive = sympy.Symbol("F")
    reads_the_drive = [expr + drive if name == "p" else expr
                       for name, expr in zip(compiled.intermediate_names, compiled.intermediate_exprs)]
    driven = dataclasses.replace(compiled, intermediate_exprs=reads_the_drive)
    for expr in ("p", "x_gs"):
        said = refused_by(driven, expr)
        assert "'p'" in said and "'F'" in said, (expr, said)
    compile_channel(driven, "recorded", "a")


# ── forcing ──────────────────────────────────────────────────────────────────────────────────────
def test_forcing_sin_matches_the_original_math():
    """The delegate must be numerically identical to the pre-refactor sinusoidal builder, in both the
    f_scale and the Hopf-style (x_scale/t_scale) nondim branches, incl. the amp_y second channel."""
    fp = torch.tensor([[3.0, 2.0, 0.4, 0.1, 1.7]])               # amp freq phase offset amp_y
    rp = torch.tensor([[62.14, 3.73, 10.0]])                     # x_scale t_scale f_scale
    fidx = {"amp": 0, "freq": 1, "phase": 2, "offset": 3, "amp_y": 4}
    t_nd = torch.linspace(0, 1, 50)
    t_dim = 3.73 * t_nd

    out = pipeline.build_nondim_sin_force_tensor(fp, t_nd, rp, fidx, {"x_scale": 0, "t_scale": 1, "f_scale": 2})
    carrier = torch.sin(2 * np.pi * 2.0 * t_dim + 0.4)
    assert out.shape == (1, 2, 50)
    assert torch.allclose(out[0, 0], (3.0 * carrier + 0.1) / 10.0, atol=1e-6)
    assert torch.allclose(out[0, 1], (1.7 * carrier + 0.1) / 10.0, atol=1e-6)

    out_hopf = pipeline.build_nondim_sin_force_tensor(fp, t_nd, rp, fidx, {"x_scale": 0, "t_scale": 1})
    assert torch.allclose(out_hopf[0, 0], (3.0 * carrier + 0.1) / (62.14 / 3.73), atol=1e-6)


def test_forcing_new_kinds_shapes_and_values():
    rp = torch.tensor([[62.14, 3.73, 10.0]])
    ridx = {"x_scale": 0, "t_scale": 1, "f_scale": 2}
    t_nd = torch.linspace(0, 1, 50)
    t_dim = 3.73 * t_nd

    fp = torch.tensor([[2.0, 1.5, 0.5]])                          # amp t0|tau offset
    out = forcing.build_nondim_force_tensor(fp, t_nd, rp, {"amp": 0, "t0": 1, "offset": 2}, ridx, kind="step")
    assert out.shape == (1, 1, 50)
    assert torch.allclose(out[0, 0], (0.5 + 2.0 * (t_dim >= 1.5).float()) / 10.0)

    out = forcing.build_nondim_force_tensor(fp, t_nd, rp, {"amp": 0, "tau": 1, "offset": 2}, ridx,
                                            kind="exponential", exp_sign=-1.0)
    assert torch.allclose(out[0, 0], (2.0 * torch.exp(-t_dim / 1.5) + 0.5) / 10.0, atol=1e-6)

    fp4 = torch.tensor([[3.0, 2.0, 0.4, 0.1]])                    # amp freq phase offset
    out = forcing.build_nondim_force_tensor(fp4, t_nd, rp, {"amp": 0, "freq": 1, "phase": 2, "offset": 3},
                                            ridx, kind="triangular")
    tri = (2 / np.pi) * torch.asin(torch.sin(2 * np.pi * 2.0 * t_dim + 0.4))
    assert torch.allclose(out[0, 0], (3.0 * tri + 0.1) / 10.0, atol=1e-6)


# ── registry ─────────────────────────────────────────────────────────────────────────────────────
def test_registry_appends_and_unregisters_without_moving_builtins():
    n0 = len(config.VALID_MODELS)
    registry.register(registry.ModelSpec("UMTESTREG", ["a"], is_user_model=True, n_vars=1))
    try:
        assert config.VALID_MODELS[:3] == ["BP", "NADROWSKI", "HOPF"]     # positional consumers
        assert config.VALID_LABELS[config.VALID_MODELS.index("UMTESTREG")] == ["a"]
        assert registry.is_user_model("UMTESTREG")
        assert not registry.state_dep_drift("UMTESTREG")
        assert registry.state_dep_drift("NADROWSKI")
        assert registry.state_dep_drift("unknown-nadrowski-ish")          # legacy fallback
    finally:
        registry.unregister("UMTESTREG")
    assert len(config.VALID_MODELS) == n0 and "UMTESTREG" not in config.VALID_MODELS
    registry.unregister("NADROWSKI")                                       # built-ins are irremovable
    assert "NADROWSKI" in config.VALID_MODELS


def _doc(name="UMTEST", forcing_entry=None):
    return {
        "schema_version": 1,
        "name": name,
        "variables": [
            {"name": "x", "drift": "-k1*x", "D": "d0", "init": 0.1, "forcing": forcing_entry},
            {"name": "y", "drift": "-y + x", "D": "0", "init": 0.0, "forcing": None},
        ],
        "params": {"k1": 1.0, "d0": 0.05},
        "rescale": {"x_scale": 10.0, "t_scale": 0.01},
    }


def test_model_store_round_trip_emits_a_parseable_triple():
    """Save -> the emitted bounds/cells/units parse through file_manager, param order follows the
    discovery order, the t_scale lower bound stays strictly positive (t_nd_max divides by it), and
    delete removes every artifact. The model saved has a drive on x: its JSON is version 4, the drive
    an entry point F_x, and its bounds file declares no drive parameter."""
    sin = {"kind": "sin", "params": {"amp": 0.5, "freq": 10.0, "phase": 0.0, "offset": 0.0}}
    name, folder = "UMTEST", "umtest"
    try:
        model_store.save_user_model(_doc(name, sin))
        b_params, b_rescale, b_forcing, _ = file_manager.parse_bounds_file(
            str(config.bounds_folder(folder) / "default.txt"))
        assert list(b_params) == ["k1", "d0"]
        assert list(b_forcing) == [], "a drive parameter was emitted"
        lo, hi = b_rescale["t_scale"][1]
        assert lo == 0.005 and hi == 0.02                          # (v/2, 2v), strictly positive
        inits, _, v_rescale, _ = file_manager.parse_values_file(
            str(config.cells_folder(folder) / "default.txt"))
        assert list(inits) == ["x_init", "y_init"]
        assert v_rescale == {"x_scale": 10.0, "t_scale": 0.01}
        assert set(file_manager.parse_units_file(str(config.units_file(folder)))) == {"nm", "s"}

        doc = model_store.load_user_model(config.model_file(name))
        # the version-1 _doc migrated all the way to version 4 on save, its drive an entry point
        assert doc["name"] == name and doc["schema_version"] == 4
        assert doc["entry_points"] == [{"name": "F_x"}]
        assert doc["variables"][0]["drift"] == "(-k1*x) + F_x"
        assert doc["params"]["k1"] == model_store._param_entry(1.0)    # scalar -> placeholder box
        assert doc["params"]["d0"] == model_store._param_entry(0.05)
        assert doc["params"]["k1"]["box"] == "linear"                  # v3 default, the old behaviour
        try:
            model_store.validate_name("NADROWSKI")
        except ValueError:
            pass
        else:
            raise AssertionError("built-in name not refused")
    finally:
        _remove_user_model(name)
    assert not config.model_file(name).exists() and not config.model_folder(folder).exists()


def test_deleting_a_model_keeps_its_plans_and_experiments(tmp_path, monkeypatch):
    """A model of one's own is saved into its own folder, named for it in lower case: its bounds file, its cell and
    its units file, then its model file, named for it in capitals, which is how the model is listed; a file in a
    model's folder named for another, or one in the folder of every model's, is no model. Deleting the model takes out
    what its save wrote. What a person put in the folder stays: a plan or an experiment keeps the folder, both folders
    and every file in them; and with neither the folder goes whole, so that nothing stands in the way of a later save
    of the same name. Tried with every model's folder in a folder of this test's own, the real inputs never touched."""
    models = tmp_path / "Models"
    monkeypatch.setattr(config, "MODELS_PATH", models)
    name = "UMTESTKEEP"
    folder = models / "umtestkeep"

    def held() -> list:
        return sorted(path.relative_to(models).as_posix() for path in models.rglob("*"))

    model_store.save_user_model(_doc(name))
    assert held() == ["umtestkeep", "umtestkeep/UMTESTKEEP.json", "umtestkeep/bounds", "umtestkeep/bounds/default.txt",
                      "umtestkeep/cells", "umtestkeep/cells/default.txt", "umtestkeep/units.txt"]
    (models / "other").mkdir()
    for stray in (models / "other" / "UMTESTKEEP.json", models / "UMTESTKEEP.json"):
        stray.write_text((folder / "UMTESTKEEP.json").read_text(encoding="utf-8"), encoding="utf-8")
    assert model_store.list_user_models() == [config.model_file(name)]
    for stray in (models / "other" / "UMTESTKEEP.json", models / "UMTESTKEEP.json"):
        stray.unlink()
    (models / "other").rmdir()
    plan, experiment = config.plans_folder(name) / "retrain.txt", config.experiments_folder(name) / "bench.json"
    typed = {plan: b"# Training\nnum_runs = 10\n", experiment: b"{}\n"}
    for kept in ((plan, experiment), (plan,), (experiment,)):
        model_store.save_user_model(_doc(name))
        for path in typed:
            path.parent.mkdir(exist_ok=True)
        for path in kept:
            path.write_bytes(typed[path])
        model_store.delete_user_model(name)
        assert held() == sorted({"umtestkeep", "umtestkeep/experiments", "umtestkeep/plans",
                                 *(path.relative_to(models).as_posix() for path in kept)}), kept
        assert [path.read_bytes() for path in kept] == [typed[path] for path in kept], kept
        for path in kept:
            path.unlink()
    model_store.save_user_model(_doc(name))               # both folders there, neither holding a file
    model_store.delete_user_model(name)
    assert held() == []
    model_store.save_user_model(_doc(name))               # neither folder there
    model_store.delete_user_model(name)
    assert held() == [] and not folder.exists()


def _doc_v2(name="UMTESTV2", params=None):
    """A schema_version-2 doc: params carry {value, lo, hi} (per-parameter SBI bounds)."""
    return {
        "schema_version": 2,
        "name": name,
        "variables": [{"name": "x", "drift": "-k1*x", "D": "d0", "init": 0.1, "forcing": None}],
        "params": params or {"k1": {"value": 1.0, "lo": 0.5, "hi": 1.5},
                             "d0": {"value": 0.05, "lo": 0.01, "hi": 0.1}},
        "rescale": {"x_scale": 10.0, "t_scale": 0.01},
    }


# A sinusoidal drive on one variable, as a version-1-to-3 file declares it.
_SIN_DRIVE = {"kind": "sin", "params": {"amp": 0.5, "freq": 10.0, "phase": 0.0, "offset": 0.0}}


def _doc_version_3(name="UMTESTTHREE", forcing_entry=None):
    """A version-3 doc: each parameter a box with its coordinate, and ``forcing_entry`` the drive of x."""
    return {
        "schema_version": 3,
        "name": name,
        "variables": [
            {"name": "x", "drift": "-k1*x", "D": "d0", "init": 0.1, "forcing": copy.deepcopy(forcing_entry)},
            {"name": "y", "drift": "-y + x", "D": "0", "init": 0.0, "forcing": None},
        ],
        "params": {"k1": {"value": 1.0, "lo": 0.5, "hi": 1.5, "box": "linear"},
                   "d0": {"value": 0.05, "lo": 0.01, "hi": 0.1, "box": "log"}},
        "rescale": {"x_scale": 10.0, "t_scale": 0.01},
    }


def _doc_version_4(name="UMTESTFOUR"):
    """A version-4 doc of the hair bundle, which uses every part a version-4 file may declare: its three variables,
    each with an initial condition, its three intermediates, its entry point F with a derived scale, its constant,
    and a box for each of its parameters."""
    names = ("k", "n", "beta", "f_max", "s", "lam", "temp", "tau", "tau_c", "delta_E")
    return {
        "schema_version": 4,
        "name": name,
        "variables": [{**v, "init": init} for v, init in zip(_HAIR_BUNDLE_VARIABLES, (-0.11, -1.32, 0.5))],
        "intermediates": copy.deepcopy(_HAIR_BUNDLE_INTERMEDIATES),
        "entry_points": copy.deepcopy(_HAIR_BUNDLE_ENTRY_POINTS),
        "constants": copy.deepcopy(_HAIR_BUNDLE_CONSTANTS),
        "params": {p: {"value": 1.0, "lo": 0.5, "hi": 2.0, "box": "linear"} for p in names},
        "rescale": {"x_scale": 62.14, "t_scale": 0.00373},
    }


def test_custom_param_bounds_emitted_verbatim():
    """A v2 doc's per-parameter (lo, hi) reach the Bounds file VERBATIM (not the _nd_bounds placeholder),
    and the value reaches the Cells file -- so a tightened SBI box actually flows into the pipeline."""
    name, folder = "UMTESTBND", "umtestbnd"
    try:
        model_store.save_user_model(_doc_v2(name))
        b_params, _, _, _ = file_manager.parse_bounds_file(str(config.bounds_folder(folder) / "default.txt"))
        assert b_params["k1"][1] == (0.5, 1.5)                     # custom box, not _nd_bounds(1.0)=(0,2)
        assert b_params["d0"][1] == (0.01, 0.1)                    # not _nd_bounds(0.05)=(-0.95,1.05)
        _, vals, _, _ = file_manager.parse_values_file(str(config.cells_folder(folder) / "default.txt"))
        assert vals["k1"] == 1.0 and vals["d0"] == 0.05
    finally:
        _remove_user_model(name)


def test_param_bounds_validation_rejects_bad_boxes():
    """lo >= hi and value-outside-[lo,hi] must fail at save time, persisting nothing."""
    name = "UMTESTBADBOX"
    for params, needle in (
        ({"k1": {"value": 1.0, "lo": 2.0, "hi": 1.0}, "d0": {"value": 0.05, "lo": 0.0, "hi": 0.1}}, "lo must be < hi"),
        ({"k1": {"value": 5.0, "lo": 0.0, "hi": 1.0}, "d0": {"value": 0.05, "lo": 0.0, "hi": 0.1}}, "outside its bounds"),
    ):
        try:
            model_store.save_user_model(_doc_v2(name, params))
        except ValueError as e:
            assert needle in str(e), e
        else:
            raise AssertionError(f"bad box not refused: {params}")
    assert not config.model_file(name).exists()


def test_v1_params_migrate_to_placeholder_boxes():
    """schema_version-1 scalar params migrate IN MEMORY to placeholder boxes (non-mutating), and a
    version-3 doc, the normaliser's own version, is returned unchanged. This is what keeps old
    Resources/Models/*/*.json working across the schema bumps: every older file is checked as version 3
    before it is read as version 4."""
    v1 = {"schema_version": 1, "name": "X", "variables": [], "params": {"k": 2.0, "d0": 0.05},
          "rescale": {"x_scale": 10.0, "t_scale": 0.01}}
    out = model_store._normalize(v1)
    assert out["schema_version"] == 3
    assert out["params"] == {"k": model_store._param_entry(2.0), "d0": model_store._param_entry(0.05)}
    assert v1["params"] == {"k": 2.0, "d0": 0.05}                  # input not mutated
    assert model_store._normalize(out) is out                      # already version 3 -> unchanged


def test_v2_params_migrate_to_a_linear_box():
    """schema_version-2 params ({value, lo, hi}, no coordinate) gain box="linear" -- their previous
    behaviour -- keeping the USER'S bounds rather than resetting them to the placeholder. Migrating a
    v2 box back to nd_bounds would silently widen every tightened prior on the next save."""
    v2 = {"schema_version": 2, "name": "X", "variables": [],
          "params": {"k": {"value": 1.0, "lo": 0.5, "hi": 1.5}},
          "rescale": {"x_scale": 10.0, "t_scale": 0.01}}
    out = model_store._normalize(v2)
    assert out["schema_version"] == 3
    assert out["params"]["k"] == {"value": 1.0, "lo": 0.5, "hi": 1.5, "box": "linear"}
    assert v2["params"]["k"] == {"value": 1.0, "lo": 0.5, "hi": 1.5}    # input not mutated
    assert model_store._normalize(out) is out                           # idempotent
    # and a doc that already declares a box keeps it
    v3 = {**v2, "schema_version": 2,
          "params": {"k": {"value": 1.0, "lo": 0.5, "hi": 1.5, "box": "log"}}}
    assert model_store._normalize(v3)["params"]["k"]["box"] == "log"


def test_box_kind_is_validated_and_a_log_box_needs_a_positive_lower_bound():
    """The box coordinate is checked at save time. A log box with lo <= 0 is REFUSED rather than
    silently downgraded: reparam._log_mask drops it back to linear with a warnings.warn that never
    reaches the GUI, so the model would train in a coordinate the user did not choose."""
    name = "UMTESTBOX"
    for params, needle in (
        ({"k1": {"value": 1.0, "lo": 0.5, "hi": 1.5, "box": "geometric"}}, "box must be one of"),
        ({"k1": {"value": 1.0, "lo": -1.0, "hi": 1.5, "box": "log"}}, "log box needs lo > 0"),
        ({"k1": {"value": 1.0, "lo": 0.0, "hi": 1.5, "box": "log"}}, "log box needs lo > 0"),
    ):
        doc = _doc_v2(name, params)
        doc["schema_version"] = model_store.SCHEMA_VERSION      # already current: no migration to hide it
        doc["variables"] = [{"name": "x", "drift": "-k1*x", "D": "0", "init": 0.1}]   # version 4: no forcing
        try:
            model_store.save_user_model(doc)
        except ValueError as e:
            assert needle in str(e), e
        else:
            raise AssertionError(f"bad box not refused: {params}")
    assert not config.model_file(name).exists()


def test_a_log_box_reaches_the_registry_and_the_prior_mask():
    """The per-parameter box is not just persisted -- it has to arrive where build_prior reads it.
    nd_log_params -> ModelSpec.log_params -> orchestrator._log_params_for, and a BUILT-IN must keep
    returning None (the "no override" sentinel) so its path is unchanged by any of this."""
    from core import orchestrator, registry
    name = "UMTESTLOG"
    params = {"k1": {"value": 1.0, "lo": 0.5, "hi": 1.5, "box": "log"},
              "d0": {"value": 0.05, "lo": 0.01, "hi": 0.1, "box": "linear"}}
    doc = _doc_v2(name, params)
    doc["variables"] = [{"name": "x", "drift": "-k1*x", "D": "d0", "init": 0.1, "forcing": None}]
    assert model_store.nd_log_params(doc) == ["k1"]
    try:
        model_store.save_user_model(doc)
        registry.load_user_models()
        assert registry.get(name).log_params == ["k1"]

        class _Cfg:                                  # only .model is read by _log_params_for
            model = name
        assert orchestrator._log_params_for(_Cfg()) == ["k1"]

        class _Builtin:
            model = "NADROWSKI"
        assert orchestrator._log_params_for(_Builtin()) is None       # falls back to REPARAM_LOG_PARAMS

        # ...and the MASK it produces is right. Everything above is plumbing; this is the thing the
        # plumbing exists for, and it is what build_prior hands to gen_prior as `log_mask`.
        from core import cli as _cli
        from core.SBI.reparam import nd_log_mask
        cfg = _cli.make_sim_config(name, list(registry.get(name).labels), False,
                                   str(config.bounds_folder(name.lower()) / "default.txt"))
        order = list(cfg.params_dict)                       # discovery order == compiled.param_names
        mask = nd_log_mask(cfg, log_params=orchestrator._log_params_for(cfg)).tolist()
        assert mask == [n == "k1" for n in order], (order, mask)
        # and the default (no override) must NOT pick it up -- that is config.REPARAM_LOG_PARAMS's
        # business, and conflating the two would apply one model's choice to every model.
        assert nd_log_mask(cfg).tolist() == [False] * len(order)
    finally:
        _remove_user_model(name)
        registry.load_user_models()


def test_a_zero_drive_frequency_is_refused():
    """freq = 0 is not a slow drive, it is no drive -- which "forcing": null already expresses. A
    version-1-to-3 document is checked by the rules it has always been checked by before it is read
    as version 4, whose entry point drops the drive's settings, so this refusal is still met at
    save, in the same words, and nothing is written."""
    name = "UMTESTF0"
    bad = {"kind": "sin", "params": {"amp": 0.5, "freq": 0.0, "phase": 0.0, "offset": 0.0}}
    try:
        model_store.save_user_model(_doc(name, bad))
    except ValueError as e:
        assert "freq must be > 0" in str(e), e
    else:
        raise AssertionError("freq = 0 not refused")
    assert not config.model_file(name).exists()


def test_builder_param_row_preserves_and_defaults():
    """The builder's per-parameter row: 'auto' reproduces nd_bounds, a custom (min,max) AND the box
    coordinate survive a re-detect, and _validate refuses a value outside its bounds."""
    from core.gui.screens.model_builder_screen import ModelBuilderScreen, _ParamRow
    from core.refusals import Refusal
    qt_app()
    r = _ParamRow(0.05)                                            # auto -> placeholder box
    assert r.auto.isChecked() and r.spec() == (0.05, *model_store.nd_bounds(0.05), "linear")
    r.set_spec(0.05, 0.01, 0.1)                                    # a custom box turns auto off
    assert not r.auto.isChecked() and r.spec() == (0.05, 0.01, 0.1, "linear")
    r.set_spec(0.05, 0.01, 0.1, "log")
    assert r.spec() == (0.05, 0.01, 0.1, "log")

    mb = build_part(ModelBuilderScreen)
    mb.vars_edit.setText("x")
    mb._set_variables()
    mb._var_rows[0].drift.setText("-k*x")
    mb._var_rows[0].noise.setText("d0")
    mb.name_edit.setText("UMTESTROW")
    mb._detect_params()
    assert set(mb._param_fields) == {"k", "d0"}
    mb._param_fields["d0"].set_spec(0.05, 0.01, 0.1, "log")
    mb._detect_params()                                            # re-detect preserves box AND coordinate
    assert mb._param_fields["d0"].spec() == (0.05, 0.01, 0.1, "log")
    mb._param_fields["k"].set_spec(5.0, 0.0, 1.0)                  # value outside its box
    # A field problem is a Refusal; the click handler is what shows it.
    with pytest.raises(Refusal) as ei:
        mb._validate()
    assert ei.value.field == "param_value" and "outside its bounds" in ei.value.message


def test_builder_refuses_a_blank_bound_instead_of_reading_it_as_zero():
    """A blank min/max box must be a MESSAGE, not a silent bound of 0.0.

    FloatField.value() cannot tell "0" from "" (it returns 0.0 for both), which widgets/param_grid
    guards against and _ParamRow did not -- so clearing 'min' on a parameter whose real lower bound
    is positive used to save a box starting at 0, and for a log parameter that is the difference
    between a valid box and one reparam._log_mask silently downgrades to linear.
    """
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    from core.refusals import Refusal
    qt_app()
    mb = build_part(ModelBuilderScreen)
    mb.vars_edit.setText("x")
    mb._set_variables()
    mb._var_rows[0].drift.setText("-k*x")
    mb._var_rows[0].noise.setText("d0")
    mb.name_edit.setText("UMTESTBLANK")
    mb._detect_params()
    row = mb._param_fields["k"]
    row.set_spec(1.0, 0.5, 1.5)                                    # a custom box, so the fields are live
    row.lo.setText("")                                             # ...then clear the minimum
    assert row.spec()[1] is None, row.spec()                       # not 0.0
    with pytest.raises(Refusal) as ei:
        mb._validate()
    assert ei.value.field == "param_min", ei.value.field
    assert "the minimum is blank" in ei.value.message, ei.value.message


def test_builder_refuses_a_log_box_with_a_non_positive_minimum():
    """The GUI must refuse it, not lean on reparam._log_mask's silent downgrade -- that warning goes
    to warnings.warn, which the GUI never surfaces, so the run would train in a linear coordinate
    while the form still said 'log'."""
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    from core.refusals import Refusal
    qt_app()
    mb = build_part(ModelBuilderScreen)
    mb.vars_edit.setText("x")
    mb._set_variables()
    mb._var_rows[0].drift.setText("-k*x")
    mb._var_rows[0].noise.setText("d0")
    mb.name_edit.setText("UMTESTLOGBAD")
    mb._detect_params()
    mb._param_fields["k"].set_spec(1.0, -1.0, 2.0, "log")
    with pytest.raises(Refusal) as ei:
        mb._validate()
    assert ei.value.field == "param_min", ei.value.field
    assert "log coordinate needs a minimum above 0" in ei.value.message, ei.value.message


def test_a_log_box_under_automatic_bounds_is_refused_with_a_fix_that_can_be_done():
    """The automatic box is ``nd_bounds(v) = (v - pad, v + pad)`` with ``pad = max(|v|, 1)``, so its
    minimum is at or below 0 for EVERY value: a log parameter under 'auto' is always refused. The
    sentence said "raise the minimum" -- and the fix line under it points at the 'min' box, which
    'auto' has just disabled. Under 'auto' the sentence says to turn the automatic bounds off first
    (or go back to linear)."""
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    from core.refusals import Refusal
    qt_app()
    mb = build_part(ModelBuilderScreen)
    mb.vars_edit.setText("x")
    mb._set_variables()
    mb._var_rows[0].drift.setText("-k*x")
    mb._var_rows[0].noise.setText("d0")
    mb.name_edit.setText("UMTESTLOGAUTO")
    mb._detect_params()
    mb._param_fields["d0"].set_spec(0.01, 0.001, 0.1)
    row = mb._param_fields["k"]
    row.set_spec(5.0, None, None, "log")                           # automatic bounds: (0, 10)
    assert row.auto.isChecked() and not row.lo.isEnabled(), "the premise: the min box is disabled"
    with pytest.raises(Refusal) as ei:
        mb._validate()
    msg = ei.value.message
    assert ei.value.field == "param_min", ei.value.field
    assert "automatic bounds" in msg and "turn the automatic bounds off" in msg, msg
    assert "'linear'" in msg, msg


def test_the_builder_shows_a_field_refusal_in_the_yellow_box():
    """The model builder shows a field refusal in the same yellow box as the panels, but it is a plain
    QWidget rather than a run host -- it has no ``_refusal`` and no log pane -- so its refusals go
    through the shared ``refusal_box.show_refusal`` and are recorded on its own status line instead. Before this, every one of its input problems was a status-line
    sentence only: a form a full screen tall could refuse to save with a message at the bottom of it,
    and the wording was this screen's alone, so the same mistake read differently here and everywhere
    else.

    Each of its numeric fields now carries a registry key, so the box's informative line names the
    box in THIS part -- "in Your own models", not "in step 5, Inference", which is why the table
    names parts as well as steps. Four are checked here, one per shape: a blank bound
    (FloatField.value() reads a blank as 0.0, the hazard _ParamRow's own docstring warns about), a
    cleared value (read through value_or_none for the same reason), an inverted pair, and a
    non-positive display scale.
    """
    from core.gui import fields as gui_fields
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    from core.refusals import Refusal
    from tests._fixtures import asked, forget_asked, qt_app

    qt_app()
    mb = build_part(ModelBuilderScreen)
    mb.vars_edit.setText("x")
    mb._set_variables()
    mb._var_rows[0].drift.setText("-k*x")
    mb._var_rows[0].noise.setText("d0")
    mb.name_edit.setText("UMTESTYELLOW")
    mb._detect_params()
    mb._param_fields["k"].set_spec(1.0, 0.5, 1.5)
    mb._param_fields["d0"].set_spec(0.01, 0.001, 0.1)

    def _refused(field):
        forget_asked()
        mb._validate_clicked()
        box = asked()
        assert (box.kind, box.marker) == ("refusal", "warn")
        assert box.detail == "", box.detail
        assert box.beneath == gui_fields.fix_sentence(field), box.beneath
        assert box.sentence in mb.status.text(), mb.status.text()
        return box.sentence

    # (a) a blank minimum: refused as blank, never read as a bound of 0.0
    mb._param_fields["k"].lo.setText("")
    assert mb._param_fields["k"].spec()[1] is None
    assert "'k'" in _refused("param_min")
    with pytest.raises(Refusal) as ei:
        mb._validate()
    assert ei.value.field == "param_min"

    # (a') a cleared value: refused as blank, never read as a value of 0.0 -- 0.0 sits inside
    # this row's (-1, 1) box, so value() would have let it through as a value nobody typed
    mb._param_fields["k"].set_spec(0.5, -1.0, 1.0)
    mb._param_fields["k"].value.setText("")
    assert "'k'" in _refused("param_value")

    # (b) an inverted pair
    mb._param_fields["k"].set_spec(1.0, 0.5, 1.5)
    mb._param_fields["k"].lo.setText("2.0")
    assert "minimum must be below the maximum" in _refused("param_min")

    # (c) a display scale at zero
    mb._param_fields["k"].set_spec(1.0, 0.5, 1.5)
    mb.x_scale.setText("0")
    assert "must be greater than 0" in _refused("x_scale")
    mb.x_scale.setText("10.0")

    # the screen names every one of its own boxes, and on the right surface
    for key in ("param_value", "param_min", "param_max", "init", "x_scale", "t_scale"):
        assert gui_fields.fix_sentence(key).endswith(" in Your own models."), key


def test_the_builder_refuses_at_validate_what_save_would_refuse():
    """Validate refuses every value Save refuses, in the yellow box naming the box.

    ``model_store``'s save refuses a value the builder's own checks let through: a t_scale at or
    above ``T_SCALE_MAX_S``, the transient budget. Validate passed it -- its smoke integration runs
    at any t_scale -- so the form said "valid", and Save then failed with "Save failed: ..." on the
    status line alone, naming no box. It is now the same rule in the same words, raised as a
    Refusal keyed to the box, so both buttons reach the yellow box and nothing is saved.
    """
    from core.gui import fields as gui_fields
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    from tests._fixtures import all_asked, asked, forget_asked

    qt_app()
    name = "UMTESTSAVEREF"
    try:
        mb = build_part(ModelBuilderScreen)
        mb.name_edit.setText(name)
        mb.vars_edit.setText("x")
        mb._set_variables()
        row = mb._var_rows[0]
        row.drift.setText("-k*x")
        row.noise.setText("d0")
        mb._detect_params()
        mb._param_fields["k"].set_spec(1.0, 0.5, 1.5)
        mb._param_fields["d0"].set_spec(0.01, 0.001, 0.1)

        def _refused(field, needle):
            for click in (mb._validate_clicked, mb._save):
                forget_asked()
                click()
                assert len(all_asked()) == 1, \
                    f"{click.__name__} showed {len(all_asked())} boxes; the status line: {mb.status.text()}"
                box = asked()
                assert (box.kind, box.marker) == ("refusal", "warn")
                assert box.beneath == gui_fields.fix_sentence(field), box.beneath
                assert needle in box.sentence, box.sentence
                assert box.sentence in mb.status.text(), mb.status.text()
            assert not config.model_file(name).exists(), "a refused model was saved"

        # a t_scale AT the ceiling: the rule is "below", so the ceiling itself is refused
        mb.t_scale.setText(repr(model_store.T_SCALE_MAX_S))
        _refused("t_scale", "t_scale must be below")
    finally:
        _remove_user_model(name)


def test_a_negative_drive_amplitude_is_refused_at_load(tmp_path):
    """A drive amplitude is a magnitude -- its sign is the phase's (or, for an exponential drive, its
    ``sign``'s) -- so a version-1-to-3 file whose drive has a negative one is refused at load, by the
    rules such a file has always been checked by (the shipped SHM and SHM2 carry no drive). A zero
    amplitude is still a legitimate "no drive"."""
    import json

    assert model_store.forcing_value_problem("x", "amp", 0.0) is None, "amp = 0 is 'no drive'"
    said = model_store.forcing_value_problem("x", "amp", -0.5)
    assert said and said.startswith("Variable 'x': forcing amp must be >= 0 (got -0.5)"), said

    doc = json.loads(config.model_file("SHM").read_text(encoding="utf-8"))
    doc["variables"][0]["forcing"] = {"kind": "sin", "params": {"amp": -0.5, "freq": 10.0,
                                                                "phase": 0.0, "offset": 0.0}}
    saved = tmp_path / "SHM.json"                  # a copy: nothing under Resources/ is written
    saved.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="forcing amp must be >= 0"):
        model_store.load_user_model(saved)


# ── the model file's version 4: the migration, the strict reader, the save, the drive's width ──────────
def test_a_version_3_drive_becomes_an_entry_point_on_its_variable():
    """A version-3 file declares a drive per variable, added after that variable's drift. Read as version 4, the
    drive becomes an entry point on its variable, F_x, on the default scale (no unit and no scale), written at the
    end of the drift as (drift) + F_x, so the drift is what it was and the drive is added after it; the drive's kind
    and settings go, and every variable's forcing key with them. The migration builds a new document: the one it is
    given is left as it was, whatever is done to the new one, and a model without a drive gains no entry point."""
    doc3 = _doc_version_3(forcing_entry=_SIN_DRIVE)
    before = copy.deepcopy(doc3)
    doc4 = model_store.to_version_4(doc3)
    assert doc4["schema_version"] == 4
    assert doc4["entry_points"] == [{"name": "F_x"}]
    assert doc4["variables"] == [{"name": "x", "drift": "(-k1*x) + F_x", "D": "d0", "init": 0.1},
                                 {"name": "y", "drift": "-y + x", "D": "0", "init": 0.0}], doc4["variables"]
    assert (doc4["name"], doc4["params"], doc4["rescale"]) == (before["name"], before["params"], before["rescale"])
    assert doc3 == before, "the version-3 document was changed"
    doc4["params"]["k1"]["value"] = 9.0
    doc4["rescale"]["x_scale"] = 1.0
    assert doc3 == before, "the version-4 document shares a part with the version-3 one"
    undriven = model_store.to_version_4(_doc_version_3())
    assert "entry_points" not in undriven and undriven["variables"][0]["drift"] == "-k1*x", undriven


def test_a_migrated_entry_point_never_takes_a_taken_name():
    """The entry point a version-3 drive becomes takes the first of F_x, F_x_2, F_x_3, ... that nothing in the model
    uses, so that the name means one thing: when F_x is already a parameter, the entry point is F_x_2, and the model
    compiles with both; when a noise also names F_x_2, it is F_x_3."""
    doc3 = _doc_version_3(forcing_entry=_SIN_DRIVE)
    doc3["variables"][0]["drift"] = "-k1*x + F_x"
    doc3["params"]["F_x"] = {"value": 0.2, "lo": 0.0, "hi": 1.0, "box": "linear"}
    doc4 = model_store.to_version_4(doc3)
    assert doc4["entry_points"] == [{"name": "F_x_2"}], doc4.get("entry_points")
    assert doc4["variables"][0]["drift"] == "(-k1*x + F_x) + F_x_2", doc4["variables"][0]
    compiled = model_store.compile_model(doc4)
    assert (compiled.param_names, compiled.entry_names) == (["k1", "F_x", "d0"], ["F_x_2"])
    doc3["variables"][1]["D"] = "F_x_2"
    assert model_store.to_version_4(doc3)["entry_points"] == [{"name": "F_x_3"}]


def test_a_version_3_file_is_checked_by_todays_rules_before_it_migrates(tmp_path):
    """A version-1-to-3 file is checked by the rules it has always been checked by before it migrates, so it is
    refused wherever it was, in the same words, though the migration drops the drive's settings those rules check. A
    copy of a shipped model with a valid drive on x loads as version 4, the drive an entry point; with a negative
    amplitude, or a sinusoidal drive missing three of its settings, it is refused at load with the sentence it has
    always been refused with."""
    import json
    shm = json.loads(config.model_file("SHM").read_text(encoding="utf-8"))
    saved = tmp_path / "SHM.json"                  # a copy: nothing under Resources/ is written

    def load_with(drive):
        doc = copy.deepcopy(shm)
        doc["variables"][0]["forcing"] = drive
        saved.write_text(json.dumps(doc), encoding="utf-8")
        return model_store.load_user_model(saved)

    loaded = load_with(copy.deepcopy(_SIN_DRIVE))
    assert (loaded["schema_version"], loaded.get("entry_points")) == (4, [{"name": "F_x"}]), loaded
    assert loaded["variables"][0] == {"name": "x", "drift": "(v) + F_x", "D": "0", "init": 1.0}, loaded["variables"]
    with pytest.raises(ValueError) as negative:
        load_with({"kind": "sin", "params": {"amp": -0.5, "freq": 10.0, "phase": 0.0, "offset": 0.0}})
    assert str(negative.value) == (
        "Variable 'x': forcing amp must be >= 0 (got -0.5). An amplitude is a magnitude: a drive's sign is set by its "
        "phase (or, for an exponential drive, by its sign), and the amplitude's saved box starts at 0."), negative.value
    with pytest.raises(ValueError) as short:
        load_with({"kind": "sin", "params": {"amp": 0.5}})
    assert str(short.value) == "Variable 'x': sin forcing needs exactly ['amp', 'freq', 'offset', 'phase'].", short.value


def test_a_version_3_drift_with_a_drive_is_compiled_as_written_before_it_migrates(tmp_path):
    """The migration writes a driven variable's drift as (drift) + F_x, which would change how a malformed one parses:
    the bracket it adds would close an unbalanced one, and an empty drift would be refused in other words, naming a
    name its author never wrote. So a version-3 file with a drive is compiled as it is written before it migrates: a
    drift of -k1*x) + (y, or an empty one, is refused at load, in the model builder's view and at save, each in the
    words today's compile of the file gives, and nothing is saved. A version-3 file without a drive is compiled once,
    as it always was: reading it takes it, and compiling it refuses it in the same words."""
    import json
    name = "UMTESTBADDRIFT"
    path = tmp_path / f"{name}.json"
    try:
        for drift in ("-k1*x) + (y", ""):
            doc = _doc_version_3(name, _SIN_DRIVE)
            doc["variables"][0]["drift"] = drift
            with pytest.raises(ModelParseError) as as_written:
                parse_user_model(doc["variables"])               # today's compile, of the file as it is written
            today = str(as_written.value)
            assert (today == "dx/dt: expression is empty." if not drift
                    else today.startswith("dx/dt: could not parse '-k1*x) + (y' (")), today
            path.write_text(json.dumps(doc), encoding="utf-8")
            for read in (lambda: model_store.load_user_model(path), lambda: model_store.builder_view(path),
                         lambda: model_store.save_user_model(doc)):
                with pytest.raises(ModelParseError) as refused:
                    read()
                assert str(refused.value) == today, (drift, str(refused.value))
            assert not config.model_file(name).exists(), "a refused model was saved"

        undriven = _doc_version_3(name)
        undriven["variables"][0]["drift"] = "-k1*x) + (y"
        path.write_text(json.dumps(undriven), encoding="utf-8")
        loaded = model_store.load_user_model(path)
        assert model_store.builder_view(path)[1] is None
        with pytest.raises(ModelParseError) as compiled:
            model_store.compile_model(loaded)
        assert str(compiled.value).startswith("dx/dt: could not parse '-k1*x) + (y' ("), compiled.value
    finally:
        _remove_user_model(name)


def test_reading_a_model_file_rewrites_nothing_on_disk(tmp_path):
    """Reading a model file never writes it: loading a copy of each model shipped with PRISM (SHM and SHM2, both
    version 1, and the typed hair-bundle model, version 4, which every start reads), compiling it and taking its view
    for the model builder leave its bytes and its modification time as they were, and so do those of a version-3 file
    with a drive, which reads as version 4. An older file becomes version 4 only when it is saved."""
    import json
    import shutil
    files = []
    for name in ("HAIRBUNDLEGATINGSPRING3D", "SHM", "SHM2"):
        copied = tmp_path / f"{name}.json"
        shutil.copy2(config.model_file(name), copied)
        files.append(copied)
    assert json.loads(files[0].read_text(encoding="utf-8"))["schema_version"] == 4
    driven = tmp_path / "UMTESTTHREE.json"
    driven.write_text(json.dumps(_doc_version_3(forcing_entry=_SIN_DRIVE)), encoding="utf-8")
    files.append(driven)
    for path in files:
        held = (path.read_bytes(), path.stat().st_mtime_ns)
        doc = model_store.load_user_model(path)
        model_store.compile_model(doc)
        model_store.builder_view(path)
        assert (path.read_bytes(), path.stat().st_mtime_ns) == held, f"reading {path.name} rewrote it"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "HAIRBUNDLEGATINGSPRING3D.json", "SHM.json", "SHM2.json", "UMTESTTHREE.json"]


def test_a_version_4_file_is_checked_strictly(tmp_path):
    """A version-4 file is read strictly, the shape of every part checked before anything is compiled, so that no
    part misspelt or misplaced is read as a part left out: a model read without its entry points would fall back to
    the drive per variable, the one chi mode fills. The hair bundle's file, which uses every part, loads and compiles
    as written; each case below, one or more per rule of the file's shape, is refused at load, the message naming the
    key or the name at fault. The name, the boxes and the display scales are told as a version-3 file's are."""
    import json
    path = tmp_path / "UMTESTFOUR.json"

    def load(doc):
        path.write_text(json.dumps(doc), encoding="utf-8")
        return model_store.load_user_model(path)

    loaded = load(_doc_version_4())
    assert loaded == _doc_version_4()
    assert model_store.compile_model(loaded).entry_names == ["F"]

    cases = []
    doc = _doc_version_4()
    doc["entry_point"] = doc.pop("entry_points")
    cases.append(("a misspelt top-level key", doc, ["'entry_point'"]))
    doc = _doc_version_4()
    doc["intermediate"] = doc.pop("intermediates")
    cases.append(("another misspelt top-level key", doc, ["'intermediate'"]))
    doc = _doc_version_4()
    doc["variables"][0]["forcing"] = None
    cases.append(("a variable with a drive of its own", doc, ["'forcing'", "entry points"]))
    doc = _doc_version_4()
    doc["variables"][1]["noise"] = "0"
    cases.append(("a variable with a key of no meaning", doc, ["'noise'", "'xa'"]))
    doc = _doc_version_4()
    doc["variables"][0]["drift"] = 5
    cases.append(("a drift that is not text", doc, ["Variable 'x'", "drift", "text", "5"]))
    doc = _doc_version_4()
    doc["variables"][2]["D"] = None
    cases.append(("a noise strength that is not text", doc, ["Variable 'c'", "noise strength", "text", "None"]))
    doc = _doc_version_4()
    doc["params"]["k"]["lo"] = 3.0
    cases.append(("a box upside down", doc, ["Parameter 'k': lo must be < hi (got [3.0, 2.0])."]))
    doc = _doc_version_4()
    doc["params"]["p"] = {"value": 0.5, "lo": 0.0, "hi": 1.0, "box": "linear"}
    cases.append(("a parameter named like an intermediate", doc, ["'p'", "intermediate"]))
    doc = _doc_version_4()
    doc["params"]["f_scale"] = {"value": 0.5, "lo": 0.0, "hi": 1.0, "box": "linear"}
    cases.append(("a parameter named like a scale", doc, ["'f_scale'", "scale"]))
    for clash, part in (("F", "an entry point"), ("T", "an input of the derived scale"), ("k_B", "a constant")):
        doc = _doc_version_4()
        doc["params"][clash] = {"value": 0.5, "lo": 0.0, "hi": 1.0, "box": "linear"}
        cases.append((f"a parameter named like {part}", doc, [f"'{clash}'", part]))
    doc = _doc_version_4()
    doc["intermediates"][1] = {"name": "p", "expression": "1/(1 + a*exp(-beta*(x - xa)))"}
    cases.append(("an intermediate with a misspelt key", doc, ["'p'", "'expression'"]))
    doc = _doc_version_4()
    doc["entry_points"] = [{"name": "F", "unit": "N"}]
    cases.append(("a unit without a scale", doc, ["'F'", "x_scale / t_scale"]))
    doc = _doc_version_4()
    del doc["entry_points"][0]["scale"]
    cases.append(("a derived scale without a scale", doc, ["'F'", "'derived'"]))
    doc = _doc_version_4()
    del doc["entry_points"][0]["unit"]
    cases.append(("a scale without a unit", doc, ["'F'", "unit"]))
    doc = _doc_version_4()
    doc["entry_points"][0]["derive"] = doc["entry_points"][0].pop("derived")
    cases.append(("an entry point with a misspelt key", doc, ["'F'", "'derive'"]))
    doc = _doc_version_4()
    doc["entry_points"][0]["derived"]["input"] = doc["entry_points"][0]["derived"].pop("inputs")
    cases.append(("a derived scale with a misspelt key", doc, ["'F'", "'input'"]))
    doc = _doc_version_4()
    doc["constants"]["k_B"] = {"value": 1.380649e-23}
    cases.append(("a constant without a unit", doc, ["'k_B'", "unit"]))
    doc = _doc_version_4()
    doc["constants"]["k_B"]["value"] = "1.380649e-23"
    cases.append(("a constant's value as text", doc, ["'k_B'", "number"]))
    for what, doc, needles in cases:
        with pytest.raises(ValueError) as refused:
            load(doc)
        assert all(needle in str(refused.value) for needle in needles), (what, str(refused.value))


def test_a_variable_may_start_at_random_from_a_range(tmp_path):
    """A version-4 variable's start, its init, is a finite number, or a range it is drawn from at random:
    {"draw": "whole", "lo": a, "hi": b}, a whole number from a to b inclusive, the built-in hair-bundle model's rule for
    its positions, or {"draw": "uniform", "lo": a, "hi": b}, a number between a and b, for a model on a continuous
    scale. A model with all three forms loads and compiles, each start as written, and so does a whole range that
    holds one number. Saved, its model file keeps each range, and its first cell file, a template of one preparation,
    starts each drawn variable at its range's lo. A whole range may reach the whole numbers numpy draws on every
    computer, from -2147483648 to 2147483647 (its draw is 32 bits wide on Windows), and a start is drawn from those very
    edges. Every other start is refused when the file is read, the sentence naming the variable and the key at fault: a
    range upside down, a whole draw with a bound that is not whole, or one past those whole numbers, which would
    otherwise fail at the first draw in numpy's own words, a uniform draw with nothing between its bounds, a draw of no
    known kind, a range with a bound left out, a bound not finite or not a number, a key of no meaning, and a start
    that is neither a number nor a range. A file of version 1 to 3 declares no range: its start stays a number, checked
    as it always was."""
    import json
    from types import SimpleNamespace

    from core.SBI.Priors.user_prior import drawn_inits
    path = tmp_path / "UMTESTSTART.json"

    def load(doc):
        path.write_text(json.dumps(doc), encoding="utf-8")
        return model_store.load_user_model(path)

    def starting(**starts):
        """The hair bundle's version-4 doc, each variable named in ``starts`` starting as it says."""
        doc = _doc_version_4("UMTESTSTART")
        for v in doc["variables"]:
            v["init"] = starts.get(v["name"], v["init"])
        return doc

    whole, uniform = {"draw": "whole", "lo": 0, "hi": 9}, {"draw": "uniform", "lo": -0.5, "hi": 1.5}
    loaded = load(starting(x=whole, xa=uniform))
    assert [v["init"] for v in loaded["variables"]] == [whole, uniform, 0.5], loaded["variables"]
    assert model_store.compile_model(loaded).var_names == ["x", "xa", "c"]
    one = {"draw": "whole", "lo": 1, "hi": 1}
    assert load(starting(c=one))["variables"][2]["init"] == one
    lowest, highest = -2 ** 31, 2 ** 31 - 1
    widest = {"draw": "whole", "lo": lowest, "hi": highest}
    edges = load(starting(x={**widest, "hi": lowest}, xa=widest, c={**widest, "lo": highest}))
    drawn = drawn_inits(SimpleNamespace(variables=edges["variables"]), 256, np.random.RandomState(0),
                        dtype=torch.float64)
    assert drawn[:, 0].eq(lowest).all() and drawn[:, 2].eq(highest).all(), drawn
    assert lowest <= float(drawn[:, 1].min()) < float(drawn[:, 1].max()) <= highest, drawn[:, 1]
    try:
        model_store.save_user_model(starting(x=whole, xa=uniform))
        written = json.loads(config.model_file("UMTESTSTART").read_text(encoding="utf-8"))
        assert [v["init"] for v in written["variables"]] == [whole, uniform, 0.5], written["variables"]
        cell = file_manager.parse_values_file(str(config.cells_folder("umteststart") / "default.txt"))[0]
        assert cell == {"x_init": 0.0, "xa_init": -0.5, "c_init": 0.5}, cell
    finally:
        _remove_user_model("UMTESTSTART")

    cases = (
        ("a whole range upside down", {"draw": "whole", "lo": 9, "hi": 0}, ["'lo'", "'hi'"]),
        ("a uniform range upside down", {"draw": "uniform", "lo": 1.5, "hi": -0.5}, ["'lo'", "'hi'"]),
        ("a whole draw with a bound that is not whole", {"draw": "whole", "lo": 0, "hi": 9.5},
         ["'hi'", "whole number"]),
        ("a whole bound past the whole numbers numpy draws", {"draw": "whole", "lo": 0, "hi": 2 ** 31},
         ["'hi'", "-2147483648", "2147483647", "2147483648"]),
        ("a whole bound below them", {"draw": "whole", "lo": -2 ** 31 - 1, "hi": 0}, ["'lo'", "-2147483649"]),
        ("a whole bound far past them", {"draw": "whole", "lo": 0, "hi": 1e30}, ["'hi'", "2147483647"]),
        ("a uniform draw with lo equal to hi", {"draw": "uniform", "lo": 1.0, "hi": 1.0}, ["'lo'", "'hi'"]),
        ("a draw of no known kind", {"draw": "normal", "lo": 0, "hi": 1}, ["'draw'", "'normal'"]),
        ("a range without its hi", {"draw": "whole", "lo": 0}, ["'hi'"]),
        ("a bound that is not finite", {"draw": "uniform", "lo": 0.0, "hi": math.inf}, ["'hi'", "finite"]),
        ("a bound that is not a number", {"draw": "whole", "lo": "0", "hi": 9}, ["'lo'", "number"]),
        ("a key of no meaning", {"draw": "whole", "lo": 0, "hi": 9, "step": 1}, ["'step'"]),
        ("a start neither a number nor a range", [0, 9], ["'init'"]),
    )
    for what, start, needles in cases:
        with pytest.raises(ValueError) as refused:
            load(starting(xa=start))
        said = str(refused.value)
        assert "'xa'" in said and all(needle in said for needle in needles), (what, said)

    older = _doc_version_3("UMTESTSTART")
    older["variables"][0]["init"] = dict(whole)
    with pytest.raises(TypeError):                 # as such a start always was: it is not a number
        load(older)


def test_unknown_versions_are_refused(tmp_path):
    """A model file is read at versions 1 to 4 alone: 0, 5 and the text "4" are each refused at load and at save, the
    message naming the version given and saying that versions 1 to 4 are read, and nothing is written."""
    import json
    name = "UMTESTVERSION"
    path = tmp_path / f"{name}.json"
    for version in (0, 5, "4"):
        doc = {**_doc_version_4(name), "schema_version": version}
        path.write_text(json.dumps(doc), encoding="utf-8")
        for read in (model_store.load_user_model, model_store.save_user_model):
            with pytest.raises(ValueError) as refused:
                read(path if read is model_store.load_user_model else doc)
            said = str(refused.value)
            assert "versions 1 to 4" in said and repr(version) in said, (version, read.__name__, said)
    assert not config.model_file(name).exists(), "a refused model was saved"
    assert not config.model_folder(name).exists(), "a refused model's folder was made"


def test_a_save_writes_version_4():
    """A save writes version 4 whatever version it is handed: a version-1 document is written with
    "schema_version": 4 and variables without a forcing key, and a version-3 document with a drive is written with
    its entry point, its drift naming it. Neither bounds nor cell file declares a drive parameter: each keeps the
    Forcing section's heading, empty, as the files of a model without a drive always have."""
    import json
    name, folder = "UMTESTSAVED", "umtestsaved"
    json_path = config.model_file(name)

    def files_have_no_drive():
        _, _, declared, _ = file_manager.parse_bounds_file(str(config.bounds_folder(folder) / "default.txt"))
        assert list(declared) == [], declared
        for kind in (config.bounds_folder(folder), config.cells_folder(folder)):
            lines = (kind / "default.txt").read_text(encoding="utf-8").splitlines()
            assert lines[-1] == "# Forcing Parameters" and lines[-2].startswith("t_scale"), (kind, lines)

    try:
        model_store.save_user_model(_doc(name))
        written = json.loads(json_path.read_text(encoding="utf-8"))
        assert written["schema_version"] == 4, written["schema_version"]
        assert [sorted(v) for v in written["variables"]] == [["D", "drift", "init", "name"]] * 2, written
        assert "entry_points" not in written, written
        files_have_no_drive()

        model_store.save_user_model(_doc_version_3(name, _SIN_DRIVE))
        written = json.loads(json_path.read_text(encoding="utf-8"))
        assert (written["schema_version"], written.get("entry_points")) == (4, [{"name": "F_x"}]), written
        assert written["variables"] == [{"name": "x", "drift": "(-k1*x) + F_x", "D": "d0", "init": 0.1},
                                        {"name": "y", "drift": "-y + x", "D": "0", "init": 0.0}], written
        files_have_no_drive()
    finally:
        _remove_user_model(name)


def test_a_model_with_a_drive_is_still_refused_by_inference(tmp_path, monkeypatch):
    """A model of one's own with a drive is registered but refused by parameter inference, whichever version declares
    it: a version-3 file with a drive, as the builder used to save it, whose drive is read as an entry point now, and
    which registering leaves on disk as it was; the same model saved now, as version 4 with its entry point; and a
    version-4 model that declares one. For each, user_model_has_forcing is True and is_sbi_user_model False; the same
    model without its drive is admitted. Every model's folder is a folder of this test's own, the file written by hand
    among them, so that the real inputs are never touched."""
    import json
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "Models")
    names = ("UMTESTDRIVEN", "UMTESTRESAVED", "UMTESTENTRY", "UMTESTUNDRIVEN")
    on_disk = config.model_file(names[0])
    with_entry = {"schema_version": 4, "name": names[2],
                  "variables": [{"name": "x", "drift": "-k1*x + F", "D": "d0", "init": 0.1}],
                  "entry_points": [{"name": "F"}],
                  "params": _doc_version_3()["params"], "rescale": {"x_scale": 10.0, "t_scale": 0.01}}
    try:
        on_disk.parent.mkdir(parents=True, exist_ok=True)
        on_disk.write_text(json.dumps(_doc_version_3(names[0], _SIN_DRIVE), indent=2), encoding="utf-8")
        held = (on_disk.read_bytes(), on_disk.stat().st_mtime_ns)
        model_store.save_user_model(_doc_version_3(names[1], _SIN_DRIVE))
        model_store.save_user_model(with_entry)
        model_store.save_user_model(_doc_version_3(names[3]))
        registry.load_user_models()
        assert [p.name for p, _ in registry.load_errors if p.stem in names] == [], registry.load_errors
        for name, driven in zip(names, (True, True, True, False)):
            assert name in config.VALID_MODELS, name
            assert registry.user_model_has_forcing(name) is driven, name
            assert registry.is_sbi_user_model(name) is (not driven), name
        assert registry.get(names[0]).compiled.entry_names == ["F_x"]
        assert (on_disk.read_bytes(), on_disk.stat().st_mtime_ns) == held, "registering the version-3 file rewrote it"
    finally:
        for name in names:
            _remove_user_model(name)
        registry.load_user_models()


def test_the_drive_width_follows_the_entry_points(monkeypatch):
    """A drive is as wide as the model reads it: one channel per variable for a model without entry points, the drive
    chi mode fills, and one per entry point otherwise, so n_force_channels gives 2 and 1 for these two models of two
    variables. Today's stability screen (core.SBI.prior_screen.simulator_screen), run by the prior's sweep and its walk,
    hands every simulation a zero drive that wide and runs; a model with one entry point refuses a drive two channels
    wide. The screen on the model's own kernel hands none: its recordings are spontaneous."""
    from core.rng import seeded
    from core.SBI.prior_screen import simulator_screen
    from core.SBI.Priors.user_prior import UserPrior
    variables = [{"name": "x", "drift": "-k*x + y", "D": "d0", "init": 0.1},
                 {"name": "y", "drift": "x - 2*y", "D": "0", "init": 0.0}]
    driven = [{**variables[0], "drift": "-k*x + y + F"}, variables[1]]
    models = {"UMTESTWIDE": (variables, parse_user_model(variables), 2),
              "UMTESTNARROW": (driven, parse_user_model(driven, (), [{"name": "F"}]), 1)}
    real, widths = registry.make_user_simulator, []

    def simulator(spec, params, force, *args, **kwargs):
        widths.append(force.shape[1])
        return real(spec, params, force, *args, **kwargs)

    monkeypatch.setattr(registry, "make_user_simulator", simulator)
    t = torch.linspace(0.0, 2.0, 41)
    bounds = [(0.5, 1.5), (0.01, 0.1)]
    try:
        for name, (declared, compiled, width) in models.items():
            spec = registry.ModelSpec(name, list(compiled.param_names), is_user_model=True, n_vars=2,
                                      variables=copy.deepcopy(declared), compiled=compiled)
            registry.register(spec)
            assert forcing.n_force_channels(name, {}, 2) == width, name
            prior = UserPrior(spec, screen=simulator_screen(spec, False))
            prior.sweep_device = torch.device("cpu")      # what construct_prior resolves on a computer without a card
            del widths[:]
            with seeded(0, prior.sweep_device):          # seeded and given back, so no later test sees the seed
                swept = prior._global_map(t, 2, bounds, 1, 8, 2, False, False)
                walked = prior._local_map(t, swept, 4, 2, len(swept) + 4, 0.01, 1, False, False, bounds)
            assert len(swept) == 8 and set(map(tuple, swept)) <= set(walked), name
            assert len(widths) >= 3 and set(widths) == {width}, (name, widths)
            with pytest.raises(RuntimeError, match="one channel per"):
                real(spec, torch.tensor([[1.0, 0.05]]), torch.zeros(1, 3 - width, 41), torch.tensor([[0.1, 0.0]]), t)
    finally:
        for name in models:
            registry.unregister(name)


def test_a_fixed_start_is_unchanged(monkeypatch):
    """A model whose starts are all numbers starts where it always did, in every place a start is made, and draws
    nothing there: each place gives its declared starts in single precision, moved to the run's precision and
    broadcast, the same bits in the same layout as before a start could be drawn, and leaves numpy's global stream where
    it was. Checked for SHM as it ships, a version-1 file, and for a version-3 file as the builder used to save it, in
    single and double precision: user_prior.drawn_inits itself; training's starts (pipeline._training_inits); the
    Fisher rotation's and an observation's with no cell (decorrelate._default_inits, orchestrator._observation_inits);
    and, for the version-3 model, which has parameters to sweep, the starts the prior's stability sweep and its walk
    hand the simulator through today's screen (core.SBI.prior_screen.simulator_screen). SHM has no parameter, so no
    prior is ever built for it."""
    import json
    from core import cli, orchestrator
    from core.rng import seeded
    from core.SBI import decorrelate
    from core.SBI.prior_screen import simulator_screen
    from core.SBI.Priors.user_prior import UserPrior, drawn_inits
    cpu, name = torch.device("cpu"), "UMTESTFIXEDSTART"
    before = set(registry.user_model_names())
    handed, real = [], registry.make_user_simulator

    def simulator(spec, params, force, inits, *args, **kwargs):
        handed.append(inits)
        return real(spec, params, force, inits, *args, **kwargs)

    def declared(spec, rows, dtype):
        """The start every place made for a model of one's own before a start could be drawn."""
        row = torch.tensor([[float(v["init"]) for v in spec.variables]], dtype=torch.float32)
        return row.to(dtype).expand(rows, -1)

    def same(got, want) -> bool:
        return (got.dtype == want.dtype and got.shape == want.shape and got.stride() == want.stride()
                and torch.equal(got, want))

    def leaves_numpy(make):
        """What ``make`` returns, once it is known to have left numpy's global stream where it stood."""
        held = np.random.get_state()
        made = make()
        now = np.random.get_state()
        assert now[0] == held[0] and np.array_equal(now[1], held[1]) and now[2:] == held[2:], "numpy was drawn from"
        return made

    monkeypatch.setattr(registry, "make_user_simulator", simulator)
    try:
        model_store.save_user_model(_doc_version_3(name))              # its bounds, cell and units files
        config.model_file(name).write_text(json.dumps(_doc_version_3(name), indent=2), encoding="utf-8")
        registry.load_user_models()
        assert [p.name for p, _ in registry.load_errors if p.stem in ("SHM", name)] == [], registry.load_errors
        t = torch.linspace(0.0, 2.0, 41)
        for model in ("SHM", name):
            spec = registry.get(model)
            for dtype in (torch.float32, torch.float64):
                hw = config.DeviceConfig(device=cpu, dtype=dtype, batch_size=8)
                cfg = cli.make_sim_config(model, spec.labels, spec.state_dep_drift,
                                          str(config.bounds_folder(model.lower()) / "default.txt"), hw=hw)
                assert not cfg.inits_dict, "the premise: a configuration made with no cell"
                places = (("drawn_inits", 16, lambda: drawn_inits(spec, 16, np.random, dtype=dtype, device=cpu)),
                          ("training", 16, lambda: pipeline._training_inits(model, 16, 2, dtype, cpu)),
                          ("the Fisher rotation", 1, lambda: decorrelate._default_inits(cfg, dtype, cpu)),
                          ("an observation with no cell", 1, lambda: orchestrator._observation_inits(cfg)))
                with seeded(3, cpu):
                    for where, rows, make in places:
                        got = leaves_numpy(make)
                        assert same(got, declared(spec, rows, dtype)), (model, dtype, where, got)
                    if model == "SHM":
                        continue
                    prior = UserPrior(spec, dtype, screen=simulator_screen(spec, spec.state_dep_drift))
                    prior.sweep_device = cpu                  # construct_prior's choice on a computer without a card
                    bounds = [limits for _value, limits in cfg.params_dict.values()]
                    del handed[:]
                    leaves_numpy(lambda: prior._global_map(t, 2, bounds, 1, 8, 2, False, spec.state_dep_drift))
                    leaves_numpy(lambda: prior._local_map(t, [[1.0, 0.05]], 4, 2, 1, 0.01, 1, False,
                                                          spec.state_dep_drift, bounds))
                    assert len(handed) == 3, len(handed)       # the sweep's two rounds and the walk's one
                    assert all(same(inits, declared(spec, 4, dtype)) for inits in handed), (dtype, handed)
    finally:
        _remove_user_model(name)
        for added in set(registry.user_model_names()) - before:
            registry.unregister(added)


def test_a_model_round_trips_through_the_builder_and_back():
    """Build a model in the screen, save it, load it back, and the form assembles the SAME document.

    The builder is the one surface where a user types a model from nothing, and every field it drops
    on the way back is silent: a box coordinate or an initial condition that quietly reverts to its
    default would be discovered only by a later run that behaved differently from the form the
    operator was looking at. The pieces are individually tested -- ``_ParamRow`` preserves a custom
    box across a re-detect, ``model_store`` emits a parseable triple -- but nothing has ever asserted
    that the WHOLE path is lossless.

    Exercises the fields most likely to be lost: a log box with a positive lower bound, a non-default
    initial condition, and both display scales. The document the form assembles is version 4, its
    variables carrying no forcing key. Writes a throwaway UMTEST* model into the real Resources tree
    and removes it in a finally -- the convention every other round trip in this file follows.

    Every typed value differs from its box's default, and the model is read back into a FRESH
    screen: ``reset()`` never clears the scales, so a reload into the screen that saved -- or a
    value equal to the default -- would pass even if ``load_existing`` never set it.
    """
    from core.gui.screens.model_builder_screen import ModelBuilderScreen

    qt_app()
    name = "UMTESTRT"
    try:
        mb = build_part(ModelBuilderScreen)
        mb.name_edit.setText(name)
        mb.vars_edit.setText("x, y")
        mb._set_variables()
        mb._var_rows[0].drift.setText("-k1*x")
        mb._var_rows[0].noise.setText("d0")
        mb._var_rows[0].init.setText("0.1")
        mb._var_rows[1].drift.setText("-y + x")
        mb._var_rows[1].noise.setText("0")
        mb._var_rows[1].init.setText("0.0")
        mb.x_scale.setText("25.0")                    # not the boxes' 10.0 / 0.01 defaults
        mb.t_scale.setText("0.02")
        mb._detect_params()
        assert list(mb._param_fields) == ["k1", "d0"], list(mb._param_fields)
        mb._param_fields["k1"].set_spec(1.0, 0.5, 1.5, "linear")
        mb._param_fields["d0"].set_spec(0.05, 0.01, 0.1, "log")   # a log box needs min > 0

        before = mb._assemble_doc()
        assert before["schema_version"] == 4, before["schema_version"]
        assert [sorted(v) for v in before["variables"]] == [["D", "drift", "init", "name"]] * 2, before["variables"]
        mb._save()
        assert mb.status.text().startswith(f"Saved '{name}'"), mb.status.text()

        reloaded = build_part(ModelBuilderScreen)     # shares no state with the screen that saved
        reloaded.load_existing(name)
        after = reloaded._assemble_doc()
        assert after == before, \
            [k for k in set(before) | set(after) if before.get(k) != after.get(k)]
    finally:
        _remove_user_model(name)


def _live_inputs(builder) -> list:
    """The model builder's controls a person could type into or press now: its boxes, pickers, check boxes and
    buttons, the way back to the list aside (the help badges are no input)."""
    from PySide6.QtWidgets import QCheckBox, QComboBox, QLineEdit, QPushButton
    found = (builder.findChildren(QLineEdit) + builder.findChildren(QComboBox) + builder.findChildren(QCheckBox)
             + [b for b in builder.findChildren(QPushButton) if b.text() != "Back to your models"])
    return [w for w in found if w.isEnabled()]


def test_the_builder_has_no_drive_boxes():
    """A drive is no longer declared per variable, so a variable's row in the model builder holds its drift, its noise
    strength and its initial condition, and nothing else; and the document the builder assembles is version 4, its
    variables carrying no forcing key."""
    from PySide6.QtWidgets import QAbstractButton, QComboBox, QLineEdit
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    qt_app()
    mb = build_part(ModelBuilderScreen)
    mb.name_edit.setText("UMTESTNODRIVE")
    mb.vars_edit.setText("x, y")
    mb._set_variables()
    for row in mb._var_rows:
        assert set(row.findChildren(QLineEdit)) == {row.drift, row.noise, row.init}, row.var_name
        assert row.findChildren(QComboBox) == [], row.var_name
        assert [b for b in row.findChildren(QAbstractButton) if b.objectName() != "helpBadge"] == [], row.var_name
    mb._var_rows[0].drift.setText("-k*x + y")
    mb._var_rows[0].noise.setText("d0")
    mb._var_rows[1].drift.setText("x - y")
    mb._detect_params()
    doc = mb._assemble_doc()
    assert doc["schema_version"] == 4, doc["schema_version"]
    assert doc["variables"] == [{"name": "x", "drift": "-k*x + y", "D": "d0", "init": 0.0},
                                {"name": "y", "drift": "x - y", "D": "0", "init": 0.0}], doc["variables"]


def test_the_builder_opens_a_model_that_uses_version_4_parts_read_only(tmp_path, monkeypatch):
    """A model that uses a part the builder cannot show yet opens read-only, for a save from the builder writes only
    what its form holds, and would drop the part. A hand-written model with a named intermediate opens with its fields
    filled from its file, its parameters as the file lists them; every input, Validate and Save are disabled, and the
    status line says why. Save and Validate pressed all the same do nothing: the status line stays and nothing is
    saved. reset() makes the form editable again, and a model typed then validates. A version-3 file with a drive
    opens read-only too, its drive an entry point now, and neither file is rewritten. A model that uses every part
    names the three. The two files are written by hand into a folder of models of this test's own, so that the real
    inputs are never touched."""
    import json
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    qt_app()
    saves = []
    monkeypatch.setattr(model_store, "save_user_model", saves.append)
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "Models")
    four, three = "UMTESTREADONLY", "UMTESTREADTHREE"
    paths = {name: config.model_file(name) for name in (four, three)}
    box = {"value": 1.0, "lo": 0.5, "hi": 2.0, "box": "linear"}
    with_intermediate = {"schema_version": 4, "name": four,
                         "variables": [{"name": "x", "drift": "-k*q", "D": "d0", "init": 0.1}],
                         "intermediates": [{"name": "q", "expr": "x - c0"}],
                         "params": {"k": dict(box), "d0": {**box, "value": 0.05, "lo": 0.01, "hi": 0.1},
                                    "c0": dict(box)},
                         "rescale": {"x_scale": 10.0, "t_scale": 0.01}}
    try:
        for path in paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        paths[four].write_text(json.dumps(with_intermediate, indent=2), encoding="utf-8")
        paths[three].write_text(json.dumps(_doc_version_3(three, _SIN_DRIVE), indent=2), encoding="utf-8")
        held = {name: (path.read_bytes(), path.stat().st_mtime_ns) for name, path in paths.items()}
        mb = build_part(ModelBuilderScreen)
        assert mb.name_edit in _live_inputs(mb), "the premise: a fresh form takes input"
        for name, parts in ((four, "named intermediates"), (three, "entry points")):
            reason = (f"This model uses {parts}, which the model builder cannot show yet. It is open read-only, so "
                      f"that a save cannot drop them.")
            mb.load_existing(name)
            assert mb.status.text() == reason, mb.status.text()
            assert _live_inputs(mb) == [], [(type(w).__name__, getattr(w, "text", lambda: "")()) for w in _live_inputs(mb)]
            assert not mb.btn_validate.isEnabled() and not mb.btn_save.isEnabled()
            on_disk = model_store.load_user_model(paths[name])
            assert mb.name_edit.text() == name
            assert [row.drift.text() for row in mb._var_rows] == [v["drift"] for v in on_disk["variables"]]
            assert {p: row.spec() for p, row in mb._param_fields.items()} == {
                p: (e["value"], e["lo"], e["hi"], e["box"]) for p, e in on_disk["params"].items()}
            assert list(mb._param_fields) == list(on_disk["params"]), "the parameters are not the file's"
            mb._save()
            mb._validate_clicked()
            assert mb.status.text() == reason, f"a press did something on a read-only form: {mb.status.text()}"
            assert saves == []
            assert (paths[name].read_bytes(), paths[name].stat().st_mtime_ns) == held[name], f"{name} was rewritten"
        assert mb._var_rows[0].drift.text() == "(-k1*x) + F_x"

        mb.reset()
        live = _live_inputs(mb)
        assert {mb.name_edit, mb.vars_edit} <= set(live) and mb.btn_validate in live and mb.btn_save in live
        assert mb.status.text() == ""
        mb.name_edit.setText("UMTESTAFTER")
        mb.vars_edit.setText("x")
        mb._set_variables()
        mb._var_rows[0].drift.setText("-k*x")
        mb._detect_params()
        assert mb._var_rows[0].drift in _live_inputs(mb)
        mb._validate_clicked()
        assert mb.status.text().startswith("'UMTESTAFTER' is valid"), mb.status.text()
    finally:
        for name in paths:
            _remove_user_model(name)

    every = tmp_path / "UMTESTFOUR.json"
    every.write_text(json.dumps(_doc_version_4()), encoding="utf-8")
    assert model_store.builder_view(every)[1] == (
        "This model uses named intermediates, entry points and constants, which the model builder cannot show yet. "
        "It is open read-only, so that a save cannot drop them.")


def test_the_builder_opens_a_version_4_file_without_those_parts_for_editing(tmp_path):
    """A version-4 file that uses none of the parts the builder cannot show opens for editing, as an older file does,
    the form assembling the document the file holds, and its Save writes version 4 again. An older file becomes
    version 4 only when it is saved there: a version-1 file, as an older builder wrote it, and a shipped model are
    each opened without a byte or a modification time changing, and the first, saved, is version 4. The two models
    written here are written into a folder of models of this test's own, so that the real inputs are never touched;
    the shipped model is only read, where it stands."""
    import json
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    qt_app()
    name, older = "UMTESTEDITFOUR", "UMTESTEDITONE"
    doc = {"schema_version": 4, "name": name,
           "variables": [{"name": "x", "drift": "-k1*x", "D": "d0", "init": 0.1},
                         {"name": "y", "drift": "-y + x", "D": "0", "init": 0.0}],
           "params": _doc_version_3()["params"], "rescale": {"x_scale": 10.0, "t_scale": 0.01}}
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(config, "MODELS_PATH", tmp_path / "Models")
        json_path, older_path = (config.model_file(n) for n in (name, older))
        try:
            for path in (json_path, older_path):
                path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
            mb = build_part(ModelBuilderScreen)
            mb.load_existing(name)
            assert mb.status.text() == f"Editing '{name}'. Renaming saves a copy under the new name.", mb.status.text()
            live = _live_inputs(mb)
            assert {mb.name_edit, mb.vars_edit, mb._var_rows[0].drift} <= set(live)
            assert mb.btn_validate in live and mb.btn_save in live
            assert mb._assemble_doc() == doc
            mb._save()
            assert mb.status.text().startswith(f"Saved '{name}'"), mb.status.text()
            assert json.loads(json_path.read_text(encoding="utf-8")) == doc

            older_path.write_text(json.dumps(_doc(older), indent=2), encoding="utf-8")     # version 1
            held = (older_path.read_bytes(), older_path.stat().st_mtime_ns)
            mb.load_existing(older)
            assert mb.status.text() == f"Editing '{older}'. Renaming saves a copy under the new name.", (
                mb.status.text())
            assert mb.name_edit in _live_inputs(mb)
            assert (older_path.read_bytes(), older_path.stat().st_mtime_ns) == held, (
                "opening a version-1 file rewrote it")
            mb._save()
            assert mb.status.text().startswith(f"Saved '{older}'"), mb.status.text()
            written = json.loads(older_path.read_text(encoding="utf-8"))
            assert written["schema_version"] == 4, written["schema_version"]
            assert [sorted(v) for v in written["variables"]] == [["D", "drift", "init", "name"]] * 2, written
        finally:
            _remove_user_model(name)
            _remove_user_model(older)
            registry.load_user_models()

    shipped = config.model_file("SHM")
    held = (shipped.read_bytes(), shipped.stat().st_mtime_ns)
    mb.load_existing("SHM")
    assert mb.status.text() == "Editing 'SHM'. Renaming saves a copy under the new name.", mb.status.text()
    assert mb.name_edit in _live_inputs(mb)
    assert (shipped.read_bytes(), shipped.stat().st_mtime_ns) == held, "opening SHM rewrote it"


def test_a_model_opened_after_a_read_only_one_is_editable_and_shows_its_own_fields():
    """The list's Edit opens a model in the one builder Your own models holds, with no blank form between two
    openings. So a model the builder may edit, opened after one it opens read-only, must take back every input the
    read-only one disabled and show its own fields, none left from the first: Edit pressed on the typed hair-bundle
    model, which opens read-only, then on SHM2 leaves the form exactly as Edit on SHM2 alone leaves it, every input
    taking typing again, Validate and Save among them, and each box holding SHM2's name, variables, equations,
    parameters and scales. Both files are only read."""
    from PySide6.QtWidgets import QComboBox
    from core.gui.screens.models_screen import ModelsScreen
    qt_app()

    def form(builder) -> list:
        """What a person could type into or press on the builder now, each with what it shows."""
        return sorted((type(w).__name__, w.currentText() if isinstance(w, QComboBox) else w.text())
                      for w in _live_inputs(builder))

    paths = [config.model_file(name) for name in ("HAIRBUNDLEGATINGSPRING3D", "SHM2")]
    held = [(path.read_bytes(), path.stat().st_mtime_ns) for path in paths]
    models = build_part(ModelsScreen, on_saved=lambda name: None)
    builder = models.builder
    models._edit_user_model("HAIRBUNDLEGATINGSPRING3D")
    assert models.current_page() == "builder" and _live_inputs(builder) == [], "the premise: it opens read-only"
    models._edit_user_model("SHM2")
    alone = build_part(ModelsScreen, on_saved=lambda name: None)
    alone._edit_user_model("SHM2")

    editing = "Editing 'SHM2'. Renaming saves a copy under the new name."
    assert builder.status.text() == alone.builder.status.text() == editing, builder.status.text()
    assert form(builder) == form(alone.builder), "the form is not what Edit on SHM2 alone gives"
    live = set(_live_inputs(builder))
    assert {builder.name_edit, builder.vars_edit, builder.x_scale, builder.t_scale, builder.btn_validate,
            builder.btn_save} <= live, "an input the read-only model disabled stayed disabled"
    assert all({row.drift, row.noise, row.init} <= live for row in builder._var_rows)
    assert (builder.name_edit.text(), builder.vars_edit.text()) == ("SHM2", "x, v")
    assert [(row.drift.text(), row.noise.text(), row.init.text()) for row in builder._var_rows] == [
        ("v", "0", "1.0"), ("-k/m * x", "0", "1.0")]
    assert list(builder._param_fields) == ["k", "m"] and builder._param_fields["k"].value in live
    assert builder._assemble_doc() == alone.builder._assemble_doc()
    assert [(path.read_bytes(), path.stat().st_mtime_ns) for path in paths] == held, "opening a model rewrote it"


def test_a_random_start_opens_the_builder_read_only(tmp_path, monkeypatch):
    """The builder's form holds one number for a variable's start, so a model whose start is drawn at random opens
    read-only, as a model that uses another part the form cannot show: version_4_parts names its random starts, first,
    since the variables come first in the file, and builder_view's sentence carries them. Opened, the form shows a
    drawn start in words in its box and a number as it is; every input, Validate and Save are disabled, a press of
    either does nothing, and the file is not rewritten. A model whose starts are all numbers names no random starts.
    The file is written by hand into a folder of models of this test's own, so that the real inputs are never
    touched."""
    import json
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    qt_app()
    saves = []
    monkeypatch.setattr(model_store, "save_user_model", saves.append)
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "Models")
    name = "UMTESTRANDOMSTART"
    path = config.model_file(name)
    box = {"value": 1.0, "lo": 0.5, "hi": 2.0, "box": "linear"}
    drawn = {"draw": "uniform", "lo": -1.0, "hi": 1.0}
    doc = {"schema_version": 4, "name": name,
           "variables": [{"name": "x", "drift": "-k*x + y", "D": "d0", "init": drawn},
                         {"name": "y", "drift": "x - 2*y", "D": "0", "init": 0.0}],
           "params": {"k": dict(box), "d0": {**box, "value": 0.05, "lo": 0.01, "hi": 0.1}},
           "rescale": {"x_scale": 10.0, "t_scale": 0.01}}
    every = _doc_version_4()
    every["variables"][0]["init"] = {"draw": "whole", "lo": 0, "hi": 9}
    assert model_store.version_4_parts(doc) == ["random starts"]
    assert model_store.version_4_parts(every) == ["random starts", "named intermediates", "entry points", "constants"]
    assert model_store.version_4_parts(_doc_version_4()) == ["named intermediates", "entry points", "constants"]
    reason = ("This model uses random starts, which the model builder cannot show yet. It is open read-only, so that a "
              "save cannot drop them.")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        held = (path.read_bytes(), path.stat().st_mtime_ns)
        assert model_store.builder_view(path)[1] == reason
        mb = build_part(ModelBuilderScreen)
        mb.load_existing(name)
        assert mb.status.text() == reason, mb.status.text()
        live = _live_inputs(mb)
        assert live == [], [(type(w).__name__, getattr(w, "text", lambda: "")()) for w in live]
        assert [row.init.text() for row in mb._var_rows] == ["uniform from -1 to 1", "0.0"]
        mb._save()
        mb._validate_clicked()
        assert mb.status.text() == reason, f"a press did something on a read-only form: {mb.status.text()}"
        assert saves == []
        assert (path.read_bytes(), path.stat().st_mtime_ns) == held, "opening the model rewrote it"
    finally:
        _remove_user_model(name)


def test_model_store_rejects_unusable_values_and_names():
    """Values/names that would persist a registered-but-unstreamable model must fail at save time:
    t_scale past the transient budget, non-finite numbers, and Windows reserved device names."""
    doc = _doc("UMTESTVAL")
    for t_scale, needle in ((2.0, "t_scale must be below"), (float("inf"), "finite"),
                            (float("nan"), "finite")):
        try:
            model_store.save_user_model({**doc, "rescale": {"x_scale": 10.0, "t_scale": t_scale}})
        except ValueError as e:
            assert needle in str(e), e
        else:
            raise AssertionError(f"t_scale={t_scale} not refused")
    try:
        model_store.save_user_model({**doc, "params": {"k1": float("nan"), "d0": 0.05}})
    except ValueError as e:
        assert "finite" in str(e)
    else:
        raise AssertionError("nan param not refused")
    for name in ("NUL", "con", "Com3", "lpt9"):
        try:
            model_store.validate_name(name)
        except ValueError as e:
            assert "reserved Windows device name" in str(e), e
        else:
            raise AssertionError(f"reserved device name {name} not refused")
    assert not config.model_file("UMTESTVAL").exists()   # nothing persisted by the refusals


def test_stale_bounds_file_is_detected():
    """A hand-edited JSON whose param discovery order no longer matches the emitted Bounds file must
    raise a clear out-of-sync error instead of silently mis-binding values by position."""
    import json as _json
    from core import cli
    from core.SBI import run_guards
    name = "UMTESTSYNC"
    doc = {"schema_version": 1, "name": name,
           "variables": [{"name": "x", "drift": "mu*x - nu*x^3", "D": "d0", "init": 0.1,
                          "forcing": None}],
           "params": {"mu": 2.0, "nu": 5.0, "d0": 0.01},
           "rescale": {"x_scale": 10.0, "t_scale": 0.01}}
    try:
        model_store.save_user_model(doc)
        json_path = config.model_file(name)
        stale = _json.loads(json_path.read_text(encoding="utf-8"))
        stale["variables"][0]["drift"] = "-nu*x^3 + mu*x"          # same math, swapped discovery order
        json_path.write_text(_json.dumps(stale), encoding="utf-8")
        registry.load_user_models()
        cfg = cli.make_sim_config(name, list(registry.get(name).labels), registry.state_dep_drift(name),
                                  str(config.bounds_folder(name.lower()) / "default.txt"))
        try:
            run_guards._assert_user_model_in_sync(cfg)
        except ValueError as e:
            assert "out of sync" in str(e), e
        else:
            raise AssertionError("stale bounds file not detected")
    finally:
        _remove_user_model(name)
        registry.load_user_models()


def test_registry_load_collects_errors_without_raising(tmp_path, monkeypatch):
    """One valid + one corrupt file: the valid one registers, the corrupt one lands in load_errors --
    a bad file must never brick startup. Both are written into a folder of models of this test's own, the corrupt one
    by hand, so that the real inputs are never touched."""
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "Models")
    name = "UMTESTOK"
    corrupt = config.model_file("UMTESTBAD")
    try:
        model_store.save_user_model(_doc(name))
        corrupt.parent.mkdir(parents=True, exist_ok=True)
        corrupt.write_text("{ not json", encoding="utf-8")
        registry.load_user_models()
        assert name in config.VALID_MODELS
        assert any(p.name == "UMTESTBAD.json" for p, _ in registry.load_errors)
    finally:
        _remove_user_model("UMTESTBAD")
        _remove_user_model(name)
        registry.load_user_models()                                # leave a clean registry behind
    assert name not in config.VALID_MODELS


def test_combo_refresh_preserves_picker_selections(monkeypatch):
    """A user-model save/delete must NOT re-fire a panel's model-changed hook when the panel's model
    selection did not change (the hook resets the panel's pickers to their first entry); a DELETED
    selected model falls back to the first model step 1 lists and re-fires it. Step 1 lists the models a training on
    sets of recordings trains, read again at each save or delete."""
    from core.SBI import set_models
    trainable = ["HAIRBUNDLEGATINGSPRING3D"]
    monkeypatch.setattr(set_models, "trainable_models", lambda: tuple(trainable))
    qt_app()
    window = build_window()
    first = window.part("inference").config_panel
    fired = []
    monkeypatch.setattr(first, "_on_model_changed", lambda model: fired.append(model))
    registry.register(registry.ModelSpec("UMTESTCOMBO", ["a"], is_user_model=True, n_vars=1))
    try:
        trainable.append("UMTESTCOMBO")
        window._on_user_models_changed()
        listed = [first.model_combo.itemData(n) for n in range(first.model_combo.count())]
        assert "UMTESTCOMBO" in listed and fired == [], fired   # unchanged model -> no hook, untouched pickers
        first.model_combo.setCurrentText("UMTESTCOMBO")
    finally:
        registry.unregister("UMTESTCOMBO")
        trainable.remove("UMTESTCOMBO")
    del fired[:]
    window._on_user_models_changed()
    assert first.model_combo.currentText() == "HAIRBUNDLEGATINGSPRING3D" and fired == ["HAIRBUNDLEGATINGSPRING3D"]
    window.close()


# ── the model builder's check: a short integration on the plain stepping ────────────────────────────────────────────
@pytest.fixture
def builder_without_todays_solver(tmp_path, monkeypatch):
    """The model builder's screen class, its module imported afresh while today's solver cannot be imported, and every
    model's folder a folder of the test's own; the solver, the screen's module and the folder are put back after."""
    import importlib

    import core.gui.screens as screens
    import core.Solvers as solvers
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "Models")
    monkeypatch.setitem(sys.modules, "core.Solvers.sdeint", None)
    monkeypatch.delattr(solvers, "sdeint", raising=False)
    module = "core.gui.screens.model_builder_screen"
    held = sys.modules.get(module)
    monkeypatch.delitem(sys.modules, module, raising=False)
    if held is not None:
        monkeypatch.setattr(screens, "model_builder_screen", held)
    qt_app()
    return importlib.import_module(module).ModelBuilderScreen


def _typed_in(screen_class, name: str, drift: str, noise: str, init: str, boxes: dict):
    """A builder with one variable x typed in: its drift, its noise strength, its start and each parameter's value and
    box, at the builder's own time scale."""
    mb = build_part(screen_class)
    mb.name_edit.setText(name)
    mb.vars_edit.setText("x")
    mb._set_variables()
    mb._var_rows[0].drift.setText(drift)
    mb._var_rows[0].noise.setText(noise)
    mb._var_rows[0].init.setText(init)
    mb._detect_params()
    assert sorted(mb._param_fields) == sorted(boxes), list(mb._param_fields)
    for name_, (value, lo, hi) in boxes.items():
        mb._param_fields[name_].set_spec(value, lo, hi, "linear")
    return mb


def _spied(monkeypatch) -> list:
    """Each call of the plain stepping's ``integrate``, recorded as (its starts' dtype, its steps, its step), and run."""
    from core.Models import stepping
    calls, integrate = [], stepping.integrate

    def spy(compiled, inits, params, n_steps, dt, **kwargs):
        calls.append((inits.dtype, n_steps, dt))
        return integrate(compiled, inits, params, n_steps, dt, **kwargs)

    monkeypatch.setattr(stepping, "integrate", spy)
    return calls


def test_a_model_whose_short_integration_diverges_is_refused(builder_without_todays_solver, monkeypatch):
    """dx/dt = k x^2 from x = 1 at k = 1 runs off to infinity within the check's 100 steps of 0.05 (the frame interval
    over twice the builder's time scale, 0.01 s): Save refuses it with the check's sentence and writes nothing, the
    check run on the plain stepping in double precision while today's solver cannot be imported."""
    calls = _spied(monkeypatch)
    name = "UMTESTBLOWUP"
    mb = _typed_in(builder_without_todays_solver, name, "k*x^2", "0", "1", {"k": (1.0, 0.5, 2.0)})
    try:
        mb._save()
        assert "Validation integration diverged (NaN/inf)" in mb.status.text(), mb.status.text()
        assert calls == [(torch.float64, 100, pytest.approx(0.05))], calls
        assert not config.model_file(name).exists() and registry.get(name) is None
    finally:
        _remove_user_model(name)


def test_a_model_whose_short_integration_overflows_single_precision_is_refused(builder_without_todays_solver,
                                                                               monkeypatch):
    """dx/dt = k x at k = 40, noiseless, from x = 1: at the check's step of 0.05 each plain step triples x, and the 100
    steps reach 3^100, about 5e47, finite in double precision but past single precision's largest number, the precision
    the simulation kernel runs in. Save refuses it with the check's sentence and writes nothing, though the check
    integrates in double precision."""
    assert math.isfinite(3.0 ** 100) and 3.0 ** 100 > torch.finfo(torch.float32).max
    calls = _spied(monkeypatch)
    name = "UMTESTSINGLE"
    mb = _typed_in(builder_without_todays_solver, name, "k*x", "0", "1", {"k": (40.0, 20.0, 60.0)})
    try:
        mb._save()
        assert "Validation integration diverged (NaN/inf)" in mb.status.text(), mb.status.text()
        assert calls == [(torch.float64, 100, pytest.approx(0.05))], calls
        assert not config.model_file(name).exists() and registry.get(name) is None
    finally:
        _remove_user_model(name)


def test_a_sound_model_saves(builder_without_todays_solver, monkeypatch):
    """dx/dt = -k x with a noise strength d0, from x = 0.5: the check's short integration on the plain stepping stays
    finite, and Save writes the model and registers it, while today's solver cannot be imported."""
    calls = _spied(monkeypatch)
    name = "UMTESTSOUND"
    mb = _typed_in(builder_without_todays_solver, name, "-k*x", "d0", "0.5",
                   {"k": (1.0, 0.5, 2.0), "d0": (0.05, 0.01, 0.1)})
    try:
        mb._save()
        assert mb.status.text().startswith(f"Saved '{name}'"), mb.status.text()
        assert calls == [(torch.float64, 100, pytest.approx(0.05))], calls
        assert config.model_file(name).exists() and registry.get(name) is not None
    finally:
        _remove_user_model(name)


def test_builder_validate_refuses_while_a_task_runs():
    """Validate refuses while a task runs anywhere in the app, as Save does, and checks the model again once the
    app is idle."""
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    from tests._runs import running
    qt_app()
    mb = build_part(ModelBuilderScreen)
    mb.vars_edit.setText("x")
    mb._set_variables()
    mb._var_rows[0].drift.setText("-x")
    mb.name_edit.setText("UMTESTGUARD")
    mb._detect_params()
    with running():
        assert mb._validate() is None
        assert "task is running" in mb.status.text()
    assert mb._validate() is not None                              # and works again once idle


# ── appearance: the palette and the sheet from the look's table; the application's font ──
def test_the_palette_and_the_sheet_take_the_accent_from_the_table():
    from core.gui import design
    for dark, accent in ((False, "#0072B2"), (True, "#56B4E9")):
        t = design.tokens(dark)
        assert t["accent"] == accent
        pal = design.build_palette(dark)
        assert pal.color(QPalette.Highlight).name().upper() == accent        # the selection the run page paints
        assert pal.color(QPalette.Mid).name().upper() == t["rule_light"]      # the toolkit's mid tone
        assert accent in design.build_qss(dark)
    assert "#56B4E9" not in design.build_qss(False), "the dark accent in the light sheet"
    with pytest.raises(TypeError):
        design.build_qss(True, "#AA3366")        # no caller can hand in an accent of its own


def test_the_application_font_is_inter_with_its_ordinary_digits():
    """The digits of equal width are not switched on in the font every widget inherits: the same feature
    widens a hyphen to a digit's width, and every compound word would read as if it were spaced."""
    from PySide6.QtGui import QFont, QFontInfo
    from core.gui import design, fonts
    app = qt_app()
    saved = app.font()
    try:
        assert design.text_scale() == 1.0, "a text factor leaked into the suites"
        assert fonts.load_app_font(app) == "Inter"          # the bundled files always register
        font = app.font()
        assert QFontInfo(font).family() == "Inter" and font.pixelSize() == design.scaled(design.TYPE["body"][0]) == 14
        assert not font.isFeatureSet(QFont.Tag.fromString("tnum")), "equal digits are for lists and tables alone"
        with pytest.raises(TypeError):
            fonts.load_app_font(app, prefer_inter=True)
    finally:
        app.setFont(saved)


# ── icon set ───────────────────────────────────────────────────────────────────────────────────────
def test_icons_register_or_fallback():
    """The bundled icon font registers (or degrades to None), and every semantic name has a real
    codepoint glyph AND a non-empty unicode fallback."""
    from core.gui import icons
    qt_app()
    fam = icons.register()
    assert fam is None or isinstance(fam, str)
    assert isinstance(icons.available(), bool)
    for name, (glyph_cp, fallback) in icons.NAMES.items():
        assert glyph_cp and fallback, name
        assert icons.glyph(name) in (glyph_cp, fallback)


def test_apply_icon_never_blank():
    """apply_icon leaves a button non-blank in BOTH branches: the icon glyph when the font is present,
    the unicode fallback when it is monkeypatched away."""
    from PySide6.QtWidgets import QToolButton
    from core.gui import icons
    qt_app()
    for name in icons.NAMES:
        b = QToolButton()
        icons.apply_icon(b, name)
        assert b.text(), name
    real = icons.available
    icons.available = lambda: False                              # force the fallback path
    try:
        for name, (_glyph, fallback) in icons.NAMES.items():
            b = QToolButton()
            icons.apply_icon(b, name)
            assert b.text() == fallback, (name, b.text())
    finally:
        icons.available = real


def test_migrated_glyph_buttons_render():
    """The migrated buttons (picker refresh, help badge, a recording's remove button) never render blank."""
    import tempfile
    from PySide6.QtWidgets import QPushButton
    from core.gui.widgets.artifact_picker import ArtifactPicker
    from core.gui.widgets.help_badge import HelpBadge
    from tests._fixtures import build_inference
    qt_app()
    ap = ArtifactPicker(tempfile.mkdtemp())
    refresh = ap.findChild(QPushButton, "iconButton")
    assert refresh is not None and refresh.text()
    assert HelpBadge("some help text").text()
    table = build_inference().infer_panel.groups.spontaneous.table
    remove = table.remove_button(table.rows()[0])
    assert remove is not None and not remove.icon().isNull(), "a recording's remove button renders blank"
    assert remove.accessibleName() == "Remove this recording"


def test_every_icon_name_has_a_real_glyph_in_the_bundled_font():
    """NAMES and the font's cmap must agree.

    apply_icon sets a codepoint as TEXT, so a name whose codepoint is missing from the .ttf renders
    .notdef -- an empty box -- and every other icon test still passes, because they only assert the
    text is non-empty. This is the check that catches "added to icons.NAMES, forgot to re-run
    build_prism_icons.py". Skipped (not failed) when the font could not be registered at all, which
    is the degraded path apply_icon's fallback already covers.
    """
    from fontTools.ttLib import TTFont
    from core.gui import icons
    qt_app()
    if not icons.available():
        return
    ttfs = sorted(icons._ICON_DIR.glob("*.ttf"))
    assert ttfs, "the icon font is registered but no .ttf is on disk"
    cmap = TTFont(str(ttfs[0])).getBestCmap()
    for name, (glyph_cp, _fallback) in icons.NAMES.items():
        cp = ord(glyph_cp)
        assert cp in cmap, (
            f"icons.NAMES['{name}'] maps to U+{cp:04X}, which the bundled font does not define -- "
            f"add it to build_prism_icons.CODEPOINTS and regenerate the .ttf")


def test_the_app_icon_loads_at_several_sizes():
    """setWindowIcon needs a real multi-resolution QIcon. The SVG source cannot be loaded directly
    (Qt's svg image-format plugin is absent here, so QIcon('x.svg') is silently NULL) -- this asserts
    the rendered PNG set is what actually reaches Qt, and that more than one size is present so a
    16 px taskbar entry is not a downscale of the 256."""
    from core.gui import app_icon
    qt_app()
    icon = app_icon.app_icon()
    assert not icon.isNull(), "no app icon: re-run core/gui/assets/app/build_app_icon.py"
    sizes = sorted({s.width() for s in icon.availableSizes()})
    assert len(sizes) >= 4, sizes
    assert 16 in sizes and 256 in sizes, sizes
    app_icon.set_windows_app_user_model_id()                       # must never raise, on any platform


def test_the_ico_is_the_png_set_and_the_class_icon_call_is_harmless_offscreen():
    """The Windows taskbar shows the window CLASS icon whenever its icon query is not answered in time,
    and Qt registers its class with the stock generic glyph because python.exe carries no icon
    resource (seen on the real taskbar on 2026-09-11). The class icon has to come from a real .ico, so
    assets/app/prism.ico ships beside the PNGs and must BE the PNG set: its 256 frame is
    prism-256.png pixel for pixel, or an SVG edit that regenerated the PNGs but not the .ico would put
    two different marks on the title bar and the taskbar. Off a real Windows display the call is a
    no-op that reports False and never raises."""
    from PIL import Image
    from PySide6.QtWidgets import QMainWindow
    from core.gui import app_icon
    qt_app()
    ico = app_icon._APP_DIR / "prism.ico"
    assert ico.is_file(), "no prism.ico: re-run core/gui/assets/app/build_app_icon.py"
    with Image.open(ico) as im:
        sizes = set(im.info.get("sizes") or {im.size})
        assert {(16, 16), (32, 32), (48, 48), (256, 256)} <= sizes, sizes
        im.size = (256, 256)
        im.load()
        frame = im.convert("RGBA")
    with Image.open(app_icon._APP_DIR / "prism-256.png") as png:
        assert frame.tobytes() == png.convert("RGBA").tobytes(), "prism.ico's 256 frame is not prism-256.png"
    w = QMainWindow()
    assert app_icon.set_windows_class_icon(w) is False       # offscreen: no real HWND, so nothing to set


@pytest.mark.display
def test_the_window_class_icon_becomes_ours_on_a_real_windows_display():
    """Needs QT_QPA_PLATFORM=windows (the root conftest defaults to offscreen, where this is skipped):
    ``set QT_QPA_PLATFORM=windows && pytest tests/test_user_models.py -m display``.

    Before the call the class icon is the stock IDI_APPLICATION handle -- the generic glyph the
    taskbar showed for PRISM -- and after it the class carries a different, non-null icon. The window
    is never shown, so nothing flashes on screen; the taskbar itself is checked on the real screen."""
    import ctypes
    from ctypes import wintypes
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QMainWindow
    from core.gui import app_icon
    qt_app()
    if QGuiApplication.platformName() != "windows":
        pytest.skip(f"needs the windows platform plugin, got {QGuiApplication.platformName()!r}")
    user32 = ctypes.windll.user32
    user32.GetClassLongPtrW.restype = ctypes.c_void_p
    user32.GetClassLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.LoadIconW.restype = ctypes.c_void_p
    user32.LoadIconW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
    w = QMainWindow()
    hwnd = int(w.winId())
    before = user32.GetClassLongPtrW(hwnd, -14)                          # GCLP_HICON
    assert before == user32.LoadIconW(None, 32512), \
        "Qt's class icon is no longer IDI_APPLICATION; re-check the taskbar on a real screen"
    assert app_icon.set_windows_class_icon(w) is True
    after = user32.GetClassLongPtrW(hwnd, -14)
    assert after and after != before, (before, after)
    assert user32.GetClassLongPtrW(hwnd, -34) not in (0, None)          # GCLP_HICONSM


@pytest.mark.display
def test_on_a_real_windows_display_the_whole_program_sets_its_look_and_gives_it_back(tmp_path, monkeypatch):
    """Needs QT_QPA_PLATFORM=windows. Off-screen it is skipped, and has to be: there a widget class with
    no font of its own reads as the application font, so nothing can tell whether the class fonts hold.

    On a real display Windows gives menus, lists, tool tips, message boxes and status bars a font of its
    own, and a change of style or the first style sheet puts that font back. So while the whole program
    is up each of those classes must be in the lettering face, and when it is gone Windows' own must be
    back on a menu. The window is built hidden and is never shown."""
    from PySide6.QtGui import QFontInfo, QGuiApplication
    from PySide6.QtWidgets import QApplication
    from tests._fixtures import whole_program
    qt_app()
    if QGuiApplication.platformName() != "windows":
        pytest.skip(f"needs the windows platform, got {QGuiApplication.platformName()!r}")
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    classes = ("QAbstractItemView", "QHeaderView", "QMessageBox", "QMenu", "QMenuBar", "QTipLabel", "QStatusBar")
    found = QFontInfo(QApplication.font("QMenu")).family()
    assert found != "Inter", "an earlier test left the lettering face on the menus"
    with whole_program() as (app, window):
        assert not window.isVisible()
        assert {QFontInfo(QApplication.font(name)).family() for name in classes} == {"Inter"}
        from core.gui import style as small_style
        assert isinstance(small_style.current_style(), small_style.PrismStyle), \
            "the class fonts above count only if they were set after the small style went on"
        window.close()
    assert QFontInfo(QApplication.font("QMenu")).family() == found, "Windows' own font is back on a menu"
    assert small_style.current_style() is None and small_style.current_follower() is None
    assert not app.style().inherits("QProxyStyle"), "the small style was left on the application"


def test_build_app_starts_and_sets_the_window_icon(tmp_path, monkeypatch):
    """``core.gui.app.build_app`` is the one place the application-level setup runs (style, font,
    appearance, figure settings, icon, error hook); a test that builds the window itself runs none
    of it. An exception in any of that would ship with every panel test green and the program
    refusing to start.

    The icon is asserted because it fails in silence: a null QIcon is not an error, the window
    just shows Qt's default mark. build_app also makes the folder PRISM_ARTIFACTS names and
    installs it as the process's store, so the variable points at a temporary folder first.

    The second half is what the process holds afterwards. The whole program sets its look on the
    one application every later test shares, and replaces the error hook, the root log handler and
    the default store. ``whole_program`` puts each back; the comparison at the end is the proof,
    and it names every value that is not as it was found."""
    from core import logging_root
    from core.artifacts import default_store
    from tests._fixtures import process_state, whole_program
    ours = qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    found = process_state(ours)
    from PySide6.QtGui import QFont, QFontInfo
    from PySide6.QtWidgets import QApplication
    from core.gui import design, fonts
    before_factor, before_font = design.text_scale(), qt_app().font()
    monkeypatch.setattr(design, "system_text_scale", lambda: 1.25)    # forced: not this computer's own setting
    sheet_was_set, real = [], fonts.apply_class_fonts

    def watched(app=None):
        sheet_was_set.append(bool(QApplication.instance().styleSheet()))
        return real(app)

    monkeypatch.setattr(fonts, "apply_class_fonts", watched)
    from core.gui import settings as stored
    assert design.is_dark() is False, "a theme leaked into the suites"
    assert found["follower objects"] == 0, \
        "a focus follower leaked into the suites: an earlier test left one on the application"
    remembered = stored.settings()                 # this test's own settings file
    stored.set_appearance(remembered, "dark")      # so that the first apply has to turn the look's table
    remembered.sync()
    import subprocess
    asked = []                                     # every program started, and every question put to the card
    for holder, name in ((subprocess, "run"), (torch.cuda, "is_available"), (torch.cuda, "mem_get_info"),
                        (torch.cuda, "memory_reserved"), (torch.cuda, "memory_allocated"), (config, "detect_device")):
        monkeypatch.setattr(holder, name, lambda *_args, name=name, **_kwargs: asked.append(name))
    with whole_program() as (app, window):
        assert app is ours, "the whole program must use the one application of the process"
        assert (window.built_parts(), asked) == (("home",), []), (
            "the program as it starts built more than Home or asked the card", window.built_parts(), asked)
        icon = app.windowIcon()
        assert not icon.isNull(), "build_app left the application with no window icon"
        assert {16, 32, 256} <= {s.width() for s in icon.availableSizes()}
        assert window.windowTitle() == "PRISM", window.windowTitle()
        assert default_store().root == tmp_path / "Artifacts"
        assert (tmp_path / "Artifacts").is_dir()
        assert logging_root.installed() is True, \
            "build_app must install THE root-logger handler at start-up"
        assert design.text_scale() == 1.25, "build_app installs the text factor before anything is sized"
        font = app.font()
        assert (QFontInfo(font).family(), font.pixelSize()) == ("Inter", 18)        # 14 at the factor
        # Digits of equal width for lists and tables alone. A class with no font of its own reads as the
        # application's, which has none: so the second line also says that the class was given its font.
        assert not font.isFeatureSet(QFont.Tag.fromString("tnum"))
        assert QApplication.font("QAbstractItemView").isFeatureSet(QFont.Tag.fromString("tnum"))
        assert sheet_was_set and all(sheet_was_set), "the per-class fonts are set after the first style sheet"
        # A menu is given the application's own font, at the factor. Under the suites this line cannot
        # tell whether a menu was given a font at all: a class with none reads as the application font.
        # That the call was made, after a style sheet, is the line above; that the fonts are in force
        # while the window is up is read on a real display, by the test beside this one.
        assert QApplication.font("QMenu") == font
        assert window.appearance.is_dark() is True, "the stored choice did not reach the appearance"
        assert design.is_dark() is True, "an apply must tell the look's table which theme is in force"
        assert app.styleSheet() == design.build_qss(True), "the application does not wear the built sheet"
        assert app.palette().color(QPalette.Window).name().upper() == design.tokens(True)["paper"]
        from core.gui import style as small_style
        follows = small_style.current_follower()
        assert isinstance(small_style.current_style(), small_style.PrismStyle)
        assert app.style().inherits("QStyleSheetStyle"), "under a sheet the toolkit lays its own style over ours"
        assert not follows.listening(), "the follower must wait for the application's first change of focus"
        app.focusChanged.emit(None, None)
        assert follows.listening()
        assert len(matplotlib.rcParams["axes.prop_cycle"]) == 7, "build_app did not write the figure settings"
        during = process_state(app)
        window.close()
    changed = {key for key in found if during[key] != found[key]}
    assert {"sheet", "palette", "font", "figure settings", "error hook", "appearance",
            "appearance objects", "default store", "root log handler", "text factor",
            "class fonts", "theme flag", "small style", "focus follower", "follower objects", "layout room",
            "top-level widgets", "one-PRISM lock", "local servers", "session watch"} <= changed, \
        f"the whole program changed only {sorted(changed)}: the comparison below would prove nothing"
    # The window itself is deleted, but a name of it keeps alive what its parts hold in Python, the menus of its
    # plots among them: this test's own, and the one in the error hook the program set, which ``during`` holds.
    del window, during
    after = process_state(app)
    left = sorted(key for key in found if after[key] != found[key])
    assert left == [], f"the whole program left these as it set them: {left}"
    assert design.text_scale() == before_factor
    assert QApplication.font() == before_font and QApplication.font("QMenu") == before_font
    assert design.is_dark() is False, "the whole program left its theme in the look's table"
    assert not follows.listening(), "the follower was left on the application"


def test_the_whole_program_lets_go_of_its_lock_and_its_listener(tmp_path, monkeypatch):
    """The whole program takes the lock beside its settings file, here the test's own, and listens for a second start,
    as PRISM does; as it ends it lets go of both, so that the next start of PRISM on that file is turned away by
    neither: the lock can be taken again, and no server listens under its name. Every test that builds the whole
    program goes through the one helper that lets go of them."""
    from PySide6.QtCore import QLockFile
    from core.gui import one_instance, settings
    from tests._fixtures import whole_program
    qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    path = settings.settings().fileName()
    lock_path = os.path.join(os.path.dirname(os.path.abspath(path)), "PRISM.lock")
    name = one_instance.server_name(path)

    def taken_and_heard():
        from PySide6.QtNetwork import QLocalSocket
        lock = QLockFile(lock_path)
        lock.setStaleLockTime(0)
        taken = lock.tryLock(0)
        if taken:
            lock.unlock()
        socket = QLocalSocket()
        socket.connectToServer(name)
        heard = socket.waitForConnected(300)
        socket.abort()
        return taken, heard

    with whole_program() as (_app, window):
        assert window is not None and taken_and_heard() == (False, True), "the program holds no lock or no listener"
    assert taken_and_heard() == (True, False), "the whole program left its lock or its listener behind"


@pytest.mark.display
def test_on_a_real_windows_display_bringing_the_window_forward_returns_without_error(monkeypatch):
    """Needs QT_QPA_PLATFORM=windows. A second start's knock brings PRISM's window to the front: out of the minimised
    state, raised, activated, and the taskbar's alert when the system keeps the front for another window; and the
    second start lets the open PRISM's process take the front. On a real display each returns without error. The
    window is kept off the screen and never shown, and its activation alone is stood in for and noted: on a real
    display it gives the keyboard to the window, which nobody can see here, whenever the system lets this process
    take the front. So nothing a person sees changes: the window the person works in keeps the front and the
    keyboard."""
    import ctypes
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QWidget
    from core.gui import one_instance
    qt_app()
    if QGuiApplication.platformName() != "windows":
        pytest.skip(f"needs the windows platform, got {QGuiApplication.platformName()!r}")
    activated = []
    monkeypatch.setattr(QWidget, "activateWindow", lambda widget: activated.append(widget))
    user32 = ctypes.WinDLL("user32")
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    window = build_window()
    window.setAttribute(Qt.WA_DontShowOnScreen)
    window.setWindowState(Qt.WindowMinimized)
    front = user32.GetForegroundWindow()
    window.come_to_front()
    one_instance.allow_foreground(os.getpid())
    assert activated == [window], "the window was not activated"
    assert not window.windowState() & Qt.WindowMinimized, "the window stayed minimised"
    assert not window.isVisible() and not user32.IsWindowVisible(int(window.winId())), "the window was shown"
    assert user32.GetForegroundWindow() == front, "the front was taken from the window the person works in"


def _never_shown():
    """A window of the real platform that is never shown, its native handle made, and Windows' front window now:
    nothing a person sees changes while it stands."""
    import ctypes
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QMainWindow
    qt_app()
    if QGuiApplication.platformName() != "windows":
        pytest.skip(f"needs the windows platform, got {QGuiApplication.platformName()!r}")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    window = QMainWindow()
    return window, int(window.winId()), user32, user32.GetForegroundWindow()


@pytest.mark.display
def test_on_a_real_windows_display_the_computer_is_kept_awake_and_let_sleep_again():
    """Needs QT_QPA_PLATFORM=windows. Asked to keep the computer awake, Windows holds the system's execution state
    with the flag that keeps the system running, and drops the flag when the request is ended, both on this thread.
    The state is read with ``CallNtPowerInformation(SystemExecutionState)``; ``powercfg /requests`` cannot be: it
    needs an elevated prompt. While another program keeps the system running, the request cannot be told apart from
    it, and the test is skipped. Nothing a person sees changes."""
    import ctypes
    from core.gui import this_computer
    window, _handle, user32, front = _never_shown()

    def kept_running() -> bool:
        flags = ctypes.c_ulong(0)
        status = ctypes.WinDLL("powrprof").CallNtPowerInformation(16, None, 0, ctypes.byref(flags),
                                                                  ctypes.sizeof(flags))
        assert status == 0, f"the execution state could not be read: status {status}"
        return bool(flags.value & this_computer.ES_SYSTEM_REQUIRED)

    if kept_running():
        pytest.skip("another program keeps the system running, so this request cannot be told apart")
    try:
        assert this_computer.keep_awake(True) is True
        assert (kept_running(), this_computer.state()[0]) == (True, True)
    finally:
        assert this_computer.keep_awake(False) is True
    assert (kept_running(), this_computer.state()[0]) == (False, False)
    assert not window.isVisible() and user32.GetForegroundWindow() == front


@pytest.mark.display
def test_on_a_real_windows_display_a_reason_against_shutting_down_is_registered_and_withdrawn():
    """Needs QT_QPA_PLATFORM=windows. A reason registered on a window that is never shown is read back from Windows
    as it was given, and words longer than Windows takes are given cut to what it takes, the last an ellipsis (a
    longer reason is refused whole); once withdrawn, Windows holds none for the window: its read fails with the
    error that says so (87). Nothing a person sees changes."""
    import ctypes
    from ctypes import wintypes
    from core.gui import this_computer
    window, handle, user32, front = _never_shown()
    user32.ShutdownBlockReasonQuery.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    user32.ShutdownBlockReasonQuery.restype = wintypes.BOOL

    def registered():
        size = wintypes.DWORD(0)
        if not user32.ShutdownBlockReasonQuery(handle, None, ctypes.byref(size)):
            return False, ctypes.get_last_error()
        words = ctypes.create_unicode_buffer(size.value)
        assert user32.ShutdownBlockReasonQuery(handle, words, ctypes.byref(size)), ctypes.get_last_error()
        return True, words.value

    reason = ("Training retrain_3 is running. Shutting down stops it. Kept. The training to pass 40. Resume trains on "
              "from there. Lost. The pass in progress, about 1 minute of work. The posterior is not made.")
    try:
        assert this_computer.block_shutdown(window, reason) is True
        assert registered() == (True, reason)
        assert this_computer.block_shutdown(window, "x" * 300) is True
        assert registered() == (True, "x" * 255 + "…") == (True, this_computer.state()[1])
    finally:
        assert this_computer.block_shutdown(window, None) is True
    assert (registered(), this_computer.state()[1]) == ((False, 87), None)
    assert not window.isVisible() and not user32.IsWindowVisible(handle) and user32.GetForegroundWindow() == front


@pytest.mark.display
def test_on_a_real_windows_display_the_taskbar_flash_returns_without_error():
    """Needs QT_QPA_PLATFORM=windows. The taskbar's flash, asked for a window that is never shown, returns without
    error and takes nothing from the window the person works in."""
    from core.gui import this_computer
    window, handle, user32, front = _never_shown()
    assert this_computer.flash(window) is True
    assert not window.isVisible() and not user32.IsWindowVisible(handle) and user32.GetForegroundWindow() == front


@pytest.mark.display
def test_on_a_real_windows_display_windows_question_is_answered_block_only_while_a_run_is_live(tmp_path):
    """Needs QT_QPA_PLATFORM=windows. With the watch on Windows' end of a session installed, Windows' question, sent
    by this process to its own window that is never shown (``SendMessageW``, never to another program), is answered
    "block" (0) while a run is live and "go ahead" (1) when none is; Windows' end message saying the session does not
    end ("cancel") lets the window's close ask its questions again. The filter that hears the cancel is handed
    Windows' messages only from the question to its cancel: put on the application inside the handling of the
    question itself, it is handed the end message that follows, and neither one sent before the question nor one sent
    after the cancel. The end message saying the session ends is never sent: it ends the event loop. While the run is
    live it keeps the computer awake and registers its reason, for real, and lets go of both at its end. Nothing a
    person sees changes."""
    import ctypes
    from ctypes import wintypes
    from datetime import datetime
    from PySide6.QtGui import QGuiApplication
    from core.gui import this_computer
    from core.gui.run.controller import controller
    from tests._fixtures import build_run_host
    from tests._runs import Clock, StandIn, start_run, turn_until
    app = qt_app()
    if QGuiApplication.platformName() != "windows":
        pytest.skip(f"needs the windows platform, got {QGuiApplication.platformName()!r}")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.SendMessageW.restype = ctypes.c_ssize_t
    query, end, logoff = 0x0011, 0x0016, 0x80000000
    front = user32.GetForegroundWindow()
    held = controller()
    held.use_clock(Clock(datetime(2026, 10, 8, 19, 2, 11).astimezone()))
    held.use_folder(tmp_path / "runs")
    window = build_window()
    handle = int(window.winId())
    watch = this_computer.watch_session_end(app, asked=window.session_asked, ending=window.session_ending)
    handed, cancelled = [], watch.filter._cancelled
    watch.filter._cancelled = lambda: (handed.append(end), cancelled())     # each end message the filter is handed
    try:
        stand_in = StandIn()
        start_run(build_run_host(), stand_in)
        stand_in.say("a line of the run")
        turn_until(app, lambda: held.status.state == "running")
        assert (user32.SendMessageW(handle, end, 0, logoff), handed) == (0, []), (
            "the filter was handed Windows' messages before Windows' question")
        assert user32.SendMessageW(handle, query, 0, logoff) == 0, "Windows was not answered that PRISM blocks"
        assert window._session_ending is True
        assert user32.SendMessageW(handle, end, 0, logoff) == 0
        assert (window._session_ending, handed) == (False, [end]), "a cancelled end of the session was not heard"
        assert (user32.SendMessageW(handle, end, 0, logoff), handed) == (0, [end]), (
            "the filter was handed Windows' messages after the cancel")
        stand_in.release()
        turn_until(app, lambda: not held.is_live())
        assert this_computer.state() == (False, None), "the run's end did not let go of what it asked of Windows"
        assert user32.SendMessageW(handle, query, 0, logoff) == 1, "with no run live PRISM still blocked"
        assert user32.SendMessageW(handle, end, 0, logoff) == 0 and window._session_ending is False
        assert handed == [end, end], "a cancelled end of the session with no run live was not heard"
    finally:
        watch.remove()
    assert this_computer.watching() is None
    assert not window.isVisible() and not user32.IsWindowVisible(handle) and user32.GetForegroundWindow() == front


def test_the_builders_empty_variables_box_shows_a_hint_that_cannot_be_an_entry():
    """The hint in an empty box is dark enough to be read, so a hint that is itself a valid entry looks as if
    it had been typed: "x, y" in the variables box read as two variables already declared. With "e.g." before
    it the hint cannot be taken for an entry, and it is worded as the other examples on the forms are. The
    box itself is empty."""
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    qt_app()
    mb = build_part(ModelBuilderScreen)
    assert mb.vars_edit.text() == "", "the box is not empty, so its hint does not show"
    assert mb.vars_edit.placeholderText() == "e.g. x, y"
