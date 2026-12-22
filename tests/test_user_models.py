"""User-defined model tests: parser/codegen, forcing kinds, registry, persistence,
and the appearance: the palette and the sheet from the look's table, and the application's font.

WHAT THESE LOCK DOWN
    * The sympy parse -> torch compile path computes a model's drift and noise as typed, read through the plain
      stepping (core/Models/stepping.py), rejects everything outside the locked-down namespace, and pins
      g = sqrt(2*D).
    * A recorded channel's expression, compiled over a model's names, is evaluated over a whole
      trajectory: a variable is its row, exactly; an intermediate is computed elementwise by the model's
      own function, only those the channel needs; a parameter holds for its row; and a name that is no
      variable, intermediate or parameter of the model is refused, keyed to the experiment.
    * core/forcing.py's builder builds the tones alone, its triangle wave following the nondimensionalization of its
      sine; a step or an exponential, which an experiment's drive builds itself, is refused.
    * model_store's emitted bounds, cell and units files, written as JSON, round-trip through the untouched
      config path.
    * model_store reads the model file's versions 1 to 5 -- an older file checked by the rules it has
      always been checked by, then migrated in memory, nothing on disk rewritten; a version-4 and a
      version-5 file checked strictly -- and writes version 5, which gives every scale a value, a range and
      a unit; the builder opens a model that uses a part it cannot show yet read-only.
    * A save drops no part of a model, writes over no file PRISM did not write, and never changes what the
      numbers of another file mean.

A test that saves or deletes a model does so in a folder of every model's of its own (``own_models``), never in the
real one.

Run:  pytest tests/test_user_models.py
      (or just: pytest tests/test_user_models.py)
"""
import copy
import dataclasses
import inspect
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
from core.Models import stepping                                  # noqa: E402
from core.Models.user_model import (ModelParseError,              # noqa: E402
                                    compile_channel, parse_user_model)
from tests._fixtures import (SMALL_MODELS, build_part, build_window, qt_app,  # noqa: E402
                             small_typed_model)

#: The typed hair-bundle model's file, among the real inputs: read, never written.
_TYPED_MODEL_FILE = config.model_file("HAIRBUNDLEGATINGSPRING3D")


@pytest.fixture
def own_models(tmp_path, monkeypatch):
    """The folder of every model's, one of the test's own that is not there yet, so that a model saved or deleted
    never touches the real inputs; put back as the test ends."""
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "Models")
    return config.MODELS_PATH


def _remove_user_model(name: str):
    try:
        model_store.delete_user_model(name)
    except Exception:                                             # noqa: BLE001 -- cleanup best-effort
        pass
    registry.unregister(name)


def _drift_and_noise(compiled, params, state, drive=None):
    """The drift and the noise amplitude of ``compiled`` at ``state`` (rows, variables), with the parameters ``params``
    (a column for each, in the model's order) under the drive ``drive`` (rows, drive channels; none when None), as the
    plain stepping evaluates them (``stepping.evaluate``), in the state's dtype."""
    columns = (torch.stack([torch.as_tensor(v, dtype=state.dtype).expand(state.shape[0]) for v in params], dim=1)
               if len(params) else state.new_zeros((state.shape[0], 0)))
    said = stepping.evaluate(compiled, state, columns, drive)
    return said.drift, said.amplitude


# ── parser / codegen ─────────────────────────────────────────────────────────────────────────────
def test_a_typed_hopf_oscillator_computes_its_drift_and_noise_as_written():
    """A typed Hopf oscillator's drift is its expressions with the drive added after each, and its noise amplitude
    sqrt(2*D), which pins the noise map: D = s^2/2 gives s."""
    compiled = parse_user_model([
        {"name": "x", "drift": "mu*x - y - (x - beta*y)*(x^2 + y^2)", "D": "sx^2/2"},
        {"name": "y", "drift": "x + mu*y - (beta*x + y)*(x^2 + y^2)", "D": "sy^2/2"},
    ])
    assert compiled.var_names == ["x", "y"]
    assert compiled.param_names == ["mu", "beta", "sx", "sy"]     # first-appearance order (the columns' order)

    torch.manual_seed(0)
    batch = 4
    mu, beta = torch.rand(batch), torch.rand(batch)
    sx, sy = torch.rand(batch) + 0.1, torch.rand(batch) + 0.1
    force = torch.randn(batch, 2, 5)
    state = torch.randn(batch, 2)
    x, y = state[:, 0], state[:, 1]
    r2 = x ** 2 + y ** 2
    for t in range(5):
        drift, g = _drift_and_noise(compiled, (mu, beta, sx, sy), state, force[:, :, t])
        want = torch.stack([mu * x - y - (x - beta * y) * r2 + force[:, 0, t],
                            x + mu * y - (beta * x + y) * r2 + force[:, 1, t]], dim=1)
        assert torch.allclose(drift, want, atol=1e-6), t
        assert torch.allclose(g, torch.stack([sx, sy], dim=1), atol=1e-6)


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
    """A D that references state -> state_dep_noise True, g(x) = sqrt(2 D(x)) per column, a transient negative D
    clamped to no noise rather than NaN, and a path stepped under such a noise finite. An additive model's g reads no
    state."""
    # multiplicative: D = 0.5*x^2 -> g = sqrt(2*0.5*x^2) = |x|
    c = parse_user_model([{"name": "x", "drift": "-k*x", "D": "0.5*x^2"}])
    assert c.state_dep_noise is True and c.param_names == ["k"]
    xq = torch.tensor([[2.0], [3.0], [-4.0]])
    assert torch.allclose(_drift_and_noise(c, (torch.ones(3),), xq)[1][:, 0], xq[:, 0].abs())
    # a transient negative D is clamped, never NaN
    cneg = parse_user_model([{"name": "x", "drift": "-x", "D": "x"}])   # D=x can go negative
    assert torch.isfinite(_drift_and_noise(cneg, (), torch.tensor([[-5.0], [5.0]]))[1]).all()
    # a path stepped under the state-dependent noise stays finite
    generator = torch.Generator().manual_seed(3)
    path = stepping.integrate(c, torch.tensor([[0.1]]), torch.ones(1, 1), 100, 0.5 / 100,
                              normals=torch.randn(100, 1, 1, generator=generator), corrected=False)
    assert torch.isfinite(path).all()

    # additive stays False and x-invariant
    c2 = parse_user_model([{"name": "x", "drift": "-k*x", "D": "d0"}])
    assert c2.state_dep_noise is False
    params = (torch.ones(3), torch.full((3,), 0.02))
    assert torch.allclose(_drift_and_noise(c2, params, xq)[1], _drift_and_noise(c2, params, torch.zeros(3, 1))[1])


def test_a_user_model_takes_the_corrected_step_unless_a_noise_names_its_own_variable():
    """A model of your own takes the corrected step unless the noise strength D of some variable names that
    variable itself: averaging such a noise over the step would integrate another equation than the one typed,
    so that model keeps the plain step. Read off the typed expressions when the model is parsed; a D that names
    another variable is fine. The plain stepping, the kernel's reference, takes the corrected step where the model
    admits it and refuses it otherwise, as the kernel's build refuses it."""
    cases = {
        "additive noise": ([{"name": "x", "drift": "-k*x", "D": "d0"}], True),
        "no noise": ([{"name": "x", "drift": "v", "D": "0"}, {"name": "v", "drift": "-k*x", "D": "0"}], True),
        "noise of another variable": ([{"name": "x", "drift": "v", "D": "0"},
                                       {"name": "v", "drift": "-k*x - c*v", "D": "d0*x^2"}], True),
        "noise of its own variable": ([{"name": "x", "drift": "-k*x", "D": "0.5*x^2 + d0"}], False),
        "one noise of its own variable": ([{"name": "x", "drift": "v", "D": "d0*x^2"},
                                           {"name": "v", "drift": "-k*x", "D": "d0"}], False),
    }
    B = 3
    for what, (variables, takes) in cases.items():
        c = parse_user_model(variables)
        assert c.self_dependent_noise is (not takes), what
        params = torch.full((B, len(c.param_names)), 0.5)
        state = torch.full((B, len(variables)), 0.2)
        normals = torch.full((B, len(variables)), 0.3)
        if takes:
            assert torch.isfinite(stepping.step(c, state, params, normals, 0.01, None, corrected=True)).all(), what
        else:
            with pytest.raises(ValueError):
                stepping.step(c, state, params, normals, 0.01, None, corrected=True)
        assert torch.isfinite(stepping.step(c, state, params, normals, 0.01, None, corrected=False)).all(), what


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
        for t in range(T):
            state = torch.randn(B, len(model.var_names), generator=generator, dtype=f64)
            drift, g = _drift_and_noise(model, tuple(value[n] for n in model.param_names), state, force[:, :, t])
            by_hand_drift, by_hand_g = _drift_and_noise(by_hand, tuple(value[n] for n in by_hand.param_names), state,
                                                        force[:, :, t])
            assert torch.allclose(drift, by_hand_drift, rtol=0, atol=1e-12), (what, t)
            assert torch.allclose(g, by_hand_g, rtol=0, atol=1e-12), (what, t)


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


def test_an_additive_noise_reads_its_intermediates_written_out():
    """A noise strength that reads no state once its intermediates are written out in their places is additive: D =
    d0 + q - r, with q and r both 1/x, is d0 written out. The plain stepping, the kernel's reference, evaluates the
    noise as typed at the state, and at each state here, where the noise as typed has a value, its amplitude is
    sqrt(2 d0) to rounding, and a plain step is x + f dt + g dW sqrt(dt) from it."""
    f64 = torch.float64
    compiled = parse_user_model([{"name": "x", "drift": "-k*x", "D": "d0 + q - r"}],
                                [{"name": "q", "expr": "1/x"}, {"name": "r", "expr": "1/x"}])
    assert compiled.param_names == ["k", "d0"] and not compiled.state_dep_noise
    B = 4
    k, d0 = torch.full((B,), 0.8, dtype=f64), torch.tensor([0.01, 0.02, 0.05, 0.1], dtype=f64)
    x = torch.tensor([[0.5], [-1.2], [2.0], [0.7]], dtype=f64)
    drift, g = _drift_and_noise(compiled, (k, d0), x)
    torch.testing.assert_close(g[:, 0], torch.sqrt(2.0 * d0), rtol=1e-12, atol=0.0)
    dW = torch.tensor([[0.3], [-0.4], [1.1], [-2.0]], dtype=f64)
    got = stepping.step(compiled, x, torch.stack([k, d0], dim=1), dW, 1e-3, None, corrected=False)
    want = x + drift * 1e-3 + g * dW * math.sqrt(1e-3)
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
    for t in range(T):
        state = torch.randn(B, 3, generator=generator)
        x, v, y = state[:, 0], state[:, 1], state[:, 2]
        F, G = force[:, 0, t], force[:, 1, t]
        want = torch.stack([v, -k * x - c * v + F / m, -y - F + G], dim=1)
        assert torch.allclose(_drift_and_noise(compiled, (k, c, m, d0), state, force[:, :, t])[0], want, atol=1e-6), t
    with pytest.raises(ValueError):
        _drift_and_noise(compiled, (k, c, m, d0), torch.zeros(B, 3), torch.zeros(B, 3))


def test_a_model_without_entry_points_keeps_one_drive_channel_per_variable():
    """A model that declares no entry point keeps the drive it always had: one channel per variable, added after that
    variable's drift, whether the model has intermediates or not."""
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
        for t in range(T):
            state = torch.randn(B, 2, generator=generator)
            dx, dy = drift(k, state[:, 0], state[:, 1])
            want = torch.stack([dx + force[:, 0, t], dy + force[:, 1, t]], dim=1)
            got = _drift_and_noise(compiled, (k, d0), state, force[:, :, t])[0]
            assert torch.allclose(got, want, atol=1e-6), (what, t)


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


def test_user_model_constant_and_zero_noise_normalization():
    """Constant/param-only expressions come back as scalars -- they must normalize to (batch,), zero-D
    channels must zero-pad g, and a negative constant D yields NaN g (so the SBI stability screen / builder smoke
    test drops that parameter set, rather than raising per-batch)."""
    compiled = parse_user_model([{"name": "x", "drift": "-x", "D": "0"},
                                 {"name": "y", "drift": "1.5", "D": "d0"}])
    d0 = 0.02
    fx, g = _drift_and_noise(compiled, (torch.full((3,), d0),), torch.randn(3, 2))
    assert g.shape == (3, 2)
    assert torch.all(g[:, 0] == 0)
    assert torch.allclose(g[:, 1], torch.full((3,), math.sqrt(2 * d0)))
    assert fx.shape == (3, 2) and torch.all(fx[:, 1] == 1.5)
    # negative constant D -> NaN in that channel (screened downstream), no raise
    assert torch.isnan(_drift_and_noise(compiled, (torch.full((3,), -1.0),), torch.randn(3, 2))[1][:, 1]).all()


def test_parameter_discovery_ignores_numeric_literals():
    """Scientific-notation literals ('1e-3') must not shed phantom parameters (e/e3/...) out of the
    mantissa tail, and parameters sympy simplifies away must be dropped from the positional list."""
    compiled = parse_user_model([{"name": "x", "drift": "-k*x + 1e-3", "D": "2.5e-4"}])
    assert compiled.param_names == ["k"], compiled.param_names
    drift, g = _drift_and_noise(compiled, (torch.ones(2),), torch.zeros(2, 1))
    assert torch.allclose(drift[:, 0], torch.full((2,), 1e-3))
    assert torch.allclose(g[:, 0], torch.full((2,), math.sqrt(2 * 2.5e-4)))

    compiled = parse_user_model([{"name": "x", "drift": "2.5e-3*x", "D": "0"}])
    assert compiled.param_names == []
    compiled = parse_user_model([{"name": "x", "drift": "a - a + b*x", "D": "0"}])
    assert compiled.param_names == ["b"]                          # 'a' simplified away -> no dead column


def test_E_is_an_ordinary_parameter():
    """'E' must be a user parameter, not silently Euler's constant (physics names E are common)."""
    compiled = parse_user_model([{"name": "x", "drift": "E*x", "D": "0"}])
    assert compiled.param_names == ["E"]
    assert torch.allclose(_drift_and_noise(compiled, (torch.full((2,), 3.0),), torch.full((2, 1), 2.0))[0][:, 0],
                          torch.full((2,), 6.0))
    # exp() still covers the constant: exp(1) folds to Euler's number in the compiled tree.
    compiled = parse_user_model([{"name": "x", "drift": "exp(1) + 0*x", "D": "0"}])
    assert abs(_drift_and_noise(compiled, (), torch.zeros(1, 1))[0][0, 0].item() - math.e) < 1e-6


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
    variables, as here, 4 rows against 3; with as many, no shape tells the two orders apart, and the card's kernel
    computes each channel itself, from its printed expression (tests/test_kernel_printer.py)."""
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


def test_the_force_builder_builds_the_tones_alone():
    """core/forcing.py's builder builds the tones, a sine and a triangle wave, which an experiment's drive hands it
    (core/drives.py): the triangle wave follows the nondimensionalization of its sine. A step or an exponential, which
    the drive builds itself from its onset, is a ValueError naming the two kinds the builder builds, and the builder
    takes no exponential's sign."""
    rp = torch.tensor([[62.14, 3.73, 10.0]])
    ridx = {"x_scale": 0, "t_scale": 1, "f_scale": 2}
    t_nd = torch.linspace(0, 1, 50)
    t_dim = 3.73 * t_nd

    fp4 = torch.tensor([[3.0, 2.0, 0.4, 0.1]])                    # amp freq phase offset
    out = forcing.build_nondim_force_tensor(fp4, t_nd, rp, {"amp": 0, "freq": 1, "phase": 2, "offset": 3},
                                            ridx, kind="triangular")
    assert out.shape == (1, 1, 50)
    tri = (2 / np.pi) * torch.asin(torch.sin(2 * np.pi * 2.0 * t_dim + 0.4))
    assert torch.allclose(out[0, 0], (3.0 * tri + 0.1) / 10.0, atol=1e-6)

    fp = torch.tensor([[2.0, 1.5, 0.5]])                          # amp t0|tau offset
    for kind, names in (("step", {"amp": 0, "t0": 1, "offset": 2}),
                        ("exponential", {"amp": 0, "tau": 1, "offset": 2})):
        with pytest.raises(ValueError, match=r"Valid: 'sin', 'triangular'\.$"):
            forcing.build_nondim_force_tensor(fp, t_nd, rp, names, ridx, kind=kind)
    assert "exp_sign" not in inspect.signature(forcing.build_nondim_force_tensor).parameters


# ── registry ─────────────────────────────────────────────────────────────────────────────────────
def test_registry_appends_and_unregisters_a_model_with_its_labels():
    """A model registered is appended to the names and the labels together, each at the same place, and taken out of
    both; a name the registry does not hold has no drift that reads the state."""
    n0 = len(config.VALID_MODELS)
    registry.register(registry.ModelSpec("UMTESTREG", ["a"], is_user_model=True, n_vars=1))
    try:
        assert config.VALID_LABELS[config.VALID_MODELS.index("UMTESTREG")] == ["a"]
        assert len(config.VALID_LABELS) == len(config.VALID_MODELS) == n0 + 1
        assert registry.is_user_model("UMTESTREG")
        assert not registry.state_dep_drift("UMTESTREG")
        assert not registry.state_dep_drift("unknown-model")
    finally:
        registry.unregister("UMTESTREG")
    assert len(config.VALID_MODELS) == len(config.VALID_LABELS) == n0 and "UMTESTREG" not in config.VALID_MODELS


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


@pytest.mark.usefixtures("own_models")
def test_model_store_round_trip_emits_a_parseable_triple():
    """Save -> the emitted bounds/cells/units parse through file_manager, param order follows the
    discovery order, the t_scale lower bound stays strictly positive (t_nd_max divides by it), and
    delete removes every artifact. The model saved has a drive on x: its JSON is version 5, the drive
    an entry point F_x, and its bounds file declares no drive parameter."""
    sin = {"kind": "sin", "params": {"amp": 0.5, "freq": 10.0, "phase": 0.0, "offset": 0.0}}
    name, folder = "UMTEST", "umtest"
    try:
        model_store.save_user_model(_doc(name, sin))
        b_params, b_rescale, b_forcing, _ = file_manager.parse_bounds_file(
            str(config.bounds_folder(folder) / "default.json"))
        assert list(b_params) == ["k1", "d0"]
        assert list(b_forcing) == [], "a drive parameter was emitted"
        lo, hi = b_rescale["t_scale"][1]
        assert lo == 0.005 and hi == 0.02                          # (v/2, 2v), strictly positive
        inits, _, v_rescale, _ = file_manager.parse_values_file(
            str(config.cells_folder(folder) / "default.json"))
        assert list(inits) == ["x_init", "y_init"]
        assert v_rescale == {"x_scale": 10.0, "t_scale": 0.01}
        assert set(file_manager.parse_units_file(str(config.units_file(folder)))) == {"nm", "s", "pN"}

        doc = model_store.load_user_model(config.model_file(name))
        # the version-1 _doc migrated all the way to version 5 on save, its drive an entry point
        assert doc["name"] == name and doc["schema_version"] == 5
        assert doc["entry_points"] == [{"name": "F_x"}]
        assert doc["variables"][0]["drift"] == "(-k1*x) + F_x"
        assert doc["params"]["k1"] == model_store._param_entry(1.0)    # scalar -> placeholder box
        assert doc["params"]["d0"] == model_store._param_entry(0.05)
        assert doc["params"]["k1"]["box"] == "linear"                  # v3 default, the old behaviour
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
    assert held() == ["umtestkeep", "umtestkeep/UMTESTKEEP.json", "umtestkeep/bounds", "umtestkeep/bounds/default.json",
                      "umtestkeep/cells", "umtestkeep/cells/default.json", "umtestkeep/units.json"]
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


@pytest.mark.usefixtures("own_models")
def test_custom_param_bounds_emitted_verbatim():
    """A v2 doc's per-parameter (lo, hi) reach the Bounds file VERBATIM (not the _nd_bounds placeholder),
    and the value reaches the Cells file -- so a tightened SBI box actually flows into the pipeline."""
    name, folder = "UMTESTBND", "umtestbnd"
    try:
        model_store.save_user_model(_doc_v2(name))
        b_params, _, _, _ = file_manager.parse_bounds_file(str(config.bounds_folder(folder) / "default.json"))
        assert b_params["k1"][1] == (0.5, 1.5)                     # custom box, not _nd_bounds(1.0)=(0,2)
        assert b_params["d0"][1] == (0.01, 0.1)                    # not _nd_bounds(0.05)=(-0.95,1.05)
        _, vals, _, _ = file_manager.parse_values_file(str(config.cells_folder(folder) / "default.json"))
        assert vals["k1"] == 1.0 and vals["d0"] == 0.05
    finally:
        _remove_user_model(name)


@pytest.mark.usefixtures("own_models")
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


@pytest.mark.usefixtures("own_models")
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


@pytest.mark.usefixtures("own_models")
def test_a_log_box_reaches_the_registry_and_the_prior_mask():
    """The per-parameter box is not just persisted -- it has to arrive where build_prior reads it.
    nd_log_params -> ModelSpec.log_params -> prior_parts.log_params_for, and a model the registry does
    not hold gets None (the "no override" sentinel), which follows the configuration's default."""
    from core import registry
    from core.SBI import prior_parts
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

        class _Cfg:                                  # only .model is read by log_params_for
            model = name
        assert prior_parts.log_params_for(_Cfg()) == ["k1"]

        class _Unregistered:
            model = "UMTESTNOSUCH"
        assert prior_parts.log_params_for(_Unregistered()) is None  # falls back to REPARAM_LOG_PARAMS

        # ...and the MASK it produces is right. Everything above is plumbing; this is the thing the
        # plumbing exists for, and it is what build_prior hands to gen_prior as `log_mask`.
        from core import cli as _cli
        from core.SBI.reparam import nd_log_mask
        cfg = _cli.make_sim_config(name, list(registry.get(name).labels), False,
                                   str(config.bounds_folder(name.lower()) / "default.json"))
        order = list(cfg.params_dict)                       # discovery order == compiled.param_names
        mask = nd_log_mask(cfg, log_params=prior_parts.log_params_for(cfg)).tolist()
        assert mask == [n == "k1" for n in order], (order, mask)
        # and the default (no override) must NOT pick it up -- that is config.REPARAM_LOG_PARAMS's
        # business, and conflating the two would apply one model's choice to every model.
        assert nd_log_mask(cfg).tolist() == [False] * len(order)
    finally:
        _remove_user_model(name)
        registry.load_user_models()


@pytest.mark.usefixtures("own_models")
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


def test_the_builders_noise_help_says_what_the_simulation_does_with_d():
    """The builder's help on the noise strength says what the simulation does with it, each step's noise scaled by
    sqrt(2*D), as the plain stepping of a typed model does; it names no solver, which the model's simulation is not."""
    from core.gui.screens import model_builder_screen
    said = model_builder_screen.HELP["D"]
    assert "each step of the simulation scales its noise by sqrt(2*D)" in said
    assert "solver" not in said.lower() and "solver" not in model_builder_screen.__doc__.lower()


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


@pytest.mark.usefixtures("own_models")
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
    rules such a file has always been checked by (the small test model's version-1 file carries no drive). A
    zero amplitude is still a legitimate "no drive"."""
    import json

    assert model_store.forcing_value_problem("x", "amp", 0.0) is None, "amp = 0 is 'no drive'"
    said = model_store.forcing_value_problem("x", "amp", -0.5)
    assert said and said.startswith("Variable 'x': forcing amp must be >= 0 (got -0.5)"), said

    small = small_typed_model(tmp_path / "small")
    doc = json.loads((tmp_path / "small" / small.lower() / f"{small}.json").read_text(encoding="utf-8"))
    doc["variables"][0]["forcing"] = {"kind": "sin", "params": {"amp": -0.5, "freq": 10.0,
                                                                "phase": 0.0, "offset": 0.0}}
    saved = tmp_path / f"{small}.json"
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


def test_a_version_3_file_is_checked_by_its_own_rules_before_it_migrates(tmp_path):
    """A version-1-to-3 file is checked by the rules it has always been checked by before it migrates, so it is
    refused wherever it was, in the same words, though the migration drops the drive's settings those rules check. The
    small test model's version-1 file with a valid drive on x loads as version 5, the drive an entry point; with a
    negative amplitude, or a sinusoidal drive missing three of its settings, it is refused at load with the sentence it
    has always been refused with."""
    import json
    small = small_typed_model(tmp_path / "small")
    shm = json.loads((tmp_path / "small" / small.lower() / f"{small}.json").read_text(encoding="utf-8"))
    saved = tmp_path / f"{small}.json"

    def load_with(drive):
        doc = copy.deepcopy(shm)
        doc["variables"][0]["forcing"] = drive
        saved.write_text(json.dumps(doc), encoding="utf-8")
        return model_store.load_user_model(saved)

    loaded = load_with(copy.deepcopy(_SIN_DRIVE))
    assert (loaded["schema_version"], loaded.get("entry_points")) == (5, [{"name": "F_x"}]), loaded
    assert loaded["variables"][0] == {"name": "x", "drift": "(v) + F_x", "D": "0", "init": 1.0}, loaded["variables"]
    with pytest.raises(ValueError) as negative:
        load_with({"kind": "sin", "params": {"amp": -0.5, "freq": 10.0, "phase": 0.0, "offset": 0.0}})
    assert str(negative.value) == (
        "Variable 'x': forcing amp must be >= 0 (got -0.5). An amplitude is a magnitude: a drive's sign is set by its "
        "phase (or, for an exponential drive, by its sign), and the amplitude's saved box starts at 0."), negative.value
    with pytest.raises(ValueError) as short:
        load_with({"kind": "sin", "params": {"amp": 0.5}})
    assert str(short.value) == "Variable 'x': sin forcing needs exactly ['amp', 'freq', 'offset', 'phase'].", short.value


@pytest.mark.usefixtures("own_models")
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
    """Reading a model file never writes it: loading a copy of the typed hair-bundle model, shipped with PRISM in
    version 4, which every start reads, and the two small test models' version-1 files, compiling each and taking its
    view for the model builder leave its bytes and its modification time as they were, and so do those of a version-3
    file with a drive. An older file becomes version 5 only when it is saved."""
    import json
    import shutil
    files = []
    for name in ("HAIRBUNDLEGATINGSPRING3D", *SMALL_MODELS):
        copied = tmp_path / f"{name}.json"
        source = (config.model_file(name) if name == "HAIRBUNDLEGATINGSPRING3D"
                  else tmp_path / "small" / name.lower() / f"{small_typed_model(tmp_path / 'small', name)}.json")
        shutil.copy2(source, copied)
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
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == sorted(
        ["HAIRBUNDLEGATINGSPRING3D.json", *(f"{name}.json" for name in SMALL_MODELS), "UMTESTTHREE.json"])


def test_a_version_4_file_is_checked_strictly(tmp_path):
    """A version-4 file is read strictly, the shape of every part checked before anything is compiled, so that no
    part misspelt or misplaced is read as a part left out: a model read without its entry points would fall back to
    the drive per variable, held at zero. The hair bundle's file, which uses every part, loads and compiles
    as written; each case below, one or more per rule of the file's shape, is refused at load, the message naming the
    key or the name at fault. The name, the boxes and the display scales are told as a version-3 file's are. What is
    loaded is the version-5 form of what was written."""
    import json
    path = tmp_path / "UMTESTFOUR.json"

    def load(doc):
        path.write_text(json.dumps(doc), encoding="utf-8")
        return model_store.load_user_model(path)

    loaded = load(_doc_version_4())
    assert loaded == model_store.to_version_5(_doc_version_4())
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


@pytest.mark.usefixtures("own_models")
def test_a_variable_may_start_at_random_from_a_range(tmp_path):
    """A version-4 variable's start, its init, is a finite number, or a range it is drawn from at random:
    {"draw": "whole", "lo": a, "hi": b}, a whole number from a to b inclusive, the typed hair-bundle model's rule for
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
        cell = file_manager.parse_values_file(str(config.cells_folder("umteststart") / "default.json"))[0]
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


@pytest.mark.usefixtures("own_models")
def test_unknown_versions_are_refused(tmp_path):
    """A model file is read at versions 1 to 5 alone: 0, 6 and the text "5" are each refused at load and at save, the
    message naming the version given and saying that versions 1 to 5 are read, and nothing is written."""
    import json
    name = "UMTESTVERSION"
    path = tmp_path / f"{name}.json"
    for version in (0, 6, "5"):
        doc = {**_doc_version_4(name), "schema_version": version}
        path.write_text(json.dumps(doc), encoding="utf-8")
        for read in (model_store.load_user_model, model_store.save_user_model):
            with pytest.raises(ValueError) as refused:
                read(path if read is model_store.load_user_model else doc)
            said = str(refused.value)
            assert "versions 1 to 5" in said and repr(version) in said, (version, read.__name__, said)
    assert not config.model_file(name).exists(), "a refused model was saved"
    assert not config.model_folder(name).exists(), "a refused model's folder was made"


@pytest.mark.usefixtures("own_models")
def test_a_save_writes_version_5():
    """A save writes version 5 whatever version it is handed: a version-1 document is written with
    "schema_version": 5 and variables without a forcing key, and a version-3 document with a drive is written with
    its entry point, its drift naming it. Neither bounds nor cell file declares a drive parameter: each keeps its
    section of drives, last and empty."""
    import json
    name, folder = "UMTESTSAVED", "umtestsaved"
    json_path = config.model_file(name)

    def files_have_no_drive():
        _, _, declared, _ = file_manager.parse_bounds_file(str(config.bounds_folder(folder) / "default.json"))
        assert list(declared) == [], declared
        for kind in (config.bounds_folder(folder), config.cells_folder(folder)):
            held = json.loads((kind / "default.json").read_text(encoding="utf-8"))
            parts = [part for part in held if part != "written_by_prism"]
            assert parts[-2:] == ["scales", "drives"] and held["drives"] == {}, (kind, held)
            assert list(held["scales"])[-1] == "t_scale", (kind, held)

    try:
        model_store.save_user_model(_doc(name))
        written = json.loads(json_path.read_text(encoding="utf-8"))
        assert written["schema_version"] == 5, written["schema_version"]
        assert [sorted(v) for v in written["variables"]] == [["D", "drift", "init", "name"]] * 2, written
        assert "entry_points" not in written, written
        files_have_no_drive()

        model_store.save_user_model(_doc_version_3(name, _SIN_DRIVE))
        written = json.loads(json_path.read_text(encoding="utf-8"))
        assert (written["schema_version"], written.get("entry_points")) == (5, [{"name": "F_x"}]), written
        assert written["variables"] == [{"name": "x", "drift": "(-k1*x) + F_x", "D": "d0", "init": 0.1},
                                        {"name": "y", "drift": "-y + x", "D": "0", "init": 0.0}], written
        files_have_no_drive()
    finally:
        _remove_user_model(name)


# ── the model file's version 5: a value, a range and a unit for every scale; a save that drops nothing ──────────────
def _doc_version_5(name="UMTESTFIVE"):
    """The hair bundle's version-5 doc: its version-4 one with each of its scales given a value, a range and a unit, the
    temperature its drive's scale is derived from among them, and one parameter read on a log scale."""
    doc = _doc_version_4(name)
    doc["schema_version"] = 5
    doc["params"]["lam"]["box"] = "log"
    doc["rescale"] = {"x_scale": {"value": 62.14, "lo": 10.0, "hi": 100.0, "unit": "nm"},
                      "t_scale": {"value": 3.73, "lo": 1.0, "hi": 40.0, "unit": "ms"},
                      "T": {"value": 300.0, "lo": 280.0, "hi": 310.0, "unit": "K"}}
    return doc


def _small_doc(name="UMTESTSMALL", **scales):
    """A version-5 doc of one variable, two parameters and no drive, its two scales in nm and s unless ``scales`` says
    otherwise."""
    return {"schema_version": 5, "name": name,
            "variables": [{"name": "x", "drift": "-k1*x", "D": "d0", "init": 0.1}],
            "params": copy.deepcopy(_doc_version_3()["params"]),
            "rescale": {"x_scale": {"value": 10.0, "lo": 5.0, "hi": 20.0, "unit": "nm"},
                        "t_scale": {"value": 0.01, "lo": 0.005, "hi": 0.02, "unit": "s"}, **scales}}


#: A person's bounds file for the parameters of ``_small_doc``, of other values than its own.
_OTHER_BOUNDS = ("# Parameters\nk1 in (0, 9)\nd0 in (0, 1)\n"
                 "# Dimensional Parameters\nx_scale in (1, 2)\nt_scale in (1, 2)\n")


def _held(folder) -> dict:
    """Every file under ``folder``, by its path there, with its bytes and the time it was last written."""
    return {path.relative_to(folder).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in folder.rglob("*") if path.is_file()}


def _limits(path) -> list:
    """A bounds file's parameters, scales and drives, each as its pairs of a name and its two limits, in order."""
    return [[(name, limits) for name, (_value, limits) in part.items()]
            for part in file_manager.parse_bounds_file(path)[:3]]


def test_a_version_4_scale_migrates_to_half_and_twice_its_value(tmp_path):
    """A version-4 file gives its two scales as bare numbers, in nm and s. Read as version 5, each keeps its value and
    gains the range its bounds file has always had, half to twice the value, and its unit; a scale version 4 gives no
    value for, the temperature of the hair bundle's derived scale, stays absent, though the model declares it. Nothing
    else changes, the version-4 document is left as it was, and a file of any version loads as version 5."""
    import json
    doc4 = _doc_version_4()
    before = copy.deepcopy(doc4)
    doc5 = model_store.to_version_5(doc4)
    assert model_store.SCHEMA_VERSION == doc5["schema_version"] == 5
    assert doc5["rescale"] == {"x_scale": {"value": 62.14, "lo": 31.07, "hi": 124.28, "unit": "nm"},
                               "t_scale": {"value": 0.00373, "lo": 0.001865, "hi": 0.00746, "unit": "s"}}
    assert model_store.declared_scales(doc5) == {"x_scale": "nm", "t_scale": "s", "T": "K"}
    rest = ("name", "variables", "intermediates", "entry_points", "constants", "params")
    assert {key: doc5[key] for key in rest} == {key: before[key] for key in rest} and set(doc5) == set(before)
    doc5["params"]["k"]["value"] = 9.0
    doc5["entry_points"][0]["derived"]["inputs"]["T"] = "mK"
    assert doc4 == before, "the version-4 document was changed, or shares a part with the new one"

    for doc in (_doc("UMTESTREAD"), _doc_v2("UMTESTREAD"), _doc_version_3("UMTESTREAD"), _doc_version_4("UMTESTREAD")):
        path = tmp_path / "UMTESTREAD.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        loaded = model_store.load_user_model(path)
        value = doc["rescale"]["t_scale"]
        assert loaded["schema_version"] == 5
        assert loaded["rescale"]["t_scale"] == {"value": value, "lo": value / 2, "hi": value * 2, "unit": "s"}


def test_the_scales_a_model_declares_are_told_from_its_drives(tmp_path):
    """The scales a model declares, in order: its length and its time, then for each entry point the scale its drive is
    divided by or, where an expression stands in for that one, what the expression reads. Each has its unit: the one the
    file gives it, else the one it is declared in. An entry point on the model's own scale declares none, and a scale
    two entry points share is told once."""
    doc = _small_doc()
    assert model_store.declared_scales(doc) == {"x_scale": "nm", "t_scale": "s"}
    doc["entry_points"] = [
        {"name": "V"}, {"name": "G", "unit": "pN", "scale": "g_scale"},
        {"name": "F", "unit": "N", "scale": "f_scale",
         "derived": {"expr": "n*k_B*T/w", "inputs": {"T": "K", "w": "nm"}}},
        {"name": "H", "unit": "pN", "scale": "g_scale"}]
    told = model_store.declared_scales(doc)
    assert list(told.items()) == [("x_scale", "nm"), ("t_scale", "s"), ("g_scale", "pN"), ("T", "K"), ("w", "nm")]
    doc["rescale"]["t_scale"]["unit"] = "ms"
    doc["rescale"]["g_scale"] = {"value": 1.0, "lo": 0.5, "hi": 2.0, "unit": "fN"}
    told = model_store.declared_scales(doc)
    assert (told["t_scale"], told["g_scale"]) == ("ms", "fN")
    del doc["rescale"]
    assert model_store.declared_scales(doc)["t_scale"] == "s"


def test_a_version_5_file_is_checked_strictly(tmp_path):
    """A version-5 file gives every scale a value, a range and a unit, and is read as strictly as a version-4 one: its
    length and time scales are there, every other is one the model declares or a derived scale's own name, which a
    bounds file may range in place of what it is derived from; each holds exactly its four parts; its unit measures it,
    and is the declared one for what a derived scale reads; its limits are above 0, the lower below the upper, its value
    between them; and the time scale's upper limit leaves a recording its steps. Each fault is refused at load, the
    message naming the scale, and so is a fault of any part version 4 has too."""
    import json
    path = tmp_path / "UMTESTFIVE.json"

    def load(doc):
        path.write_text(json.dumps(doc), encoding="utf-8")
        return model_store.load_user_model(path)

    assert load(_doc_version_5()) == _doc_version_5()
    own = _doc_version_5()
    own["rescale"]["f_scale"] = {"value": 10, "lo": 1, "hi": 1000, "unit": "pN"}      # as master.txt ranges it
    del own["rescale"]["T"]
    assert load(own) == own
    edge = _doc_version_5()
    edge["rescale"]["t_scale"] = {"value": 2000.0, "lo": 2000.0, "hi": 2999.0, "unit": "ms"}
    assert load(edge) == edge, "a value at its limit, and a range just under the most a time scale may reach"

    def scale(name, **parts):
        doc = _doc_version_5()
        doc["rescale"][name] = {**doc["rescale"].get(name, {"value": 1.0, "lo": 0.5, "hi": 2.0, "unit": "nm"}), **parts}
        return doc

    def without(name, part=None):
        doc = _doc_version_5()
        held = doc["rescale"] if part is None else doc["rescale"][name]
        del held[name if part is None else part]
        return doc

    cases = [
        ("no length scale", without("x_scale"), ["x_scale"]),
        ("no time scale", without("t_scale"), ["t_scale"]),
        ("a scale the model does not declare", scale("y_scale"), ["'y_scale'", "x_scale, t_scale"]),
        ("a scale without its range", without("T", "lo"), ["'T'", "lo"]),
        ("a scale without its unit", without("t_scale", "unit"), ["'t_scale'", "unit"]),
        ("a part of no meaning", scale("x_scale", box="log"), ["'x_scale'", "box"]),
        ("a bare number, as version 4 gives one", {**_doc_version_5(), "rescale": {"x_scale": 10.0, "t_scale": 0.01}},
         ["'x_scale'", "10.0"]),
        ("a value that is text", scale("x_scale", value="62.14"), ["'x_scale'", "value", "number"]),
        ("a value that is true", scale("x_scale", value=True), ["'x_scale'", "value", "number"]),
        ("a limit that is no number", scale("T", hi=float("inf")), ["'T'", "hi", "number"]),
        ("a unit that is not text", scale("x_scale", unit=1), ["'x_scale'", "unit", "text"]),
        ("a unit pint cannot read", scale("t_scale", unit="mz"), ["'t_scale'", "mz"]),
        ("a time in a length", scale("t_scale", unit="nm"), ["'t_scale'", "nm"]),
        ("a derived scale's own name in another dimension", scale("f_scale", unit="nm"), ["'f_scale'", "nm"]),
        ("an input in another unit than its declared one", scale("T", unit="mK"), ["'T'", "mK", "in K"]),
        ("a lower limit of 0", scale("t_scale", lo=0.0), ["'t_scale'", "above 0"]),
        ("a lower limit below 0", scale("x_scale", lo=-1.0), ["'x_scale'", "above 0"]),
        ("limits the wrong way round", scale("T", lo=310.0, hi=280.0), ["'T'", "lo must be < hi"]),
        ("limits that are one", scale("T", lo=300.0, hi=300.0), ["'T'", "lo must be < hi"]),
        ("a value under its range", scale("x_scale", value=9.0), ["'x_scale'", "outside", "9.0"]),
        ("a value over its range", scale("x_scale", value=101.0), ["'x_scale'", "outside", "101.0"]),
        ("a time scale too long to simulate", scale("t_scale", hi=3000.0), ["t_scale", "3 s"]),
        ("no scales at all", {**_doc_version_5(), "rescale": None}, ["'rescale'"]),
    ]
    doc = _doc_version_5()
    doc["entry_point"] = doc.pop("entry_points")
    cases.append(("a misspelt part", doc, ["'entry_point'", "version 5"]))
    doc = _doc_version_5()
    doc["variables"][0]["forcing"] = None
    cases.append(("a variable with a drive of its own", doc, ["'forcing'", "version 5"]))
    doc = _doc_version_5()
    doc["params"]["k"]["lo"] = 3.0
    cases.append(("a parameter's box upside down", doc, ["Parameter 'k': lo must be < hi (got [3.0, 2.0])."]))
    for what, doc, needles in cases:
        with pytest.raises(ValueError) as refused:
            load(doc)
        assert all(needle in str(refused.value) for needle in needles), (what, str(refused.value))
    assert model_store.T_SCALE_TOP_S == 2 * model_store.T_SCALE_MAX_S == pytest.approx(3.0)


def test_every_part_of_a_model_survives_a_save(own_models):
    """The hair bundle, read from its own file, its temperature given a value and a range and two of its parameters read
    on a log scale, is saved and loaded again: every part is what it was, its random starts, its named expressions, its
    drive with the derived scale, its constant, each parameter and each scale. Its bounds file holds every parameter in
    the compiler's order, then every scale, and the drives handed over, unchanged; its cell gives each a value, a drive
    that is off among them, so that a run takes the one with the other."""
    import json
    from core import cli
    doc = model_store.load_user_model(_TYPED_MODEL_FILE)
    doc["name"] = "UMTESTWHOLE"
    doc["rescale"]["T"] = {"value": 300.0, "lo": 280.0, "hi": 310.0, "unit": "K"}
    for name in ("lam", "tau"):
        doc["params"][name]["box"] = "log"
    given = copy.deepcopy(doc)
    drives = {"amp": (0.0, 6.0), "freq": (0.00226, 0.226)}
    path = model_store.save_user_model(doc, units=("nm", "ms", "pN", "kHz"), drives=drives)
    assert doc == given, "a save changed the document it was handed"
    assert path == config.model_file("UMTESTWHOLE")
    loaded = model_store.load_user_model(path)
    assert loaded == given and json.loads(path.read_text(encoding="utf-8")) == given
    assert model_store.nd_log_params(loaded) == ["lam", "tau"]

    folder = own_models / "umtestwhole"
    assert file_manager.parse_units_file(folder / "units.json") == ("nm", "ms", "pN", "kHz")
    order = model_store.compile_model(given).param_names
    params, scales, forcing = _limits(folder / "bounds" / "default.json")
    assert params == [(name, (given["params"][name]["lo"], given["params"][name]["hi"])) for name in order]
    assert [name for name, _ in scales] == ["x_scale", "t_scale", "T"]
    assert dict(scales) == {"x_scale": (31.07, 124.28), "T": (280.0, 310.0),
                            "t_scale": (pytest.approx(1.865), pytest.approx(7.46))}, "the time in the file's ms"
    assert dict(forcing) == drives
    inits, values, scaled, driven = file_manager.parse_values_file(folder / "cells" / "default.json")
    assert (dict(inits), list(values)) == ({"x_init": 0.0, "xa_init": 0.0, "c_init": 0.0}, order)
    assert (scaled["x_scale"], scaled["t_scale"], scaled["T"]) == (62.14, pytest.approx(3.73), 300.0)
    assert dict(driven) == {"amp": 0.0, "freq": 0.0}
    cfg = cli.make_sim_config("UMTESTWHOLE", order, True, str(folder / "bounds" / "default.json"),
                              hw=config.cpu_device())
    assert cli.load_and_validate_gt(cfg, str(folder / "cells" / "default.json")) == []


def test_a_scale_is_written_in_the_units_files_words(own_models):
    """A bounds file's numbers are in the units its model declares, so a scale held in another unit is converted as it
    is written, and one in the same unit, however that is spelt, is written as it stands, to the last digit. Units that
    cannot hold a scale are refused, and nothing is written; so are units that are no list of words."""
    from core.refusals import Refusal
    odd = 0.1 + 0.2                                            # 0.30000000000000004
    doc = _small_doc(x_scale={"value": odd, "lo": odd / 3, "hi": 1.0, "unit": "micrometer"},
                     t_scale={"value": 0.5, "lo": 0.25, "hi": 2.0, "unit": "s"})
    for units, unit in (("um ms", 1.0), ("nm ms pN", 1000.0)):
        name = f"UMTEST{units[:2]}".upper()
        model_store.save_user_model({**doc, "name": name}, units=units.split())
        _params, scales, _drives = _limits(config.bounds_folder(name) / "default.json")
        want = (odd / 3, 1.0) if unit == 1.0 else (pytest.approx(odd / 3 * unit), pytest.approx(unit))
        assert dict(scales) == {"x_scale": want, "t_scale": (pytest.approx(250.0), pytest.approx(2000.0))}, units
    force = copy.deepcopy(doc)
    force["variables"][0]["drift"] = "-k1*x + F"
    force["entry_points"] = [{"name": "F", "unit": "N", "scale": "f_scale"}]
    force["rescale"]["f_scale"] = {"value": 1.0, "lo": 0.5, "hi": 2.0, "unit": "nN"}
    before = _held(own_models)
    for units, needle in ((("nm", "s"), "force"), (("s", "pN"), "length"), (("nm", "pN"), "time"),
                          (("nm", "s", "mz"), "mz"), ("nm s pN", "list"),
                          (("nm", "nm", "s", "pN"), "twice")):
        with pytest.raises(Refusal, match=needle) as refused:
            model_store.save_user_model(force, units=units)
        assert refused.value.field == "units", units
    assert _held(own_models) == before


def test_a_save_writes_json_and_leaves_other_files_alone(own_models):
    """A save writes four files, all JSON: the bounds file and the cell of the name given, the units and the model file.
    Every other file of the model's folder stands byte for byte, a bounds file of PRISM's changed by hand, a text one
    and a plan; and a file that holds what would be written is not written again, the model file among them."""
    model_store.save_user_model(_small_doc(), ranges="wide")
    folder = own_models / "umtestsmall"
    assert sorted(_held(folder)) == ["UMTESTSMALL.json", "bounds/wide.json", "cells/wide.json", "units.json"]
    assert file_manager.parse_units_file(folder / "units.json") == ("nm", "s", "pN")

    wide = folder / "bounds" / "wide.json"
    changed = wide.read_text(encoding="utf-8").replace("20.0", "30.0")
    assert changed != wide.read_text(encoding="utf-8")
    wide.write_text(changed, encoding="utf-8")
    (folder / "bounds" / "default.txt").write_text(_OTHER_BOUNDS, encoding="utf-8")
    (folder / "plans").mkdir()
    (folder / "plans" / "night.txt").write_text("# Training\ntrainings = 3\n", encoding="utf-8")
    before = _held(folder)
    doc = _small_doc()
    doc["params"]["k1"]["value"] = 1.25
    model_store.save_user_model(doc, ranges="narrow")
    after = _held(folder)
    assert set(after) - set(before) == {"bounds/narrow.json", "cells/narrow.json"}
    assert {name for name in before if after[name] != before[name]} == {"UMTESTSMALL.json"}
    assert file_manager.parse_values_file(folder / "cells" / "narrow.json")[1]["k1"] == 1.25

    model_store.save_user_model(doc, ranges="narrow")
    assert _held(folder) == after, "a file that holds the same values was written again"
    doc["params"]["k1"]["hi"] = 1.75                            # PRISM's own files, which it may write over
    model_store.save_user_model(doc, ranges="narrow")
    assert dict(_limits(folder / "bounds" / "narrow.json")[0])["k1"] == (0.5, 1.75)


def test_a_save_refuses_a_name_that_is_not_its_own(own_models):
    """A name of ranges that a person's file has is refused before anything is written, and says which file: a text one
    of other values, in the folder of bounds or of cells alone, and one of PRISM's changed by hand since. Every file of
    the folder stands. So is a name no file can have."""
    from core.refusals import Refusal
    model_store.save_user_model(_small_doc(), ranges="first")
    folder = own_models / "umtestsmall"
    doc = _small_doc()
    doc["variables"][0]["drift"] = "-k1*x^3"                    # an equation changed too: its file must not be written

    def refused(ranges="default"):
        before = _held(folder)
        with pytest.raises(Refusal) as said:
            model_store.save_user_model(doc, ranges=ranges)
        assert said.value.field == "ranges", said.value
        assert _held(folder) == before, "a refused save changed the folder"
        return str(said.value)

    (folder / "bounds" / "default.txt").write_text(_OTHER_BOUNDS, encoding="utf-8")
    assert "default.txt" in refused()
    (folder / "bounds" / "default.txt").unlink()
    (folder / "cells" / "default.txt").write_text("# Parameters\nk1 = 1\n", encoding="utf-8")
    assert "default.txt" in refused()
    (folder / "cells" / "default.txt").unlink()

    model_store.save_user_model(_small_doc())
    made = folder / "bounds" / "default.json"
    made.write_text(made.read_text(encoding="utf-8").replace("20.0", "30.0"), encoding="utf-8")
    said = refused()
    assert "default.json" in said and "by hand" in said, said
    for name in ("", "  ", "a/b", "a\\b", "..", "wide.", "wide ", "con", "NUL.old", "a:b", "what?"):
        assert repr(name) in refused(name), name
    model_store.save_user_model(doc, ranges="wide v2.1")
    assert (folder / "bounds" / "wide v2.1.json").is_file() and (folder / "cells" / "wide v2.1.json").is_file()


def test_an_older_models_text_files_stay_when_only_its_equation_changes(own_models):
    """A model an earlier PRISM saved holds its ranges, its cell and its units as text. Saved with a changed equation
    and unchanged ranges, only its model file is written: each text file holds what would be written already, its units
    among them though they name no force, and no JSON twin is put beside one. With a changed range the text file stands
    in the way, and the save is refused."""
    from core.refusals import Refusal
    name = small_typed_model(own_models, "SPRINGTEST2")
    folder = own_models / name.lower()
    before = _held(folder)
    doc = model_store.load_user_model(config.model_file(name))
    doc["variables"][1]["drift"] = "-k/m * x - v"
    model_store.save_user_model(doc)
    after = _held(folder)
    assert set(after) == set(before) and {one for one in before if after[one] != before[one]} == {f"{name}.json"}
    assert model_store.load_user_model(config.model_file(name)) == doc
    model_store.save_user_model(doc, units=("s", "nm"))                    # the same units, in another order
    assert _held(folder) == after
    doc["params"]["k"]["hi"] = 3.0
    with pytest.raises(Refusal, match="default.txt") as refused:
        model_store.save_user_model(doc)
    assert refused.value.field == "ranges" and _held(folder) == after


def test_units_cannot_change_under_other_files(own_models):
    """A units file says what the numbers of every bounds and cell file of its model mean, so a save that would change
    it while the model holds a file it does not write is refused, naming each: the numbers there would mean something
    else, unsaid. Without another file the units change, with the files written in them. A units file typed as text is
    never written over, nor one that cannot be read."""
    from core.refusals import Refusal
    model_store.save_user_model(_small_doc(), units=("nm", "ms", "pN"))
    folder = own_models / "umtestsmall"
    micro = _small_doc(x_scale={"value": 10.0, "lo": 5.0, "hi": 20.0, "unit": "um"})
    model_store.save_user_model(micro, units=("um", "ms", "pN"))           # its own two files alone: written in them
    assert dict(_limits(folder / "bounds" / "default.json")[1])["x_scale"] == (5.0, 20.0)
    assert file_manager.parse_units_file(folder / "units.json") == ("um", "ms", "pN")
    model_store.save_user_model(micro, units=("um", "ms", "pN"), ranges="wide")

    (folder / "cells" / "weak.txt").write_text("# Parameters\nk1 = 1\n", encoding="utf-8")
    (folder / "bounds" / "older").mkdir()
    (folder / "bounds" / "older" / "first.txt").write_text("# Parameters\nk1 in (0, 1)\n", encoding="utf-8")
    before = _held(folder)
    for units, doc in ((("nm", "ms", "pN"), micro), (("um", "ms"), micro), (("um", "ms", "pN", "kHz"), micro),
                       (None, _small_doc())):
        with pytest.raises(Refusal) as refused:
            model_store.save_user_model(doc, units=units, ranges="wide")
        said = str(refused.value)
        assert refused.value.field == "units", said
        for other in ("bounds/default.json", "cells/default.json", "cells/weak.txt", "bounds/older/first.txt"):
            assert other in said, (units, said)
        assert "wide.json" not in said and "um ms pN" in said, said
    assert _held(folder) == before
    model_store.save_user_model(micro, units=("pN", "ms", "um"), ranges="wide")      # the same units, not a change
    assert _held(folder) == before

    typed = small_typed_model(own_models, "SPRINGTEST2")
    text = own_models / typed.lower() / "units.txt"
    doc = model_store.load_user_model(config.model_file(typed))
    for held, needle in (("# Units\nnm s\n", "units.txt"), ("# Units\nnm mz\n", "units.txt"),
                         ("no units at all\n", "units.txt")):
        text.write_text(held, encoding="utf-8")
        before = _held(text.parent)
        with pytest.raises(Refusal, match=needle) as refused:
            model_store.save_user_model(doc, units=("um", "s", "pN"))
        assert refused.value.field == "units" and _held(text.parent) == before
    twin = text.with_name("units.json")
    twin.write_text('{"units": ["nm", "s"]}', encoding="utf-8")
    with pytest.raises(Refusal, match="units.json") as refused:
        model_store.save_user_model(doc)
    assert refused.value.field == "units"
    model_store.delete_user_model(typed)
    assert not text.exists() and not twin.exists(), "a delete left one of the two units files"


@pytest.mark.parametrize("written", [False, True], ids=["before it is written", "after it is written"])
def test_a_save_that_fails_half_way_leaves_the_folder_as_it_was(written, own_models, monkeypatch):
    """A save writes up to four files, and any of the writes may fail: another program holds the file, the disk is
    full. Whichever fails, a model saved in other units than before is then what it was, byte for byte, no file or
    folder of the save's left, and the failure is told; so is a folder that held no model at all. Otherwise limits in
    one unit would stand beside a units file that says another, which nothing notices."""
    write, calls, fail_at = file_manager._atomic_write, [], [0]

    def failing(path, writer, **settings):
        calls.append(Path(path).name)
        fails = len(calls) == fail_at[0]
        if fails and not written:
            raise PermissionError(f"{Path(path).name} is held by another program")
        made = write(path, writer, **settings)
        if fails:
            raise PermissionError(f"{Path(path).name} is held by another program")
        return made

    def everything() -> dict:
        root = own_models.parent
        return {path.relative_to(root).as_posix(): path.read_bytes() if path.is_file() else None
                for path in root.rglob("*")}

    monkeypatch.setattr(file_manager, "_atomic_write", failing)
    micro = _small_doc(x_scale={"value": 0.01, "lo": 0.005, "hi": 0.02, "unit": "um"})
    micro["variables"][0]["init"] = 0.2
    micro["params"]["k1"]["value"] = 1.25
    order = ["default.json", "default.json", "units.json", "UMTESTSMALL.json"]
    for doc, units in ((_small_doc(), ("nm", "s", "pN")), (micro, ("um", "s", "pN"))):   # no folder; then a model there
        before = everything()
        for nth in range(1, 5):
            calls.clear()
            fail_at[0] = nth
            with pytest.raises(PermissionError, match=f"{order[nth - 1]} is held"):
                model_store.save_user_model(doc, units=units)
            assert everything() == before, (units, nth)
        calls.clear()
        fail_at[0] = 0
        model_store.save_user_model(doc, units=units)
        assert calls == order, "the model file is no longer the last one written"
    assert dict(_limits(own_models / "umtestsmall" / "bounds" / "default.json")[1])["x_scale"] == (0.005, 0.02)


def test_a_file_a_failed_save_cannot_put_back_is_named(own_models, monkeypatch):
    """When a write fails and a file written before it cannot be put back either, the save says so and names the file,
    the one that holds other numbers than the rest; the others are put back all the same."""
    model_store.save_user_model(_small_doc())
    folder = own_models / "umtestsmall"
    before = {name: held for name, (held, _time) in _held(folder).items()}
    write, calls = file_manager._atomic_write, []

    def failing(path, writer, **settings):
        calls.append(path)
        if len(calls) == 3 or (len(calls) > 3 and Path(path).parent.name == "cells"):
            raise PermissionError("held by another program")
        return write(path, writer, **settings)

    monkeypatch.setattr(file_manager, "_atomic_write", failing)
    micro = _small_doc(x_scale={"value": 0.01, "lo": 0.005, "hi": 0.02, "unit": "um"})
    with pytest.raises(OSError, match="cells/default.json") as failed:
        model_store.save_user_model(micro, units=("um", "s", "pN"))
    assert "held by another program" in str(failed.value) and "bounds" not in str(failed.value), failed.value
    after = {name: held for name, (held, _time) in _held(folder).items()}
    assert {name for name in before if after[name] != before[name]} == {"cells/default.json"}


def test_drives_are_never_carried_into_other_units(own_models):
    """The limits of a bounds file's drives carry no unit: they are in the units file's. Carried over unchanged into
    other units they would say something else, and nothing says what to convert them by, so such a save is refused under
    the units, naming the drives, and nothing is written. In the same units, however spelt, they are carried; and
    without drives the units change."""
    from core.refusals import Refusal
    drives = {"amp": (0.0, 6.0), "freq": (0.00226, 0.226)}
    model_store.save_user_model(_small_doc(), units=("nm", "ms", "pN"), drives=drives)
    folder = own_models / "umtestsmall"
    before = _held(folder)
    for units in (("nm", "s", "nN"), ("nm", "ms"), ("nm", "ms", "pN", "kHz")):
        with pytest.raises(Refusal, match="amp and freq") as refused:
            model_store.save_user_model(_small_doc(), units=units, drives=drives)
        said = str(refused.value)
        assert refused.value.field == "units" and "nm ms pN" in said and "no unit" in said, said
    assert _held(folder) == before
    model_store.save_user_model(_small_doc(), units=("nanometer", "ms", "pN"), drives=drives)
    assert _held(folder) == before
    model_store.save_user_model(_small_doc(), units=("nm", "s", "nN"))
    assert file_manager.parse_units_file(folder / "units.json") == ("nm", "s", "nN")


def test_numbers_no_units_file_speaks_for_are_given_none(own_models):
    """A model's folder with a bounds or a cell file and no units file holds numbers nobody gave a unit, and a units
    file written beside them would. The save is refused under the units, naming the files, and nothing is written; the
    files of the ranges being saved do not count, for the save writes them."""
    from core.refusals import Refusal
    folder = own_models / "umtestsmall"
    (folder / "bounds").mkdir(parents=True)
    (folder / "bounds" / "old.txt").write_text(_OTHER_BOUNDS, encoding="utf-8")
    before = _held(folder)
    for units in (None, ("um", "ms", "pN")):
        with pytest.raises(Refusal, match="bounds/old.txt") as refused:
            model_store.save_user_model(_small_doc(), units=units)
        assert refused.value.field == "units" and "no units file" in str(refused.value), refused.value
        assert _held(folder) == before
    (folder / "bounds" / "old.txt").unlink()
    model_store.save_user_model(_small_doc())
    (folder / "units.json").unlink()
    model_store.save_user_model(_small_doc())
    assert file_manager.parse_units_file(folder / "units.json") == ("nm", "s", "pN")


def test_a_refusal_of_units_says_what_would_change(own_models):
    """The reason units are refused under other files is true in each case: a unit put in another's place, one added,
    one taken away. The same unit in another spelling is no change, and the units file stays as it is written."""
    from core.refusals import Refusal
    model_store.save_user_model(_small_doc(), units=("nm", "s"), ranges="wide")
    folder = own_models / "umtestsmall"
    model_store.save_user_model(_small_doc(), units=("nm", "s"))
    before = _held(folder)
    model_store.save_user_model(_small_doc(), units=("second", "nanometer"))
    assert _held(folder) == before, "the same units in other words were taken for others"
    for units, words in ((("um", "s"), "nm would become um"), (("nm", "s", "pN"), "pN would be added"),
                         (("um", "s", "pN"), "nm would become um and pN")):
        with pytest.raises(Refusal) as refused:
            model_store.save_user_model(_small_doc(), units=units)
        said = str(refused.value)
        assert refused.value.field == "units" and words in said and "bounds/wide.json" in said, said
        assert "mean something else" not in said, said
    model_store.save_user_model(_small_doc("UMTESTTHREE"), units=("nm", "s", "pN"), ranges="wide")
    with pytest.raises(Refusal, match="pN would be taken away"):
        model_store.save_user_model(_small_doc("UMTESTTHREE"), units=("nm", "s"))
    assert _held(folder) == before


def test_a_converted_number_is_written_as_it_would_be_typed(own_models):
    """A number converted into the units file's words is written to 15 digits, all that a decimal number keeps for sure,
    so that 5 to 20 nm given in um is 5 to 20 and a file a person typed so holds the same values. Every thousandth up to
    1 um, whose conversion mostly ends in a run of nines, comes out whole in nm."""
    import json
    for thousandths in range(2, 999):
        three = (thousandths, thousandths - 1, thousandths + 1)
        held = {**dict(zip(("value", "lo", "hi"), (number / 1000 for number in three))), "unit": "um"}
        assert model_store._in_words(held, ("nm", "s")) == three
    micro = _small_doc(x_scale={"value": 0.01, "lo": 0.005, "hi": 0.02, "unit": "um"})
    folder = own_models / "umtestsmall"
    (folder / "bounds").mkdir(parents=True)
    typed = folder / "bounds" / "default.txt"
    typed.write_text("# Parameters\nk1 in (0.5, 1.5)\nd0 in (0.01, 0.1)\n"
                     "# Dimensional Parameters\nx_scale in (5, 20)\nt_scale in (0.005, 0.02)\n", encoding="utf-8")
    model_store.save_user_model(micro, units=("nm", "s", "pN"))
    assert sorted(_held(folder)) == ["UMTESTSMALL.json", "bounds/default.txt", "cells/default.json", "units.json"]
    assert json.loads((folder / "cells" / "default.json").read_text(encoding="utf-8"))["scales"]["x_scale"] == 10.0


def test_a_name_of_ranges_in_another_case_is_the_one_that_is_there(own_models):
    """On Windows two names that differ in their capitals alone are one file, and elsewhere two. A save under the name
    of ranges that are there, in other capitals, writes the files that are there, the bounds file and the cell alike,
    under the name as it is spelt there; a text file so named stands in its way."""
    from core.refusals import Refusal
    model_store.save_user_model(_small_doc(), ranges="Weak noise")
    folder = own_models / "umtestsmall"
    names = sorted(_held(folder))
    doc = _small_doc()
    doc["params"]["k1"]["hi"] = 1.75                            # the bounds file alone changes, then the cell alone
    model_store.save_user_model(doc, ranges="weak NOISE")
    assert sorted(_held(folder)) == names
    doc["params"]["k1"]["value"] = 1.25
    model_store.save_user_model(doc, ranges="weak noise")
    assert sorted(_held(folder)) == names
    assert dict(_limits(folder / "bounds" / "Weak noise.json")[0])["k1"] == (0.5, 1.75)
    assert file_manager.parse_values_file(folder / "cells" / "Weak noise.json")[1]["k1"] == 1.25
    (folder / "cells" / "Typed.txt").write_text("# Parameters\nk1 = 1\n", encoding="utf-8")
    with pytest.raises(Refusal, match="Typed.txt") as refused:
        model_store.save_user_model(doc, ranges="typed")
    assert refused.value.field == "ranges"


def test_a_name_of_ranges_has_a_most_length(own_models):
    """A name of ranges names two files, and a computer takes names of files only so long: one too long is refused under
    the ranges in a sentence that says how long it is and how long it may be, not as a file that is not there."""
    from core.refusals import Refusal
    longest = "r" * model_store.RANGES_NAME_MOST
    model_store.save_user_model(_small_doc(), ranges=longest)
    assert (own_models / "umtestsmall" / "bounds" / f"{longest}.json").is_file()
    before = _held(own_models)
    with pytest.raises(Refusal) as refused:
        model_store.save_user_model(_small_doc(), ranges=longest + "r")
    said = str(refused.value)
    assert refused.value.field == "ranges" and str(len(longest)) in said and str(len(longest) + 1) in said, said
    assert _held(own_models) == before


def _derived_doc(name="UMTESTDERIVED", *, width="nm"):
    """A version-5 doc with one drive in newtons whose scale is derived from a stiffness and a width, in ``width``."""
    doc = _small_doc(name)
    doc["variables"][0]["drift"] = "-k1*x + F"
    doc["entry_points"] = [{"name": "F", "unit": "N", "scale": "f_scale",
                            "derived": {"expr": "kappa*w", "inputs": {"kappa": "pN/nm", "w": width}}}]
    return doc


def test_a_derived_scale_is_not_ranged_beside_what_it_is_derived_from(own_models, tmp_path):
    """A bounds file may range a derived scale itself, in place of what it is derived from. With both, the drive is
    divided by the scale and nothing reads the rest, which a training would infer for nothing: a model file that gives
    both is refused, at load and at a save, naming the two. The scales the model declares are then the derived one, in
    its entry point's unit, in place of what it is derived from. An input another derived scale still reads is given
    beside it. A bounds file with both is still in no trouble, for a run takes it."""
    import json
    doc = _doc_version_5()
    assert list(model_store.declared_scales(doc).items()) == [("x_scale", "nm"), ("t_scale", "ms"), ("T", "K")]
    doc["rescale"]["f_scale"] = {"value": 10.0, "lo": 1.0, "hi": 100.0, "unit": "pN"}
    path = tmp_path / "UMTESTFIVE.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    for refuse in (lambda: model_store.load_user_model(path), lambda: model_store.save_user_model(doc)):
        with pytest.raises(ValueError) as refused:
            refuse()
        assert "'T'" in str(refused.value) and "'f_scale'" in str(refused.value), refused.value
    assert not own_models.exists()
    del doc["rescale"]["T"]
    assert list(model_store.declared_scales(doc).items()) == [("x_scale", "nm"), ("t_scale", "ms"), ("f_scale", "N")]
    model_store.save_user_model(doc)
    assert [name for name, _ in _limits(own_models / "umtestfive" / "bounds" / "default.json")[1]] == [
        "x_scale", "t_scale", "f_scale"]

    two = _derived_doc()
    two["variables"][0]["drift"] = "-k1*x + F + G"
    two["entry_points"].append({"name": "G", "unit": "N", "scale": "g_scale",
                                "derived": {"expr": "2*kappa*w", "inputs": {"kappa": "pN/nm", "w": "nm"}}})
    two["rescale"].update({"f_scale": {"value": 10.0, "lo": 1.0, "hi": 100.0, "unit": "pN"},
                           "kappa": {"value": 1.0, "lo": 0.5, "hi": 2.0, "unit": "pN/nm"},
                           "w": {"value": 1.0, "lo": 0.5, "hi": 2.0, "unit": "nm"}})
    assert list(model_store.declared_scales(two)) == ["x_scale", "t_scale", "f_scale", "kappa", "w"]
    model_store.save_user_model(two)

    typed = model_store.load_user_model(_TYPED_MODEL_FILE)
    both = tmp_path / "both.txt"
    both.write_text((_TYPED_MODEL_FILE.parent / "bounds" / "master_tier1.txt").read_text(encoding="utf-8").replace(
        "T in (280,", "f_scale in (1, 100)\nT in (280,"), encoding="utf-8")
    assert "f_scale" in both.read_text(encoding="utf-8")
    assert model_store.bounds_trouble(typed, both, ("nm", "ms", "pN", "kHz")) == ""


def test_an_input_in_another_unit_than_the_units_file_is_refused(own_models):
    """A derived scale reads what it is derived from out of the bounds file as it stands, so an input declared in
    another unit than the file's would put every drive off, and a run refuses each. The save refuses it first, under the
    units, whether or not the model gives the input a value yet, naming the input and both units. In the file's own unit
    it is written; and with the scale itself ranged, nothing reads it."""
    from core.refusals import Refusal
    doc = _derived_doc(width="um")
    given = copy.deepcopy(doc)
    given["rescale"]["w"] = {"value": 1.0, "lo": 0.5, "hi": 2.0, "unit": "um"}
    for one in (doc, given):
        with pytest.raises(Refusal) as refused:
            model_store.save_user_model(one, units=("nm", "s", "pN"))
        said = str(refused.value)
        assert refused.value.field == "units" and "'w'" in said and "um" in said and "nm" in said, said
    assert not own_models.exists()
    model_store.save_user_model(_derived_doc())
    doc["rescale"]["f_scale"] = {"value": 10.0, "lo": 1.0, "hi": 100.0, "unit": "pN"}
    model_store.save_user_model({**doc, "name": "UMTESTRANGES"}, units=("nm", "s", "pN"))


def test_numbers_given_as_text_in_an_older_file_are_numbers_in_version_5(own_models):
    """Files of versions 1 to 4 may give a start and a parameter's numbers as text, which every PRISM so far has read as
    the numbers they spell and saved so. Read as version 5 they are numbers, and the model saves; a number keeps its
    kind. A version-5 file gives numbers alone, and one with text for a number is refused, naming what holds it."""
    import json
    folder = own_models / "umtesttext"
    folder.mkdir(parents=True)
    path = folder / "UMTESTTEXT.json"
    whole = _doc_version_3("UMTESTTEXT")
    del whole["variables"][1]
    whole["variables"][0]["init"] = 1
    whole["params"]["k1"]["hi"] = 2
    current = {**{key: whole[key] for key in ("name", "params", "rescale")}, "schema_version": 4,
               "variables": [{key: value for key, value in whole["variables"][0].items() if key != "forcing"}]}
    for doc in (whole, current):
        doc = copy.deepcopy(doc)
        path.write_text(json.dumps(doc), encoding="utf-8")
        plain = model_store.load_user_model(path)
        assert isinstance(plain["variables"][0]["init"], int) and isinstance(plain["params"]["k1"]["hi"], int)
        doc["variables"][0]["init"] = "1"
        doc["params"]["k1"] = {"value": "1.0", "lo": "0.5", "hi": "2", "box": "linear"}
        path.write_text(json.dumps(doc), encoding="utf-8")
        loaded = model_store.load_user_model(path)
        assert loaded == plain and loaded["schema_version"] == 5, loaded
        model_store.save_user_model(doc)
        assert file_manager.parse_values_file(folder / "cells" / "default.json")[0] == {"x_init": 1.0}
    for change, needles in ((lambda five: five["variables"][0].update(init="1"), ("Variable 'x'", "init", "'1'")),
                            (lambda five: five["params"]["k1"].update(lo="0.5"), ("Parameter 'k1'", "lo", "'0.5'"))):
        five = _small_doc("UMTESTTEXT")
        change(five)
        path.write_text(json.dumps(five), encoding="utf-8")
        with pytest.raises(ValueError) as refused:
            model_store.load_user_model(path)
        assert all(needle in str(refused.value) for needle in needles), refused.value


def test_bounds_trouble_is_a_sentence_whatever_the_units_hold(own_models, tmp_path):
    """Whatever a word of the units holds, a number, a bracket, nothing at all, the trouble is told in a sentence and
    nothing is raised: one that names the units when the bounds file reads, and the file when that cannot be read."""
    doc = model_store.load_user_model(_TYPED_MODEL_FILE)
    path = _TYPED_MODEL_FILE.parent / "bounds" / "master_tier1.txt"
    for word in ("3", "10 nm", "nm)", "(", "%", "1/0", "degC", "mz", "-", "inf", "nan", "2*ms", "ms^2", "None",
                 "\u00e9", "'", "\\", "[length]", "nm nm", "0*ms", "", " "):
        for units in ((word,), ("nm", "ms", "pN", word), (word, "nm", "ms", "pN"), ("nm", "pN", word)):
            said = model_store.bounds_trouble(doc, path, units)
            assert isinstance(said, str), (units, said)
            assert said == "" or (said.endswith(".") and not said.endswith(": .")), (units, said)
            assert "object has no attribute" not in said, (units, said)
            assert "ms" in units or "ms" in word or said, f"no time among {units}, and no trouble"
    for word in ("3", "nm)", "mz", " "):
        said = model_store.bounds_trouble(doc, path, ("nm", "ms", "pN", word))
        assert repr(word) in said and "units" in said and path.name not in said, said
    broken = tmp_path / "typed.txt"
    broken.write_bytes(b"\xff\xfe\x00 not text")
    assert "bounds file" in model_store.bounds_trouble(doc, broken, ("nm", "ms", "3"))
    assert "units" in model_store.bounds_trouble(doc, path, str(broken))


def test_the_name_units_is_refused(own_models):
    """A model named UNITS would have units.json for its model file, which is the name of its units file: the name is
    refused, in any case, for a new model and at a save, and nothing is written."""
    from core.refusals import Refusal
    for name in ("units", "UNITS", " Units "):
        with pytest.raises(Refusal, match="UNITS") as refused:
            model_store.new_model_name(name)
        assert refused.value.field == "model"
        with pytest.raises(Refusal, match="UNITS") as refused:
            model_store.save_user_model(_small_doc(name))
        assert refused.value.field == "model"
    assert not own_models.exists()
    assert model_store.new_model_name("units2") == "UNITS2"


def test_a_taken_name_is_refused_in_any_case(own_models):
    """A new model's name comes back in capitals. The name of a model that is there is refused however it is written,
    and so is one no model may have; a folder left without a model file takes no name."""
    from core.refusals import Refusal
    model_store.save_user_model(_small_doc("UMTESTTAKEN"))
    (own_models / "umtestleft" / "bounds").mkdir(parents=True)
    assert model_store.new_model_name(" umTestFree ") == "UMTESTFREE"
    assert model_store.new_model_name("UmTestLeft") == "UMTESTLEFT"
    for name, needle in (("UMTESTTAKEN", "UMTESTTAKEN"), ("umtesttaken", "UMTESTTAKEN"), ("UmTestTaken", "UMTESTTAKEN"),
                         ("", "letter"), ("2x", "letter"), ("con", "reserved")):
        with pytest.raises(Refusal, match=needle) as refused:
            model_store.new_model_name(name)
        assert refused.value.field == "model", name


def test_bounds_trouble_names_what_is_missing(own_models, tmp_path):
    """Why a bounds file cannot be used with a model is told as a run would refuse it, in a sentence that names what is
    at fault: a parameter of the equations it leaves out, one they do not name, limits that are no range, a scale that
    may reach 0, no time scale or one too long to simulate, units that cannot give a temperature its force, and a file
    that is not there or cannot be read. Each is a file a run fails on, one whose limits are no range before it starts,
    at the Prior step; and a file a run takes is in no trouble, whatever scales it gives: each of the hair bundle's own
    three, one of which ranges neither its force scale nor its temperature, one of which ranges the force scale itself,
    and a scale no equation names."""
    from types import SimpleNamespace
    from core import cli
    from core.gui.panels.inference import prior_tab
    from core.SBI import derived, prior_parts, set_prior
    doc = model_store.load_user_model(_TYPED_MODEL_FILE)
    spec = SimpleNamespace(compiled=model_store.compile_model(doc))
    units = file_manager.parse_units_file(_TYPED_MODEL_FILE.parent / "units.txt")
    shipped = _TYPED_MODEL_FILE.parent / "bounds"
    path = tmp_path / "typed.txt"
    text = (shipped / "master_tier1.txt").read_text(encoding="utf-8")

    def told(change=None, units=units) -> str:
        held = text
        if change is not None:
            assert change[0] in text, change
            held = text.replace(*change)
        path.write_text(held, encoding="utf-8")
        return model_store.bounds_trouble(doc, path, units)

    def fails(units=units) -> bool:
        """Whether a run fails on the file: at its configuration, the names a prior is built over, the limits the
        Prior step takes, its scales' draws, or its record's clock."""
        try:
            cfg = cli.make_sim_config("UMTEST", [], True, str(path), units_override=units, hw=config.cpu_device())
            set_prior._own_order(cfg, spec)
            assert prior_tab._limits_trouble(cfg) == ""
            assert prior_parts.build_rescale_prior(cfg).sample((8,)).isfinite().all()
            assert cfg.steady_idx > 0
            if derived.uses_derived_f_scale(cfg.rescale_idx):
                assert cfg.k_b_cell > 0
        except (ValueError, KeyError, AssertionError):
            return True
        return False

    for name in ("master.txt", "master_spont.txt", "master_tier1.txt"):
        assert model_store.bounds_trouble(doc, shipped / name, units) == "", name
    assert told() == "" and not fails()
    assert told(("T in", "y_scale in")) == "" and not fails(), "a scale a run accepts"
    assert told(("T in (280,", "T in (0,")) == "" and not fails(), "a temperature from 0 is drawn as any number"
    said = told(("beta in (0.5, 100)\n", ""))
    assert "beta" in said and "k" not in said.replace("beta", "").split() and fails(), said
    said = told(("tau_c in", "tau_d in"))
    assert "tau_c" in said and "tau_d" in said and fails(), said
    said = told(("delta_E in (0, 30)\n", "delta_E in (0, 30)\ngamma in (0, 1)\n"))
    assert "gamma" in said and fails(), said
    said = told(("lam in (0.1, 50)", "lam in (50, 0.1)"))
    assert "The lower limit of lam, 50, must be less" in said and fails(), said
    for change, needle in ((("t_scale in (1,", "t_scale in (0,"), "t_scale"),
                           (("x_scale in (10,", "x_scale in (-10,"), "x_scale"),
                           (("t_scale in (1, 40)\n", ""), "t_scale"),
                           (("t_scale in (1, 40)", "t_scale in (1, 3000)"), "3 s"),
                           (("lam in (0.1, 50)", "lam in 0.1, 50"), "typed.txt")):
        assert needle in told(change) and fails(), change
    assert "force" in told(units=("nm", "ms")) and fails(units=("nm", "ms"))
    assert "mz" in told(units=("nm", "ms", "mz")) and fails(units=("nm", "ms", "mz"))
    assert "gone.txt" in model_store.bounds_trouble(doc, tmp_path / "gone.txt", units)
    path.write_bytes(b"\xff\xfe\x00 not text")
    assert "typed.txt" in model_store.bounds_trouble(doc, path, units)

    # as a save writes one, and with the units of the model's own file when none are given
    model_store.save_user_model({**doc, "name": "UMTESTOWN"}, units=units)
    assert model_store.bounds_trouble({**doc, "name": "UMTESTOWN"}, config.bounds_folder("UMTESTOWN") / "default.json",
                                      None) == ""


def test_the_builder_opens_a_model_whose_scales_it_cannot_show_read_only(own_models):
    """The builder's form holds one number for the length scale, in nm, and one for the time scale, in s, and a save
    from it ranges each from half to twice its number. A model it would show wrongly opens read-only, the reason said
    with its other parts: a scale in another unit, whose box then says the unit with the number; a range of its own; a
    scale beyond the two. A model whose scales the form can hold opens for editing."""
    import json
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    qt_app()
    in_ms = {"t_scale": {"value": 10.0, "lo": 5.0, "hi": 20.0, "unit": "ms"}}
    ranged = {"x_scale": {"value": 10.0, "lo": 1.0, "hi": 20.0, "unit": "nm"}}
    beyond = _small_doc("UMTESTBEYOND")
    beyond["variables"][0]["drift"] = "-k1*x + F"
    beyond["entry_points"] = [{"name": "F", "unit": "N", "scale": "f_scale"}]
    beyond["rescale"]["f_scale"] = {"value": 1.0, "lo": 0.5, "hi": 2.0, "unit": "pN"}
    unit_words, range_words = "a scale in another unit than nm or s", "a scale with a range of its own"
    cases = ((_small_doc("UMTESTMS", **in_ms), unit_words, ("10.0", "10.0 ms")),
             (_small_doc("UMTESTRANGED", **ranged), range_words, ("10.0", "0.01")),
             (_small_doc("UMTESTBOTH", **in_ms, **ranged), f"{unit_words} and {range_words}", ("10.0", "10.0 ms")),
             (beyond, "entry points and a scale beyond those of length and time", ("10.0", "0.01")))
    mb = build_part(ModelBuilderScreen)
    for doc, parts, shown in cases:
        path = config.model_file(doc["name"])
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(doc), encoding="utf-8")
        before = _held(own_models)
        mb.load_existing(doc["name"])
        assert mb.status.text() == (f"This model uses {parts}, which the model builder cannot show yet. It is open "
                                    f"read-only, so that a save cannot drop them."), mb.status.text()
        assert _live_inputs(mb) == [] and (mb.x_scale.text(), mb.t_scale.text()) == shown, doc["name"]
        mb._save()
        assert _held(own_models) == before
    plain = _small_doc("UMTESTPLAIN")
    path = config.model_file("UMTESTPLAIN")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(plain), encoding="utf-8")
    mb.load_existing("UMTESTPLAIN")
    assert model_store.builder_view(path) == (plain, None) and mb.btn_save.isEnabled()
    assert (mb.x_scale.text(), mb.t_scale.text()) == ("10.0", "0.01") and mb._assemble_doc() == plain


def test_the_builder_saves_nothing_while_a_task_runs(own_models):
    """Save refuses while a task runs anywhere in the window, and nothing is written; once it ends, Save writes."""
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    from tests._runs import running
    qt_app()
    mb = _typed_in(ModelBuilderScreen, "UMTESTLIVE", "-k*x", "0", "0.5", {"k": (1.0, 0.5, 2.0)})
    try:
        with running():
            mb._save()
            assert "task is running" in mb.status.text() and not own_models.exists()
        mb._save()
        assert mb.status.text().startswith("Saved 'UMTESTLIVE'"), mb.status.text()
        assert sorted(_held(own_models / "umtestlive")) == ["UMTESTLIVE.json", "bounds/default.json",
                                                            "cells/default.json", "units.json"]
    finally:
        registry.unregister("UMTESTLIVE")


def test_a_model_with_a_drive_is_still_refused_by_inference(tmp_path, monkeypatch):
    """A model of one's own with a drive is registered but refused by parameter inference, whichever version declares
    it: a version-3 file with a drive, as the builder used to save it, whose drive is read as an entry point now, and
    which registering leaves on disk as it was; the same model saved now, as version 5 with its entry point; and a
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


@pytest.mark.usefixtures("own_models")
def test_a_model_round_trips_through_the_builder_and_back():
    """Build a model in the screen, save it, load it back, and the form assembles the SAME document.

    The builder is the one surface where a user types a model from nothing, and every field it drops
    on the way back is silent: a box coordinate or an initial condition that quietly reverts to its
    default would be discovered only by a later run that behaved differently from the form the
    operator was looking at. The pieces are individually tested -- ``_ParamRow`` preserves a custom
    box across a re-detect, ``model_store`` emits a parseable triple -- but nothing has ever asserted
    that the WHOLE path is lossless.

    Exercises the fields most likely to be lost: a log box with a positive lower bound, a non-default
    initial condition, and both display scales, each with the range the form gives it, half to twice its
    value. The document the form assembles is version 5, its variables carrying no forcing key.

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
        assert before["schema_version"] == 5, before["schema_version"]
        assert before["rescale"] == {"x_scale": {"value": 25.0, "lo": 12.5, "hi": 50.0, "unit": "nm"},
                                     "t_scale": {"value": 0.02, "lo": 0.01, "hi": 0.04, "unit": "s"}}, before["rescale"]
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
    strength and its initial condition, and nothing else; and the document the builder assembles is version 5, its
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
    assert doc["schema_version"] == 5, doc["schema_version"]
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
    the form assembling the version-5 form of the document the file holds, and its Save writes that. An older file
    becomes version 5 only when it is saved there: a version-1 file, as an older builder wrote it, is opened without a
    byte or a modification time changing, and, saved, is version 5. The two models written here are written into a
    folder of models of this test's own, so that the real inputs are never touched."""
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
            assert mb._assemble_doc() == model_store.to_version_5(doc)
            mb._save()
            assert mb.status.text().startswith(f"Saved '{name}'"), mb.status.text()
            assert json.loads(json_path.read_text(encoding="utf-8")) == model_store.to_version_5(doc)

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
            assert written["schema_version"] == 5, written["schema_version"]
            assert [sorted(v) for v in written["variables"]] == [["D", "drift", "init", "name"]] * 2, written
        finally:
            _remove_user_model(name)
            _remove_user_model(older)
            registry.load_user_models()


def test_a_model_opened_after_a_read_only_one_is_editable_and_shows_its_own_fields(tmp_path, monkeypatch):
    """The list's Edit opens a model in the one builder Your own models holds, with no blank form between two
    openings. So a model the builder may edit, opened after one it opens read-only, must take back every input the
    read-only one disabled and show its own fields, none left from the first: Edit pressed on the typed hair-bundle
    model, which opens read-only, then on the small test model SPRINGTEST2 leaves the form exactly as Edit on
    SPRINGTEST2 alone leaves it, every input taking typing again, Validate and Save among them, and each box holding
    SPRINGTEST2's name, variables, equations, parameters and scales. Both files, a copy of the typed model's and the
    small model's, in a folder of models of this test's own, are only read."""
    import shutil
    from PySide6.QtWidgets import QComboBox
    from core.gui.screens.models_screen import ModelsScreen
    qt_app()
    typed = config.model_file("HAIRBUNDLEGATINGSPRING3D")
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "Models")
    config.model_file("HAIRBUNDLEGATINGSPRING3D").parent.mkdir(parents=True)
    shutil.copy2(typed, config.model_file("HAIRBUNDLEGATINGSPRING3D"))
    small_typed_model(config.MODELS_PATH, "SPRINGTEST2")

    def form(builder) -> list:
        """What a person could type into or press on the builder now, each with what it shows."""
        return sorted((type(w).__name__, w.currentText() if isinstance(w, QComboBox) else w.text())
                      for w in _live_inputs(builder))

    paths = [config.model_file(name) for name in ("HAIRBUNDLEGATINGSPRING3D", "SPRINGTEST2")]
    held = [(path.read_bytes(), path.stat().st_mtime_ns) for path in paths]
    models = build_part(ModelsScreen, on_saved=lambda name: None)
    builder = models.builder
    models._edit_user_model("HAIRBUNDLEGATINGSPRING3D")
    assert models.current_page() == "builder" and _live_inputs(builder) == [], "the premise: it opens read-only"
    models._edit_user_model("SPRINGTEST2")
    alone = build_part(ModelsScreen, on_saved=lambda name: None)
    alone._edit_user_model("SPRINGTEST2")

    editing = "Editing 'SPRINGTEST2'. Renaming saves a copy under the new name."
    assert builder.status.text() == alone.builder.status.text() == editing, builder.status.text()
    assert form(builder) == form(alone.builder), "the form is not what Edit on SPRINGTEST2 alone gives"
    live = set(_live_inputs(builder))
    assert {builder.name_edit, builder.vars_edit, builder.x_scale, builder.t_scale, builder.btn_validate,
            builder.btn_save} <= live, "an input the read-only model disabled stayed disabled"
    assert all({row.drift, row.noise, row.init} <= live for row in builder._var_rows)
    assert (builder.name_edit.text(), builder.vars_edit.text()) == ("SPRINGTEST2", "x, v")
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


@pytest.mark.usefixtures("own_models")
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
def builder_screen(tmp_path, monkeypatch):
    """The model builder's screen class, every model's folder a folder of the test's own, put back after."""
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path / "Models")
    qt_app()
    return ModelBuilderScreen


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


def test_a_model_whose_short_integration_diverges_is_refused(builder_screen, monkeypatch):
    """dx/dt = k x^2 from x = 1 at k = 1 runs off to infinity within the check's 100 steps of 0.05 (the frame interval
    over twice the builder's time scale, 0.01 s): Save refuses it with the check's sentence and writes nothing, the
    check run on the plain stepping in double precision."""
    calls = _spied(monkeypatch)
    name = "UMTESTBLOWUP"
    mb = _typed_in(builder_screen, name, "k*x^2", "0", "1", {"k": (1.0, 0.5, 2.0)})
    try:
        mb._save()
        assert "Validation integration diverged (NaN/inf)" in mb.status.text(), mb.status.text()
        assert calls == [(torch.float64, 100, pytest.approx(0.05))], calls
        assert not config.model_file(name).exists() and registry.get(name) is None
    finally:
        _remove_user_model(name)


def test_a_model_whose_short_integration_overflows_single_precision_is_refused(builder_screen,
                                                                               monkeypatch):
    """dx/dt = k x at k = 40, noiseless, from x = 1: at the check's step of 0.05 each plain step triples x, and the 100
    steps reach 3^100, about 5e47, finite in double precision but past single precision's largest number, the precision
    the simulation kernel runs in. Save refuses it with the check's sentence and writes nothing, though the check
    integrates in double precision."""
    assert math.isfinite(3.0 ** 100) and 3.0 ** 100 > torch.finfo(torch.float32).max
    calls = _spied(monkeypatch)
    name = "UMTESTSINGLE"
    mb = _typed_in(builder_screen, name, "k*x", "0", "1", {"k": (40.0, 20.0, 60.0)})
    try:
        mb._save()
        assert "Validation integration diverged (NaN/inf)" in mb.status.text(), mb.status.text()
        assert calls == [(torch.float64, 100, pytest.approx(0.05))], calls
        assert not config.model_file(name).exists() and registry.get(name) is None
    finally:
        _remove_user_model(name)


def test_a_sound_model_saves(builder_screen, monkeypatch):
    """dx/dt = -k x with a noise strength d0, from x = 0.5: the check's short integration on the plain stepping stays
    finite, and Save writes the model and registers it."""
    calls = _spied(monkeypatch)
    name = "UMTESTSOUND"
    mb = _typed_in(builder_screen, name, "-k*x", "d0", "0.5",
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
