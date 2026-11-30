"""The C printer for typed models, and the runtime compiler that builds the printed text for the card.

On the processor, the printer's rules node by node: a literal is the float32 torch rounds a Python float to; a leading
run of numbers in a sum or a product is folded in double, as the closures fold it, and rounded once; each power takes
torch's own rule for its exponent; each whitelisted function prints as its float function; a constant with no value in
single precision is refused under the model (under the experiment in a recorded channel); and no name a user typed
reaches the printed text.

On the card, the printed text compiled by NVIDIA's runtime compiler, its arithmetic today's compiled step's: every
intermediate, drift, noise strength, noise amplitude and channel of each shipped typed model, and of a synthetic model
that uses every function and every power of the grammar, evaluated at random points of its box (the first at plus and
minus zero and at the smallest numbers either side) against the reference, the closures of the forms the compiled step
computes (each number intermediate written into its readers, a noise strength that is a number doubled in double),
which are checked equal to the step's own sources. Equal to the bit when compiled without contraction into fused
multiply-adds, within float32's tolerance with it. The model's own closures, which read an intermediate as its own
value, agree wherever writing a number in changes no rounding, as in every shipped model; the synthetic model holds a
place where they part, a number intermediate that joins a run of numbers once written in. Besides: no double precision
in a model's code but the three instructions inside NVIDIA's own sin, cos and tan; a compile error carrying the
compiler's log; and each kind of argument reaching a kernel as given, from a thread that has run nothing on the card as
from any other.
"""
import json
import math
import re
import threading
from pathlib import Path

import numpy as np
import pytest
import sympy
import torch

from core import registry
from core.Models import cuda_model, user_model
from core.refusals import Refusal
from core.Solvers import nvrtc

SHIPPED = ("HAIRBUNDLEGATINGSPRING3D", "SHM", "SHM2")
POINTWISE = SHIPPED + ("SYNTHETIC",)
_CARD = torch.device("cuda")
_OUTPUTS = ("intermediates", "drift", "D", "g", "channels")


class _Synthetic:
    """A model typed for the check alone, using what no shipped model does: every whitelisted function, every case of a
    power the printer tells apart (0.5, -0.5, -1, 1, 2, 3, -2, an exponent a hair from 2 and one a hair from 0.5, a
    general one, a symbol, a number base), runs of numbers at the front of a sum and of a product, a noise strength
    that goes negative and one that goes NaN, and two number intermediates: k1, read by a drift as a factor, where
    writing it in changes no rounding, and z, which joins a run of numbers once written in, read by a drift and by the
    channel run, where the compiled step's forms and the model's own closures part."""

    def __init__(self):
        self.compiled = user_model.parse_user_model(
            variables=[{"name": "x", "drift": "u - w + 0.001*q + k1*x", "D": "s*x"},
                       {"name": "y", "drift": "r - b*y + sign(y - 1) + x + z + 1", "D": "log(x)"}],
            intermediates=[
                {"name": "k1", "expr": "exp(2) + pi"},
                {"name": "u", "expr": "1 + pi + x"},
                {"name": "w", "expr": "2*pi*a*y"},
                {"name": "q", "expr": "x^0.5 + x^(-0.5) + y^(-1) + y^2 + x^3 + y^(-2) + Abs(x)^2.5 + Abs(y)^a + 2^x"
                                      " + x^1.0 + y^2.0000000001 + Abs(x)^0.5000000001"},
                {"name": "r", "expr": "sin(x) + cos(y) + tan(0.3*x) + asin(0.1*tanh(y)) + acos(0.2*tanh(x)) + atan(x)"
                                      " + sinh(0.1*y) + cosh(0.1*x) + exp(0.1*y) + log(Abs(y) + 1) + sign(x)"
                                      " + Abs(y)"},
                {"name": "z", "expr": "pi"}])
        self.box = [(0.5, 2.0)] * len(self.compiled.param_names)
        self.channels = [("run", "x + z + 1")]


@pytest.fixture(scope="module")
def specs():
    """The shipped typed models, registered from their files as the window and the command line register them, and the
    synthetic model. The models this registered are taken out again when the module ends."""
    before = set(registry.user_model_names())
    registry.load_user_models()
    try:
        found = {name: registry.get(name) for name in SHIPPED}
        assert all(spec is not None for spec in found.values()), registry.load_errors
        found["SYNTHETIC"] = _Synthetic()
        yield found
    finally:
        for name in set(registry.user_model_names()) - before:
            registry.unregister(name)


def _box(spec) -> list[tuple[float, float]]:
    """The parameter box of a model, (lo, hi) for each parameter in the compiled order."""
    if isinstance(spec, _Synthetic):
        return spec.box
    params = json.loads(Path(spec.spec_path).read_text(encoding="utf-8")).get("params", {})
    out = []
    for name in spec.compiled.param_names:
        bound = params.get(name)
        # a version-4 model file holds a box, an older one a bare value: SHM2's box is its bounds file's, 0 to 2
        out.append((float(bound["lo"]), float(bound["hi"])) if isinstance(bound, dict) else (0.0, 2.0))
    return out


def _points(spec, n: int, seed: int):
    """Random states, parameters and drives on the card in float32: the state in (-3, 10), each parameter uniform in its
    box, each drive in (-1, 1); the first four rows' states at the edges where sign and Abs turn, plus and minus zero
    and the smallest numbers either side."""
    compiled = spec.compiled
    generator = torch.Generator().manual_seed(seed)
    states = -3.0 + 13.0 * torch.rand((n, len(compiled.var_names)), generator=generator, dtype=torch.float64)
    states[:4, :] = torch.tensor([0.0, -0.0, 1e-30, -1e-30], dtype=torch.float64).unsqueeze(1)
    box = _box(spec)
    u = torch.rand((n, len(box)), generator=generator, dtype=torch.float64)
    params = (torch.stack([lo + (hi - lo) * u[:, k] for k, (lo, hi) in enumerate(box)], dim=1) if box else
              torch.zeros((n, 0), dtype=torch.float64))
    drives = -1.0 + 2.0 * torch.rand((n, compiled.n_drive_channels), generator=generator, dtype=torch.float64)
    return tuple(t.to(_CARD, torch.float32) for t in (states, params, drives))


def _channels(spec) -> list[tuple[str, str]]:
    """Each variable as a recorded channel, each intermediate, and the synthetic model's own channels."""
    compiled = spec.compiled
    return ([(f"v_{name}", name) for name in compiled.var_names]
            + [(f"i_{name}", name) for name in compiled.intermediate_names]
            + (spec.channels if isinstance(spec, _Synthetic) else []))


def _folded(compiled) -> dict:
    """Each intermediate whose value is a number, by symbol, as today's compiled step writes it into its readers
    (``user_model._step_sources``): one that reads nothing, or only intermediates that are numbers, is that number."""
    numbers: dict = {}
    for name, expr in zip(compiled.intermediate_names, compiled.intermediate_exprs):
        folded = expr.xreplace(numbers)
        if folded.is_number:
            numbers[sympy.Symbol(name)] = folded
    return numbers


def _arguments(compiled, states, params, drives) -> tuple:
    """The closures' flat arguments before the intermediates: each variable's column, each parameter's, and each entry
    point's drive."""
    args = tuple(states[:, j] for j in range(len(compiled.var_names))) + tuple(params.unbind(1))
    return args + (tuple(drives.unbind(1)) if compiled.entry_points else ())


def _column(value, n: int) -> torch.Tensor:
    """A closure's value as a column of ``n`` float32s: a number rounded once to float32, as torch rounds it."""
    return value if torch.is_tensor(value) else torch.full((n,), float(value), device=_CARD)


def _reference(spec, channels, states, params, drives) -> dict:
    """The reference: the closures (``_compile_tree``) of the forms today's compiled step computes, on float32 tensors
    on the card. Each number intermediate is written into its readers as the step writes it; a model without entry
    points adds its drive after each drift, and a model with entry points anchors a drift that is a number with + 0;
    each noise strength is as typed, and its amplitude takes the step's noise law, 2 D + 0, a strength that is a number
    doubled as Python float arithmetic, in double, as the step doubles it; each channel is written as the drifts are."""
    compiled = spec.compiled
    n = states.shape[0]
    numbers = _folded(compiled)
    layout = compiled.var_names + compiled.param_names + compiled.entry_names + compiled.intermediate_names
    index = {sympy.Symbol(name): i for i, name in enumerate(layout)}

    def closure(expr):
        return user_model._compile_tree(expr.xreplace(numbers), index, "the reference")

    args = _arguments(compiled, states, params, drives)
    for expr in compiled.intermediate_exprs:
        args = args + (closure(expr)(args),)
    inter = (torch.stack([_column(v, n) for v in args[len(args) - len(compiled.intermediate_exprs):]], dim=1)
             if compiled.intermediate_exprs else torch.zeros((n, 0), device=_CARD))
    drift = []
    for j, expr in enumerate(compiled.drift_exprs):
        value = _column(closure(expr)(args), n)
        if compiled.implicit_drive:
            value = value + drives[:, j]
        elif expr.xreplace(numbers).is_number:
            value = value + torch.zeros_like(states[:, 0])
        drift.append(value)
    strength = [closure(expr)(args) for expr in compiled.diff_exprs]
    two_d = [2.0 * d + torch.zeros_like(states[:, 0]) for d in strength]
    g = [torch.sqrt(torch.clamp(v, min=0.0)) if compiled.state_dep_noise else torch.sqrt(v) for v in two_d]
    local = {name: sympy.Symbol(name) for name in compiled.var_names + compiled.param_names
             + compiled.intermediate_names}
    local.update({name: cls for name, (cls, _, _) in user_model._FUNCS.items()})
    local.update(user_model._CONSTANTS)
    chans = [_column(closure(user_model._parse_one(text, name, local))(args), n) for name, text in channels]
    return {"intermediates": inter, "drift": torch.stack(drift, dim=1),
            "D": torch.stack([_column(d, n) for d in strength], dim=1), "g": torch.stack(g, dim=1),
            "channels": torch.stack(chans, dim=1)}


def _compiled_step(compiled, states, params, drives) -> dict:
    """Today's compiled step's own sources (``user_model._step_sources``, from which ``build_compiled_step`` writes the
    step), evaluated eagerly on the same tensors: each intermediate that keeps a line, by its index; each drift with
    the drive added after it, or its anchor, as the step writes it; each noise strength; and its amplitude by the
    step's noise law."""
    inter_src, drift_src, drift_number, diff_src = user_model._step_sources(compiled)
    n = states.shape[0]
    scope = {"torch": torch, "math": math}
    scope.update({f"x{j}": states[:, j] for j in range(len(compiled.var_names))})
    scope.update({f"p{k}": params[:, k] for k in range(len(compiled.param_names))})
    scope.update({f"f{k}": drives[:, k] for k in range(len(compiled.entry_points))})
    inter = {}
    for m, src in inter_src:
        inter[m] = scope[f"i{m}"] = eval(src, scope)
    zeros = torch.zeros_like(states[:, 0])
    drift = []
    for j, (src, number) in enumerate(zip(drift_src, drift_number)):
        value = eval(src, scope)
        if compiled.implicit_drive:
            value = value + drives[:, j]
        elif number:
            value = value + zeros
        drift.append(_column(value, n))
    strength = [eval(src, scope) for src in diff_src]
    two_d = [2.0 * d + zeros for d in strength]
    g = [torch.sqrt(torch.clamp(v, min=0.0)) if compiled.state_dep_noise else torch.sqrt(v) for v in two_d]
    return {"intermediates": inter, "drift": torch.stack(drift, dim=1),
            "D": torch.stack([_column(d, n) for d in strength], dim=1), "g": torch.stack(g, dim=1)}


def _assert_same_bits(got: torch.Tensor, want: torch.Tensor, what) -> None:
    """``got`` is ``want`` bit for bit, the sign of a zero included (one over it is an infinity of that sign), and NaN
    where ``want`` is NaN."""
    assert got.shape == want.shape, what
    nan = torch.isnan(want)
    assert torch.equal(torch.isnan(got), nan), what
    bits_got = got.masked_fill(nan, 0.0).view(torch.int32)
    bits_want = want.masked_fill(nan, 0.0).view(torch.int32)
    assert torch.equal(bits_got, bits_want), (what, int((bits_got != bits_want).sum()),
                                              (got - want).abs().nan_to_num(0.0).max().item())


def _evaluation_source(compiled, n_channels: int) -> str:
    """The evaluation kernel: one thread a point, which calls the model's two functions and writes out everything they
    compute. Every array holds one element at least, since C has no array of none."""
    nv, ne = len(compiled.var_names), compiled.n_drive_channels
    npar, ni = len(compiled.param_names), len(compiled.intermediate_names)
    return f"""
extern "C" __global__ void prism_evaluate(const float* X, const float* P, const float* F, float* IM, float* DX,
                                          float* DD, float* G, float* CH, int n) {{
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  float x[{nv}], p[{max(npar, 1)}], f[{ne}], dx[{nv}], g[{nv}], dd[{nv}], im[{max(ni, 1)}], ch[{max(n_channels, 1)}];
  for (int v = 0; v < {nv}; ++v) x[v] = X[(size_t)t * {nv} + v];
  for (int k = 0; k < {npar}; ++k) p[k] = P[(size_t)t * {npar} + k];
  for (int e = 0; e < {ne}; ++e) f[e] = F[(size_t)t * {ne} + e];
  prism_eval(x, f, p, dx, g, dd, im);
  prism_channels(x, p, ch);
  for (int m = 0; m < {ni}; ++m) IM[(size_t)t * {ni} + m] = im[m];
  for (int v = 0; v < {nv}; ++v) {{
    DX[(size_t)t * {nv} + v] = dx[v];
    DD[(size_t)t * {nv} + v] = dd[v];
    G[(size_t)t * {nv} + v] = g[v];
  }}
  for (int c = 0; c < {n_channels}; ++c) CH[(size_t)t * {n_channels} + c] = ch[c];
}}
"""


def _evaluate(compiled, channels, states, params, drives, *, fmad: bool) -> dict:
    """The evaluation kernel's values at each point, (points, ...) float32 on the card."""
    source = (cuda_model.CARD_PRELUDE + cuda_model.model_source(compiled, channels)
              + _evaluation_source(compiled, len(channels)))
    kernel = nvrtc.load(nvrtc.compile_ptx(source, "prism_evaluate", fmad=fmad), "prism_evaluate")
    n, nv = states.shape[0], len(compiled.var_names)
    out = {"intermediates": torch.empty((n, len(compiled.intermediate_names)), device=_CARD),
           "drift": torch.empty((n, nv), device=_CARD), "D": torch.empty((n, nv), device=_CARD),
           "g": torch.empty((n, nv), device=_CARD), "channels": torch.empty((n, len(channels)), device=_CARD)}
    kernel(((n + 127) // 128, 1, 1), (128, 1, 1),
           [states, params, drives, out["intermediates"], out["drift"], out["D"], out["g"], out["channels"], n])
    torch.cuda.synchronize()
    return out


# ── the printer, on the processor ─────────────────────────────────────────────────────────────────────────────────
def test_a_literal_is_the_float32_torch_rounds_to():
    """A literal is the nearest float32 to the double, the value torch rounds a Python float to where it meets a float32
    tensor, written by its shortest decimal that reads back as that float32, with an f suffix; a negative one in
    parentheses, so that it stands as one operand wherever it is placed."""
    for value, printed in ((0.1, "0.1f"), (-0.5, "(-0.5f)"), (2.0, "2.0f"), (1e-30, "1e-30f")):
        assert cuda_model.f32_literal(value) == printed, value
        written = float(np.float32(printed.strip("()").removesuffix("f")))
        assert written == float(np.float32(value)), value
        assert written == (torch.zeros(1, dtype=torch.float32) + value).item(), value


def test_a_constant_that_is_not_finite_is_refused():
    """A constant with no value in single precision, infinite, not a number or past float32's largest, is refused under
    the model, before anything could be compiled from it."""
    for value in (math.inf, -math.inf, math.nan, 1e39, -1e39):
        with pytest.raises(Refusal) as caught:
            cuda_model.f32_literal(value)
        assert caught.value.field == "model", value


def test_a_model_or_a_channel_holding_such_a_constant_is_refused_under_its_owner():
    """The printer refuses such a constant wherever it stands: in a model's own text under the model, naming the
    expression, as in a number it folds that has no finite value (a logarithm of an intermediate that is 0); in a
    recorded channel's text under the experiment, which holds the channel, naming the channel."""
    too_large = user_model.parse_user_model(variables=[{"name": "x", "drift": "-x*1e39", "D": "0"}])
    with pytest.raises(Refusal) as caught:
        cuda_model.model_source(too_large, [("trace", "x")])
    assert caught.value.field == "model" and "dx/dt" in caught.value.message
    no_value = user_model.parse_user_model(variables=[{"name": "x", "drift": "-x + log(z)", "D": "0"}],
                                           intermediates=[{"name": "z", "expr": "0"}])
    with pytest.raises(Refusal) as caught:
        cuda_model.model_source(no_value, [("trace", "x")])
    assert caught.value.field == "model" and "dx/dt" in caught.value.message
    plain = user_model.parse_user_model(variables=[{"name": "x", "drift": "-x", "D": "0"}])
    with pytest.raises(Refusal) as caught:
        cuda_model.model_source(plain, [("trace", "x*1e39")])
    assert caught.value.field == "experiment" and "trace" in caught.value.message


def test_a_leading_run_of_numbers_is_folded_in_double():
    """The closures fold a sum or a product left to right in Python's double while its terms are numbers, and the run
    meets the first tensor as one float32: 1 + pi is 4.1415925 rounded once, where float32 terms would give 4.141593,
    and 7 pi is 21.991148, where they would give 21.99115. A number after the first tensor is rounded on its own."""
    assert cuda_model.print_c(sympy.sympify("1 + pi + x"), {"x": "x0"}) == "(4.1415925f + x0)"
    assert cuda_model.print_c(sympy.sympify("2*pi*a*y"), {"a": "p0", "y": "x1"}) == "(6.2831855f * p0 * x1)"
    assert cuda_model.print_c(sympy.sympify("7*pi*x"), {"x": "x0"}) == "(21.991148f * x0)"
    assert cuda_model.print_c(sympy.sympify("x + exp(2)"), {"x": "x0"}) == "(x0 + 7.389056f)"


def test_each_power_takes_torchs_rule():
    """torch's own rule for a number exponent: 0 fills one and 1 copies the base; 0.5, -0.5 and -1, tested on the
    double, take the square root, its reciprocal and the reciprocal; 2, 3 and -2, tested once the exponent is rounded
    to float32, take products; any other exponent, a symbol exponent and a number base take powf."""
    x, a = sympy.Symbol("x"), sympy.Symbol("a")
    src = {"x": "x0", "a": "p0"}
    for exponent, printed in ((0, "1.0f"), (1, "x0"), (0.5, "sqrtf(x0)"), (-0.5, "rsqrtf(x0)"), (-1, "(1.0f / x0)"),
                              (2, "prism_sq(x0)"), (3, "prism_cube(x0)"), (-2, "(1.0f / prism_sq(x0))"),
                              (2.0000000001, "prism_sq(x0)"), (0.5000000001, "powf(x0, 0.5f)"),
                              (2.5, "powf(x0, 2.5f)")):
        power = sympy.Pow(x, sympy.sympify(exponent), evaluate=False)
        assert cuda_model.print_c(power, src) == printed, exponent
    assert cuda_model.print_c(x ** a, src) == "powf(x0, p0)"
    assert cuda_model.print_c(2 ** x, src) == "powf(2.0f, x0)"


def test_each_function_prints_as_its_float_function():
    """Every function the grammar whitelists, as a user types it, prints as the float function torch's kernel calls for
    it; sign as torch's (0 < a) - (a < 0), which the target's prelude defines."""
    printed = {"sin": "sinf", "cos": "cosf", "tan": "tanf", "asin": "asinf", "acos": "acosf", "atan": "atanf",
               "sinh": "sinhf", "cosh": "coshf", "tanh": "tanhf", "exp": "expf", "log": "logf", "sqrt": "sqrtf",
               "Abs": "fabsf", "abs": "fabsf", "sign": "prism_sign"}
    assert set(printed) == set(user_model._FUNCS)
    local = {"x": sympy.Symbol("x")}
    local.update({name: cls for name, (cls, _, _) in user_model._FUNCS.items()})
    for name, function in printed.items():
        expr = user_model._parse_one(f"{name}(x)", name, local)
        assert cuda_model.print_c(expr, {"x": "x0"}) == f"{function}(x0)", name


_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])\d+\.?\d*(?:[eE][+-]?\d+)?f?")
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")


def test_no_users_name_is_printed(specs):
    """The printer writes each symbol as its slot (x0 for the first variable; p0, f0 and i0 for the first parameter,
    entry point and intermediate), so no name a user typed, which may be any identifier the grammar allows, a word of C
    among them, reaches the compiled text."""
    for name in SHIPPED:
        compiled = specs[name].compiled
        source = cuda_model.model_source(compiled, _channels(specs[name]))
        identifiers = set(_IDENTIFIER.findall(_NUMBER.sub(" ", source)))
        typed = (set(compiled.var_names) | set(compiled.param_names) | set(compiled.intermediate_names)
                 | set(compiled.entry_names))
        assert identifiers.isdisjoint(typed), (name, sorted(identifiers & typed))
        assert {f"x{j}" for j in range(len(compiled.var_names))} <= identifiers, name


# ── the printed text on the card ──────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
@pytest.mark.parametrize("name", POINTWISE)
def test_printed_expressions_equal_the_closures_without_contraction(specs, name):
    """Without fused multiply-adds every printed operation rounds once, in the reference's order, through the same
    float functions torch's kernels call, so the evaluation kernel's values are the reference's (the closures of the
    forms today's compiled step computes) bit for bit, the sign of a zero included, and NaN where they are NaN."""
    spec = specs[name]
    channels = _channels(spec)
    states, params, drives = _points(spec, 4096, seed=1)
    want = _reference(spec, channels, states, params, drives)
    got = _evaluate(spec.compiled, channels, states, params, drives, fmad=False)
    for key in _OUTPUTS:
        _assert_same_bits(got[key], want[key], key)


@pytest.mark.gpu
@pytest.mark.parametrize("name", POINTWISE)
def test_printed_expressions_match_the_closures_with_contraction(specs, name):
    """With fused multiply-adds, the compiler's default, a value may round otherwise than the reference's, by a few
    float32 units of its column's own size (a sum that cancels keeps the size of its terms)."""
    spec = specs[name]
    channels = _channels(spec)
    states, params, drives = _points(spec, 4096, seed=2)
    want = _reference(spec, channels, states, params, drives)
    got = _evaluate(spec.compiled, channels, states, params, drives, fmad=True)
    for key in _OUTPUTS:
        assert got[key].shape == want[key].shape, key
        assert torch.equal(torch.isfinite(got[key]), torch.isfinite(want[key])), key
        assert torch.equal(torch.isnan(got[key]), torch.isnan(want[key])), key
        for c in range(want[key].shape[1]):
            finite = torch.isfinite(want[key][:, c])
            if not finite.any():
                continue
            w, v = want[key][finite, c], got[key][finite, c]
            scale = w.abs().max().clamp(min=1e-30)
            assert ((v - w).abs() <= 1e-5 * w.abs() + 1e-6 * scale).all(), (
                key, c, (v - w).abs().max().item(), scale.item())


@pytest.mark.gpu
@pytest.mark.parametrize("name", POINTWISE)
def test_the_reference_is_the_compiled_steps_own_arithmetic(specs, name):
    """The reference the printed text is held to is today's compiled step's arithmetic, not a copy of it: its
    intermediates, drifts, noise strengths and amplitudes are those of the step's own sources evaluated on the same
    tensors, bit for bit; an intermediate whose value is a number, which keeps no line of the step's, is the float32 of
    the number the step writes into its readers."""
    spec = specs[name]
    compiled = spec.compiled
    states, params, drives = _points(spec, 4096, seed=1)
    want = _reference(spec, _channels(spec), states, params, drives)
    step = _compiled_step(compiled, states, params, drives)
    numbers = _folded(compiled)
    n = states.shape[0]
    for m, inter in enumerate(compiled.intermediate_names):
        value = step["intermediates"][m] if m in step["intermediates"] else float(numbers[sympy.Symbol(inter)])
        _assert_same_bits(want["intermediates"][:, m], _column(value, n), inter)
    for key in ("drift", "D", "g"):
        _assert_same_bits(want[key], step[key], key)


@pytest.mark.gpu
def test_a_number_intermediate_joining_a_run_of_numbers_is_folded_as_the_compiled_step_folds_it(specs):
    """Written into its readers, the synthetic model's z = pi joins the run of numbers beside it, in y's drift and in
    the channel run, x + z + 1: the compiled step folds 1 + pi in double and rounds it once, 4.1415925 + x, where the
    model's own closures, and compile_channel's, read z after the first tensor, (1 + x) + 3.1415927. The printed
    values are the step's bit for bit, and the closures differ from them there, so a change on either side is seen."""
    spec = specs["SYNTHETIC"]
    compiled = spec.compiled
    channels = _channels(spec)
    run = [name for name, _ in channels].index("run")
    assert f"  _ch[{run}] = (4.1415925f + x0);" in cuda_model.model_source(compiled, channels).splitlines()
    states, params, drives = _points(spec, 4096, seed=3)
    got = _evaluate(compiled, channels, states, params, drives, fmad=False)
    want = _reference(spec, channels, states, params, drives)
    args = _arguments(compiled, states, params, drives)
    for fn in compiled.intermediate_fns:
        args = args + (fn(args),)
    typed_drift = compiled.drift_fns[1](args) + drives[:, 1]
    typed_run = user_model.compile_channel(compiled, "run", "x + z + 1")(states.unsqueeze(-1), params)[:, 0]
    for printed, folded, typed, what in ((got["drift"][:, 1], want["drift"][:, 1], typed_drift, "the drift of y"),
                                         (got["channels"][:, run], want["channels"][:, run], typed_run, "the run")):
        _assert_same_bits(printed, folded, what)
        finite = torch.isfinite(folded) & torch.isfinite(typed)
        assert (typed[finite] != folded[finite]).any(), what


@pytest.mark.gpu
def test_a_noise_strength_that_is_a_number_is_doubled_in_double_as_the_compiled_step_doubles_it():
    """Today's compiled step doubles a noise strength that is a number as Python float arithmetic, in double, and
    rounds the product once where it meets a tensor, under either noise law. At D = 1e-40, below float32's smallest
    normal number, that gives g = 1.4142147e-20, where twice the strength's float32 would give 1.4142097e-20."""
    want = np.sqrt(np.float32(2e-40))
    assert want != np.sqrt(np.float32(2.0) * np.float32(1e-40))
    for variables in ([{"name": "x", "drift": "-x", "D": "1e-40"}],
                      [{"name": "x", "drift": "-x", "D": "1e-40"}, {"name": "y", "drift": "-y", "D": "x^2"}]):
        compiled = user_model.parse_user_model(variables=variables)
        assert compiled.state_dep_noise == (len(variables) == 2)
        n, nv = 4, len(variables)
        zeros = torch.zeros((n, nv), device=_CARD)
        step = user_model.build_compiled_step(compiled)
        for _ in range(3):                                   # past the profiling runs, onto the graph a run replays
            stepped = step(zeros, zeros, torch.ones_like(zeros), torch.zeros((n, 1), device=_CARD),
                           torch.ones((n, 1), device=_CARD))   # x + drift dt + g dW sqrt(dt): g, at x = 0 and dt = 0
        got = _evaluate(compiled, [("trace", "x")], zeros, torch.zeros((n, 0), device=_CARD), zeros, fmad=False)
        _assert_same_bits(got["g"][:, 0], stepped[:, 0], variables)
        assert got["g"][0, 0].item() == float(want)


_ONE_THREAD = """
extern "C" __global__ void prism_probe(const float* x, const float* f, const float* p, float* dx, float* g, float* dd,
                                       float* im, float* ch) {
  prism_eval(x, f, p, dx, g, dd, im);
  prism_channels(x, p, ch);
}
"""


def _elementwise(body: str) -> bytes:
    """The PTX of a kernel that computes ``body`` for one element ``i`` of ``x`` into ``y``."""
    source = ('extern "C" __global__ void k(float* y, const float* x) { const int i = threadIdx.x; '
              + body + " }")
    return nvrtc.compile_ptx(source, "k")


@pytest.mark.gpu
def test_no_double_precision_but_nvidias_trigonometry(specs):
    """Single precision only, as today's simulator computes on the card: a model's code holds no double-precision
    instruction but the three inside NVIDIA's own sin, cos and tan (a conversion from a 64-bit integer, a product by
    that routine's constant and a conversion to float32, on a branch taken only for an argument past about 105,000),
    once for each call; and the scan finds a slip, alone or beside a sine."""
    for name in POINTWISE:
        spec = specs[name]
        source = cuda_model.CARD_PRELUDE + cuda_model.model_source(spec.compiled, _channels(spec)) + _ONE_THREAD
        assert nvrtc.unexpected_double_precision(nvrtc.compile_ptx(source, "prism_probe")) == [], name
    sine = _elementwise("y[i] = sinf(x[i]);")
    assert len(nvrtc.double_precision_lines(sine)) == 3
    assert nvrtc.unexpected_double_precision(sine) == []
    slip = _elementwise("y[i] = x[i] * 0.1 + 1.0;")
    assert nvrtc.unexpected_double_precision(slip) != []
    both = _elementwise("y[i] = sinf(x[i]) + x[i] * 0.1;")
    found = nvrtc.unexpected_double_precision(both)
    assert found != [] and len(found) == len(nvrtc.double_precision_lines(both)) - 3


@pytest.mark.gpu
def test_a_compile_error_carries_nvrtcs_log():
    """A source the compiler cannot read raises CompileError, whose text and log hold the compiler's own report: the
    file and line, and the line itself with the bad token."""
    source = ('extern "C" __global__ void k(float* y) {\n'
              '  y[0] = 2.0f prism_stray_token;\n'
              '}\n')
    with pytest.raises(nvrtc.CompileError) as caught:
        nvrtc.compile_ptx(source, "broken")
    assert "prism_stray_token" in caught.value.log and "broken.cu(2)" in caught.value.log
    assert "prism_stray_token" in str(caught.value)


_ECHO = """
extern "C" __global__ void echo(unsigned int* word, int* whole, float* real, unsigned int u, int i, float r) {
  word[0] = u; whole[0] = i; real[0] = r;
}
"""


@pytest.mark.gpu
def test_each_kind_of_argument_reaches_the_kernel_as_given():
    """A tensor reaches a kernel as a pointer to its data, an int as a signed 32-bit word, a float as a float32 and
    nvrtc.U32 as an unsigned 32-bit word, its top bit included."""
    echo = nvrtc.load(nvrtc.compile_ptx(_ECHO, "echo"), "echo")
    word, whole = torch.zeros(1, dtype=torch.int32, device=_CARD), torch.zeros(1, dtype=torch.int32, device=_CARD)
    real = torch.zeros(1, dtype=torch.float32, device=_CARD)
    echo((1, 1, 1), (1, 1, 1), [word, whole, real, nvrtc.U32(0xFFFFFFFE), -7, 0.1])
    torch.cuda.synchronize()
    assert int(word.cpu().numpy().view(np.uint32)[0]) == 0xFFFFFFFE
    assert whole.item() == -7
    assert real.item() == float(np.float32(0.1))


@pytest.mark.gpu
def test_an_argument_a_kernel_cannot_take_is_refused_before_the_launch():
    """What a kernel would misread is refused before anything is launched: an int past 32 bits, which would be cut, a
    tensor away from the card or not contiguous, whose data the kernel would misread, an unsigned word out of range,
    and anything that is none of the four kinds."""
    echo = nvrtc.load(nvrtc.compile_ptx(_ECHO, "echo"), "echo")
    word, whole = torch.zeros(1, dtype=torch.int32, device=_CARD), torch.zeros(1, dtype=torch.int32, device=_CARD)
    real = torch.zeros(1, dtype=torch.float32, device=_CARD)
    strided = torch.zeros(4, dtype=torch.int32, device=_CARD)[::2]
    for args in ([word, whole, real, nvrtc.U32(1), 2 ** 31, 0.1],
                 [word.cpu(), whole, real, nvrtc.U32(1), 1, 0.1],
                 [strided, whole, real, nvrtc.U32(1), 1, 0.1]):
        with pytest.raises(ValueError):
            echo((1, 1, 1), (1, 1, 1), args)
    for bad in (-1, 2 ** 32):
        with pytest.raises(ValueError):
            nvrtc.U32(bad)
    for odd in (True, "1", None):
        with pytest.raises(TypeError):
            echo((1, 1, 1), (1, 1, 1), [word, whole, real, nvrtc.U32(1), odd, 0.1])
    torch.cuda.synchronize()
    assert word.item() == 0 and whole.item() == 0 and real.item() == 0.0


@pytest.mark.gpu
def test_a_kernel_is_loaded_and_launched_from_a_thread_that_has_run_nothing_on_the_card():
    """A run's worker builds its kernel in its own thread. A thread that has run nothing on the card holds no CUDA
    context, so the load and the launch make torch's own current for their work."""
    ptx = nvrtc.compile_ptx('extern "C" __global__ void fill(float* y, float v) { y[threadIdx.x] = v; }', "fill")
    out = torch.zeros(32, device=_CARD)
    failures = []

    def work():
        try:
            fill = nvrtc.load(ptx, "fill")
            fill((1, 1, 1), (32, 1, 1), [out, 2.5])
        except Exception as e:                                  # noqa: BLE001 -- carried back to the test's thread
            failures.append(e)

    worker = threading.Thread(target=work)
    worker.start()
    worker.join()
    assert failures == []
    torch.cuda.synchronize()
    assert torch.equal(out, torch.full((32,), 2.5, device=_CARD))
