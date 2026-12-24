"""What the suites of the fused simulator share: the C printer's (test_kernel_printer.py), the card's kernel's
(test_fused_kernel.py) and the processor's copy's (test_cpu_kernel.py).

The suites' hair bundle, registered from its file and taken out again (``typed_models``), the small test models
written under a folder of the suite's own beside it (``kernel_models``), and the synthetic model typed for the
printer's check alone; the points the printed expressions are checked at, on the card or the processor,
and the reference they are checked against, the plain stepping's evaluation (core/Models/stepping.py) of the forms the
kernel computes; the typed 3D model's parameters, starts, record clock and recording conditions; the card's short
integration of a model, on which a kernel's step is checked against the plain stepping; the drives checked against their exact forms, on either target, and those forms; and
Random123's published answers for Philox4x32-10, with the kernel the card draws them by.
"""
import contextlib
import json
import math
from pathlib import Path

import sympy
import torch

from core import drives, registry
from core.Models import stepping, user_model
from core.SBI import clock
from core.Solvers import fused
from tests._fixtures import SMALL_MODELS, small_models_registered

HAIR_BUNDLE = ("HAIRBUNDLEGATINGSPRING3D",)
# The small test models of one's own (tests/_fixtures.py), written for the suites alone: one with no parameter, one
# with two.
SMALL = SMALL_MODELS
TYPED_AND_SMALL = HAIR_BUNDLE + SMALL
POINTWISE = TYPED_AND_SMALL + ("SYNTHETIC",)
_TYPED = "HAIRBUNDLEGATINGSPRING3D"
_CARD = torch.device("cuda")
_OUTPUTS = ("intermediates", "drift", "D", "g", "channels")
# A tone on the typed 3D model's entry point, in the cell's units (pN, per ms, radians).
_TONE = {"amp": 2.0, "freq": 0.226, "phase": 0.3, "offset": 0.1}


class _Synthetic:
    """A model typed for the check alone, using what the hair bundle does not: every whitelisted function, every case of
    a power the printer tells apart (0.5, -0.5, -1, 1, 2, 3, -2, an exponent a hair from 2 and one a hair from 0.5, a
    general one, a symbol, a number base), runs of numbers at the front of a sum and of a product, a noise strength that
    goes negative and one that goes NaN, and two number intermediates: k1, read by a drift as a factor, where writing it
    in changes no rounding, and z, which joins a run of numbers once written in, read by a drift and by the channel run,
    where the kernel's forms and the model's own closures part."""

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


@contextlib.contextmanager
def typed_models():
    """The suites' hair bundle, registered from its file as the window and the command line register it, by name, and
    the synthetic model under "SYNTHETIC". The models this registered are taken out again when the block ends."""
    before = set(registry.user_model_names())
    registry.load_user_models()
    try:
        found = {name: registry.get(name) for name in HAIR_BUNDLE}
        assert all(spec is not None for spec in found.values()), registry.load_errors
        found["SYNTHETIC"] = _Synthetic()
        yield found
    finally:
        for name in set(registry.user_model_names()) - before:
            registry.unregister(name)



@contextlib.contextmanager
def kernel_models(root):
    """``typed_models``, and the small test models written under ``root`` and registered beside them, by name: each
    suite's ``specs`` fixture holds them for its module. The models this registered are taken out again when the block
    ends."""
    with typed_models() as found, small_models_registered(root) as small:
        yield {**found, **{name: registry.get(name) for name in small}}

# ── the printed expressions' points and reference ─────────────────────────────────────────────────────────────────────
def _box(spec) -> list[tuple[float, float]]:
    """The parameter box of a model, (lo, hi) for each parameter in the compiled order."""
    if isinstance(spec, _Synthetic):
        return spec.box
    params = json.loads(Path(spec.spec_path).read_text(encoding="utf-8")).get("params", {})
    out = []
    for name in spec.compiled.param_names:
        bound = params.get(name)
        # a version-4 model file holds a box, an older one a bare value: the small test model's box is its bounds
        # file's, 0 to 2
        out.append((float(bound["lo"]), float(bound["hi"])) if isinstance(bound, dict) else (0.0, 2.0))
    return out


def _points(spec, n: int, seed: int, device: torch.device = _CARD):
    """Random states, parameters and drives on ``device`` (the card unless named) in float32: the state in (-3, 10),
    each parameter uniform in its box, each drive in (-1, 1); the first four rows' states at the edges where sign and
    Abs turn, plus and minus zero and the smallest numbers either side. The same seed gives the same points on any
    device."""
    compiled = spec.compiled
    generator = torch.Generator().manual_seed(seed)
    states = -3.0 + 13.0 * torch.rand((n, len(compiled.var_names)), generator=generator, dtype=torch.float64)
    states[:4, :] = torch.tensor([0.0, -0.0, 1e-30, -1e-30], dtype=torch.float64).unsqueeze(1)
    box = _box(spec)
    u = torch.rand((n, len(box)), generator=generator, dtype=torch.float64)
    params = (torch.stack([lo + (hi - lo) * u[:, k] for k, (lo, hi) in enumerate(box)], dim=1) if box else
              torch.zeros((n, 0), dtype=torch.float64))
    drives = -1.0 + 2.0 * torch.rand((n, compiled.n_drive_channels), generator=generator, dtype=torch.float64)
    return tuple(t.to(device, torch.float32) for t in (states, params, drives))


def _channels(spec) -> list[tuple[str, str]]:
    """Each variable as a recorded channel, each intermediate, and the synthetic model's own channels."""
    compiled = spec.compiled
    return ([(f"v_{name}", name) for name in compiled.var_names]
            + [(f"i_{name}", name) for name in compiled.intermediate_names]
            + (spec.channels if isinstance(spec, _Synthetic) else []))


def _folded(compiled) -> dict:
    """Each intermediate whose value is a number, by symbol, as the kernel's printer and the plain stepping write it
    into its readers: one that reads nothing, or only intermediates that are numbers, is that number."""
    numbers: dict = {}
    for name, expr in zip(compiled.intermediate_names, compiled.intermediate_exprs):
        folded = expr.xreplace(numbers)
        if folded.is_number:
            numbers[sympy.Symbol(name)] = folded
    return numbers


def _arguments(compiled, states, params, drives) -> tuple:
    """The closures' flat arguments before the intermediates: each variable's column, each parameter's, and each entry
    point's drive, each made contiguous. On the processor, torch takes a power of a number exponent within float32's
    rounding of 2, 3 or -2, but not exactly it, by its base's layout: the product for a contiguous base, the rule the
    card applies whatever the layout and the printer follows, but the power of the double exponent for a strided one,
    which is not a number at a negative base."""
    columns = [states[:, j] for j in range(len(compiled.var_names))] + list(params.unbind(1))
    columns += list(drives.unbind(1)) if compiled.entry_points else []
    return tuple(column.contiguous() for column in columns)


def _column(value, n: int, device: torch.device = _CARD) -> torch.Tensor:
    """A closure's value as a column of ``n`` float32s on ``device``: a number rounded once to float32, as torch rounds
    it."""
    return value if torch.is_tensor(value) else torch.full((n,), float(value), device=device)


def _reference(spec, channels, states, params, drives) -> dict:
    """The reference: the plain stepping's evaluation (``stepping.evaluate``) of the forms the fused simulator computes,
    on float32 tensors on the states' device, the card or the processor, and each channel compiled in the same forms.
    Each number intermediate is written into its readers; a model without entry points adds its drive after each drift,
    and a model with entry points anchors a drift that is a number with + 0; each noise strength is as typed, and its
    amplitude takes the noise law, 2 D + 0, a strength that is a number doubled as Python float arithmetic, in double;
    each channel is written as the drifts are."""
    compiled = spec.compiled
    n, device = states.shape[0], states.device
    evaluated = stepping.evaluate(compiled, states, params, drives)
    numbers = _folded(compiled)
    layout = compiled.var_names + compiled.param_names + compiled.entry_names + compiled.intermediate_names
    args = (_arguments(compiled, states, params, drives)
            + tuple(column.contiguous() for column in evaluated.intermediates.unbind(1)))
    local = {name: sympy.Symbol(name) for name in compiled.var_names + compiled.param_names
             + compiled.intermediate_names}
    local.update({name: cls for name, (cls, _, _) in user_model._FUNCS.items()})
    local.update(user_model._CONSTANTS)
    chans = [_column(user_model.compile_expression(user_model._parse_one(text, name, local).xreplace(numbers), layout,
                                                   "the reference")(args), n, device) for name, text in channels]
    return {"intermediates": evaluated.intermediates, "drift": evaluated.drift, "D": evaluated.strength,
            "g": evaluated.amplitude, "channels": torch.stack(chans, dim=1)}


# ── the typed 3D model's recordings ───────────────────────────────────────────────────────────────────────────────────
def _values(spec) -> list[float]:
    """The model file's parameter values, in the compiled order (a version-4 file holds each as a box with its value)."""
    params = json.loads(Path(spec.spec_path).read_text(encoding="utf-8")).get("params", {})
    return [float(params[name]["value"]) if isinstance(params[name], dict) else float(params[name])
            for name in spec.compiled.param_names]


def _params(spec, rows: int, device: torch.device = _CARD) -> torch.Tensor:
    """``rows`` rows of the model file's parameter values, float32 on ``device``, the card unless named."""
    values = torch.tensor(_values(spec), dtype=torch.float32, device=device)
    return values.reshape(1, -1).repeat(rows, 1)


def _starts(rows: int, recordings: int, row0: int = 0, device: torch.device = _CARD) -> torch.Tensor:
    """The typed 3D model's starts, one per recording, on ``device``, the card unless named: the entrained cell's
    (x = -0.11, xa = -1.32, c = 0.5), with x moved by 0.001 for each global row, so that every row starts apart and the
    recordings of a row together."""
    g = torch.arange(row0, row0 + rows, dtype=torch.float32, device=device).repeat_interleave(recordings)
    return torch.stack([-0.11 + 0.001 * g, torch.full_like(g, -1.32), torch.full_like(g, 0.5)], dim=1)


def _clock(n_points: int = 64) -> clock.FrameClock:
    """A record clock of 1 ms frames at a time scale of 3.73 ms: a settling of 40 steps of 0.025, then 11 steps a
    frame."""
    return clock.frame_clock(1.0, 3.73, n_points, 0.025, 40)


def _assert_same(got: fused.Result, want: fused.Result) -> None:
    """Two results bit for bit: the channels, the drive at the frames and the final states."""
    for name in ("channels", "drive", "final"):
        assert torch.equal(getattr(got, name), getattr(want, name)), name


def _conditions() -> list:
    """Three recording slots: spontaneous; one tone; and a tone, a decaying exponential and a step on one entry point."""
    return [None,
            [drives.Component("F", "sin", dict(_TONE))],
            [drives.Component("F", "sin", {"amp": 1.5, "freq": 0.0731, "phase": 2.0, "offset": -0.2}),
             drives.Component("F", "exponential", {"amp": 3.0, "onset": 25.0, "tau": 9.0}, -1.0),
             drives.Component("F", "step", {"amp": 0.7, "onset": 40.0})]]


def _shared_normals_case(spec, driven: bool, rows: int = 512):
    """The geometry the step is checked on: ``rows`` rows, a settling of 100 steps of 0.025 and then 51 frames 4 steps
    apart (300 fine steps), at a recorded step for each row between 0.015 and 0.02 (its time scale the frame's 0.25 ms
    over its four steps); the starts drawn for each row, and for SPRINGTEST2 its two parameters, within its box; unit normals
    for every step; and, ``driven``, two tones and a decaying exponential on the entry point, each row at its own
    scale. Returns the clock, the parameters, the starts, the normals and the drive's pack (None, spontaneous)."""
    compiled = spec.compiled
    generator = torch.Generator(device=_CARD).manual_seed(7)
    step = torch.linspace(0.015, 0.02, rows, dtype=torch.float64)
    clk = clock.FrameClock(stride=4, step=step, t_scale=0.0625 / step, n_transient=100, transient_step=0.025,
                           n_points=51, dt_exp=0.25)
    n_vars = len(compiled.var_names)
    if spec.name == "SPRINGTEST2":
        params = 0.5 + 1.5 * torch.rand((rows, 2), generator=generator, device=_CARD)
    else:
        params = _params(spec, rows)
    if spec.name == _TYPED:
        low = torch.tensor([-1.0, -2.0, 0.0], device=_CARD)
        starts = low + torch.rand((rows, 3), generator=generator, device=_CARD) * torch.tensor([2.0, 2.0, 1.0],
                                                                                                 device=_CARD)
    else:
        starts = -1.0 + 2.0 * torch.rand((rows, n_vars), generator=generator, device=_CARD)
    n_steps = clk.n_transient + clk.stride * (clk.n_points - 1)
    normals = torch.randn((n_steps, rows, n_vars), generator=generator, device=_CARD)
    pack = None
    if driven:
        phases = torch.linspace(0.0, 6.0, rows, dtype=torch.float64)
        components = [drives.Component("F", "sin", dict(_TONE, phase=phases)),
                      drives.Component("F", "triangular", {"amp": 0.8, "freq": 0.05, "phase": 1.0, "offset": 0.0}),
                      drives.Component("F", "exponential", {"amp": 1.0, "onset": 3.0, "tau": 4.0}, -1.0)]
        scales = torch.linspace(8.0, 12.0, rows, device=_CARD).unsqueeze(1)
        pack = fused.pack_drive(compiled, [components], scales, clk, rows, 1)
    return clk, params, starts, normals, pack


# ── the drive against its exact forms ────────────────────────────────────────────────────────────────────────────────
# A long recording's four components, one a recording slot, each at the force scale _LONG_SCALE, in the cell's units: a
# tone at 226 Hz and a triangle, each with an offset; a step whose onset is 1.2345 s; a decaying exponential from 2 s
# with a time constant of 0.7 s.
_AMP, _LONG_SCALE = 2.0, 4.0
_LONG_TONE = {"amp": _AMP, "freq": 0.226, "phase": 1.0, "offset": 0.5}
_LONG_TRIANGLE = {"amp": _AMP, "freq": 0.0731, "phase": 2.5, "offset": -0.3}
_LONG_STEP = {"amp": _AMP, "onset": 1234.5}
_LONG_DECAY = {"amp": _AMP, "onset": 2000.0, "tau": 700.0}
# The per-row clock's three components, each row at a scale of its own: a tone with a phase for each row and an offset,
# a step and a decaying exponential whose onsets fall inside both rows' settlings.
_ROWS_TONE = {"amp": _AMP, "freq": 0.226, "offset": 0.5}
_ROWS_PHASES = (1.0, 2.5)
_ROWS_STEP = {"amp": _AMP, "onset": -123.4567}
_ROWS_DECAY = {"amp": _AMP, "onset": -234.5678, "tau": 500.0}
_ROWS_SCALES = (4.0, 7.0)


def _long_drive(compiled, device: torch.device) -> tuple[clock.FrameClock, torch.Tensor]:
    """A recording of 60 s at a time scale of 3.55 ms, the training draws' at the 99th percentile of their fine steps
    (12 fine steps a 1 ms frame, after a settling of 4,000 steps of 0.025), and its packed drive on ``device``: one row
    of four recordings, each driven by one of the long recording's four components."""
    clk = clock.FrameClock(stride=12, step=(1.0 / 3.55) / 12, t_scale=3.55, n_transient=4000, transient_step=0.025,
                           n_points=60_000, dt_exp=1.0)
    conditions = [[drives.Component("F", "sin", _LONG_TONE)], [drives.Component("F", "triangular", _LONG_TRIANGLE)],
                  [drives.Component("F", "step", _LONG_STEP)],
                  [drives.Component("F", "exponential", _LONG_DECAY, -1.0)]]
    return clk, fused.pack_drive(compiled, conditions, torch.full((1, 1), _LONG_SCALE, device=device), clk, 1, 4)


def _check_long_drive(drive: torch.Tensor, clk: clock.FrameClock) -> None:
    """``drive``, the drive a kernel computes from ``_long_drive``'s pack at every fine point of its clock, (recordings,
    entry points, points), against each component's exact form in double precision on the clock's double-precision
    times: every fine point within 2e-6 of the amplitude over the scale, and the step switched on at the first fine
    point at or after its onset. And today's tone, built in single precision on the clock's single-precision times
    (``drives.carrier``), is the same tone less exactly: off its exact form by more than that bound, and by less than
    2 % of its amplitude."""
    got = drive[:, 0].double().cpu()
    t = clk.drive_times(torch.float64)[:got.shape[1]]

    def angle(settings):
        return 2 * math.pi * settings["freq"] * t + settings["phase"]

    exact = torch.stack([
        _AMP * torch.sin(angle(_LONG_TONE)) + _LONG_TONE["offset"],
        _AMP * (2 / math.pi) * torch.asin(torch.sin(angle(_LONG_TRIANGLE))) + _LONG_TRIANGLE["offset"],
        _AMP * (t >= _LONG_STEP["onset"]).double(),
        torch.where(t >= _LONG_DECAY["onset"], _AMP * torch.exp(-(t - _LONG_DECAY["onset"]) / _LONG_DECAY["tau"]),
                    0.0)]) / _LONG_SCALE
    error = (got - exact).abs().max(dim=1).values
    assert (error <= 2e-6 * _AMP / _LONG_SCALE).all(), error.tolist()
    first = int(torch.nonzero(t >= _LONG_STEP["onset"])[0, 0])
    assert int(torch.nonzero(got[2])[0, 0]) == first and bool((got[2, first:] == _AMP / _LONG_SCALE).all())
    today = drives.carrier("sin", _LONG_TONE, clk.drive_times(torch.float32))[0, :got.shape[1]].double() / _LONG_SCALE
    assert 2e-6 * _AMP / _LONG_SCALE < float((today - exact[0]).abs().max()) < 0.02 * _AMP / _LONG_SCALE


def _rows_drive(compiled, device: torch.device) -> tuple[clock.FrameClock, torch.Tensor]:
    """A clock of one stride with a step and a time scale for each row, as the set simulation call hands the drive's
    packer one for the recordings of one stride: two rows at 3.55 and 12 ms sharing one stride, 12 (the stride the
    shorter time scale's frame needs), and a settling of 4,000 steps, each at its own time scale, so that the
    settling spans 0.355 s before the first frame in one row and 1.2 s in the other; and the packed drive on ``device``
    of three recordings a row, each driven by one of the per-row clock's three components, each row at its scale."""
    scales = torch.tensor([3.55, 12.0], dtype=torch.float64)
    clk = clock.FrameClock(stride=12, step=(1.0 / scales) / 12, t_scale=scales, n_transient=4000, transient_step=0.025,
                           n_points=6000, dt_exp=1.0)
    assert clk.per_row and clk.stride == 12
    tone = dict(_ROWS_TONE, phase=torch.tensor(_ROWS_PHASES, dtype=torch.float64))
    conditions = [[drives.Component("F", "sin", tone)], [drives.Component("F", "step", _ROWS_STEP)],
                  [drives.Component("F", "exponential", _ROWS_DECAY, -1.0)]]
    scales = torch.tensor([[scale] for scale in _ROWS_SCALES], device=device)
    return clk, fused.pack_drive(compiled, conditions, scales, clk, 2, 3)


def _check_rows_drive(drive: torch.Tensor, clk: clock.FrameClock) -> None:
    """``drive``, the drive a kernel computes from ``_rows_drive``'s pack at every fine point of its clock, (recordings,
    entry points, points), against each component's exact form on the clock's double-precision times, row by row: both
    onsets inside each row's settling, every fine point within 2e-6 of the amplitude over the row's scale, and the step
    switched on at each row's first fine point at or after its onset."""
    got = drive[:, 0].double().cpu().reshape(2, 3, -1)
    t = clk.drive_times(torch.float64)[:, :got.shape[-1]]
    for row in range(2):
        assert t[row, 0] < _ROWS_DECAY["onset"] < _ROWS_STEP["onset"] < 0.0, row  # both onsets inside the settling
    scale = torch.tensor(_ROWS_SCALES, dtype=torch.float64).reshape(2, 1, 1)
    phases = torch.tensor(_ROWS_PHASES, dtype=torch.float64).unsqueeze(1)
    exact = torch.stack([
        _AMP * torch.sin(2 * math.pi * _ROWS_TONE["freq"] * t + phases) + _ROWS_TONE["offset"],
        _AMP * (t >= _ROWS_STEP["onset"]).double(),
        torch.where(t >= _ROWS_DECAY["onset"], _AMP * torch.exp(-(t - _ROWS_DECAY["onset"]) / _ROWS_DECAY["tau"]),
                    0.0)], dim=1) / scale
    error = (got - exact).abs().amax(dim=-1)
    assert (error <= 2e-6 * _AMP / scale[:, :, 0]).all(), error.tolist()
    for row in range(2):
        first = int(torch.nonzero(t[row] >= _ROWS_STEP["onset"])[0, 0])
        assert int(torch.nonzero(got[row, 1])[0, 0]) == first and bool((got[row, 1, first:] != 0).all()), row


# ── the random numbers ────────────────────────────────────────────────────────────────────────────────────────────────
_KNOWN_ANSWERS = [((0, 0, 0, 0), (0, 0), (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8)),
                  ((0xFFFFFFFF,) * 4, (0xFFFFFFFF,) * 2, (0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd)),
                  ((0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344), (0xa4093822, 0x299f31d0),
                   (0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1))]

_PHILOX = r"""
extern "C" __global__ void known_answers(const unsigned int* in, unsigned int* out) {
  const int i = threadIdx.x;
  prism_u4 c;
  prism_u4 r;
  c.x = in[6 * i]; c.y = in[6 * i + 1]; c.z = in[6 * i + 2]; c.w = in[6 * i + 3];
  r = prism_philox(c, in[6 * i + 4], in[6 * i + 5]);
  out[4 * i] = r.x; out[4 * i + 1] = r.y; out[4 * i + 2] = r.z; out[4 * i + 3] = r.w;
}
"""
