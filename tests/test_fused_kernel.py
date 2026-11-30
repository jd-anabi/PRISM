"""The fused simulation kernel on the card: each recording of a typed model simulated by one thread, the record clock,
the noise and the drive inside the kernel, and only the frames written.

THE STEP. On unit normals the kernel reads from a buffer, each shipped typed model's kernel steps as today's compiled
step does when that step is handed the same normals and the same drive: the plain step to the bit, the corrected step
within a single-precision tolerance, over a settling and then frames, spontaneous and, for a model with an entry point,
driven.

THE RANDOM NUMBERS. Philox4x32-10 gives Random123's published answers; two calls draw different noise, and so do the
recordings of one row; a key drawn again after torch's processor generator is restored, or made from a seed, reproduces
a call bit for bit; a batch its caller splits by rows into calls at their global places equals the batch run whole; and
a row run alone at its place equals that row of the batch.

MEMORY. A call is held whole: one over the memory budget is refused by an out-of-memory error before anything is
allocated, and an allocation that fails is noted in the planner's learned cap.

THE DRIVE. Each kind of component follows its exact form over a long recording, where today's single-precision tone
drifts, and on a clock of a time scale for each row with onsets inside the settling; an offset with no amplitude still
drives the model; and the drive written at the frames is the one the model was driven by.

AND: a recording past the fine-step guard is refused before anything is launched; a recording that blows up spoils its
own frames alone; the measurement noise is a stream of its own; a kernel carries no double precision but NVIDIA's own
trigonometry; and what the kernel would misread is refused before the launch.

Every test runs on the card. Nothing here writes a file: the shipped models are registered in memory and taken out again.
"""
import functools
import json
import math
import re
from pathlib import Path

import pytest
import torch

from core import config, drives, registry
from core.Models import user_model
from core.refusals import Refusal
from core.SBI import clock, pipeline
from core.Solvers import fused, nvrtc, sdeint

pytestmark = pytest.mark.gpu

SHIPPED = ("HAIRBUNDLEGATINGSPRING3D", "SHM", "SHM2")
_TYPED = "HAIRBUNDLEGATINGSPRING3D"
_CARD = torch.device("cuda")
# A tone on the typed 3D model's entry point, in the cell's units (pN, per ms, radians).
_TONE = {"amp": 2.0, "freq": 0.226, "phase": 0.3, "offset": 0.1}


@pytest.fixture(scope="module")
def specs():
    """The shipped typed models, registered from their files as the window and the command line register them, which
    builds today's compiled steps. The models this registered are taken out again when the module ends."""
    before = set(registry.user_model_names())
    registry.load_user_models()
    try:
        found = {name: registry.get(name) for name in SHIPPED}
        assert all(spec is not None for spec in found.values()), registry.load_errors
        yield found
    finally:
        for name in set(registry.user_model_names()) - before:
            registry.unregister(name)


@pytest.fixture(scope="module")
def typed(specs):
    """The typed 3D model and its kernel recording x, on the corrected step the model takes, its normals drawn."""
    spec = specs[_TYPED]
    return spec, fused.build(spec.compiled, [("x", "x")], corrected=True)


def _values(spec) -> list[float]:
    """The model file's parameter values, in the compiled order (a version-4 file holds each as a box with its value)."""
    params = json.loads(Path(spec.spec_path).read_text(encoding="utf-8")).get("params", {})
    return [float(params[name]["value"]) if isinstance(params[name], dict) else float(params[name])
            for name in spec.compiled.param_names]


def _params(spec, rows: int) -> torch.Tensor:
    """``rows`` rows of the model file's parameter values, float32 on the card."""
    values = torch.tensor(_values(spec), dtype=torch.float32, device=_CARD)
    return values.reshape(1, -1).repeat(rows, 1)


def _starts(rows: int, recordings: int, row0: int = 0) -> torch.Tensor:
    """The typed 3D model's starts, one per recording: the entrained cell's (x = -0.11, xa = -1.32, c = 0.5), with x
    moved by 0.001 for each global row, so that every row starts apart and the recordings of a row together."""
    g = torch.arange(row0, row0 + rows, dtype=torch.float32, device=_CARD).repeat_interleave(recordings)
    return torch.stack([-0.11 + 0.001 * g, torch.full_like(g, -1.32), torch.full_like(g, 0.5)], dim=1)


def _clock(n_points: int = 64) -> clock.FrameClock:
    """A record clock of 1 ms frames at a time scale of 3.73 ms: a settling of 40 steps of 0.025, then 11 steps a
    frame."""
    return clock.frame_clock(1.0, 3.73, n_points, 0.025, 40, config.CHUNK_LEN)


def _simulate(kernel, spec, rows: int, recordings: int, *, key, row0: int = 0, drive=None, clk=None, noise=None,
              noise_key=(0, 0)) -> fused.Result:
    """``kernel`` over ``rows`` rows of the typed 3D model at its file's values and the starts ``_starts`` gives, each
    channel at a scale of 1 and an offset of 0, with the measurement noise ``noise`` (none when None)."""
    clk = _clock() if clk is None else clk
    channels = kernel.n_channels
    return fused.simulate(kernel, params=_params(spec, rows), inits=_starts(rows, recordings, row0), clk=clk,
                          recordings_per_row=recordings, drive=drive,
                          channel_scale=torch.ones((rows, channels), device=_CARD),
                          channel_offset=torch.zeros((rows, channels), device=_CARD),
                          measurement_noise=torch.zeros(channels, device=_CARD) if noise is None else noise,
                          key=key, noise_key=noise_key, row0=row0)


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


# The kernel's drive function run alone, at every fine point of a run, for each recording of a packed drive: the device
# function the simulation kernel calls at each step, so that a check can hand today's compiled step the same drive.
_DRIVE_PROBE = r"""
extern "C" __global__ void drive_probe(const float* settings, float* out, int count, int entries, int width, int first,
                                       int points) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int nk = (width - 1) / PRISM_DW;
  float f[16];
  int j, e;
  if (t >= count) return;
  for (j = 0; j < points; ++j) {
    prism_drive(first + j, settings + (long long)t * entries * width, entries, nk, f);
    for (e = 0; e < entries; ++e) out[((long long)t * entries + e) * points + j] = f[e];
  }
}
"""


@functools.cache
def _probe_kernel() -> nvrtc.Function:
    source = fused.CARD_PRELUDE + fused.DRIVE_SOURCE + _DRIVE_PROBE
    return nvrtc.load(nvrtc.compile_ptx(source, "drive_probe"), "drive_probe")


def _probe(pack: torch.Tensor, clk: clock.FrameClock) -> torch.Tensor:
    """The drive the kernel computes from ``pack`` at every fine point of ``clk``'s run, from the settling's first to
    the last frame's, ``(recordings, entries, points)``."""
    count, entries, width = pack.shape
    points = clk.n_transient + clk.stride * (clk.n_points - 1) + 1
    out = torch.empty((count, entries, points), dtype=torch.float32, device=_CARD)
    _probe_kernel()(((count + 127) // 128, 1, 1), (128, 1, 1),
                    [pack.contiguous(), out, count, entries, width, -clk.n_transient, points])
    torch.cuda.synchronize()
    return out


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


def test_philox_gives_random123s_known_answers():
    """Philox4x32-10, as the kernel draws its words, at Random123's three published (counter, key, result) vectors."""
    kernel = nvrtc.load(nvrtc.compile_ptx(fused.CARD_PRELUDE + fused.RANDOM_SOURCE + _PHILOX, "known_answers"),
                        "known_answers")
    words = [w for counter, key, _ in _KNOWN_ANSWERS for w in (*counter, *key)]
    signed = [w - 2 ** 32 if w >= 2 ** 31 else w for w in words]
    given = torch.tensor(signed, dtype=torch.int32, device=_CARD)
    out = torch.zeros(4 * len(_KNOWN_ANSWERS), dtype=torch.int32, device=_CARD)
    kernel((1, 1, 1), (len(_KNOWN_ANSWERS), 1, 1), [given, out])
    torch.cuda.synchronize()
    got = [w % 2 ** 32 for w in out.tolist()]
    assert [tuple(got[4 * k:4 * k + 4]) for k in range(len(_KNOWN_ANSWERS))] == [want for _, _, want in _KNOWN_ANSWERS]


def test_two_calls_draw_different_noise(typed):
    """Each call draws its own key, so two calls of the same rows from the same starts differ at every frame."""
    spec, kernel = typed
    a = _simulate(kernel, spec, 256, 2, key=fused.draw_key())
    b = _simulate(kernel, spec, 256, 2, key=fused.draw_key())
    assert torch.isfinite(a.channels).all() and torch.isfinite(b.channels).all()
    assert (a.channels != b.channels).float().mean() > 0.99
    assert not torch.equal(a.final, b.final)


def test_the_recordings_of_one_row_draw_different_noise(typed):
    """Two recordings of one row share its parameters and its start, so only their place in the batch tells their
    noise apart: they differ at every frame, the first included, after the settling's noise has acted."""
    spec, kernel = typed
    result = _simulate(kernel, spec, 256, 2, key=fused.key_from_seed(1))
    assert torch.equal(_starts(256, 2)[0::2], _starts(256, 2)[1::2])
    assert (result.channels[0::2] != result.channels[1::2]).float().mean() > 0.99


def test_restoring_the_generator_reproduces_a_call_bit_for_bit(typed):
    """A call's key comes from torch's processor generator: restoring that generator's state and drawing again
    reproduces the call bit for bit, the card's own generator untouched between the two."""
    spec, kernel = typed
    state = torch.get_rng_state()
    first = _simulate(kernel, spec, 256, 2, key=fused.draw_key())
    torch.set_rng_state(state)
    again = _simulate(kernel, spec, 256, 2, key=fused.draw_key())
    _assert_same(again, first)


def test_a_seed_reproduces_a_call_bit_for_bit(typed):
    """A key made from a seed reproduces a call bit for bit, another seed gives other noise, and making a key from a
    seed draws nothing from torch's processor generator."""
    spec, kernel = typed
    state = torch.get_rng_state()
    seven = fused.key_from_seed(7)
    assert torch.equal(torch.get_rng_state(), state)
    assert fused.key_from_seed(7) == seven and fused.key_from_seed(8) != seven
    first = _simulate(kernel, spec, 256, 2, key=seven)
    _assert_same(_simulate(kernel, spec, 256, 2, key=fused.key_from_seed(7)), first)
    other = _simulate(kernel, spec, 256, 2, key=fused.key_from_seed(8))
    assert (other.channels != first.channels).float().mean() > 0.99


def test_a_split_batch_equals_the_whole(typed, monkeypatch):
    """A call is held whole, so a batch over the memory budget (forced below it here through the planner's learned
    cap) is refused as one call, and its caller splits it: calls of as many rows as fit (``rows_that_fit``), each at
    its rows' global place (``row0``), whole rows each, never a row's recordings apart. Since a recording's noise
    depends only on the key, its global index and the step, the calls equal the batch run whole, bit for bit, driven
    recordings included."""
    spec, kernel = typed
    rows, recordings, clk = 600, 3, _clock()
    key = fused.key_from_seed(5)
    scales = torch.full((rows, 1), 10.0, device=_CARD)

    def call(first: int, count: int) -> fused.Result:
        pack = fused.pack_drive(spec.compiled, _conditions(), scales[first:first + count], clk, count, recordings)
        return _simulate(kernel, spec, count, recordings, key=key, row0=first, drive=pack, clk=clk)

    whole = call(0, rows)
    sizes = (kernel.n_channels, kernel.n_entries, clk.n_points, kernel.n_vars)
    monkeypatch.setattr(pipeline, "_BUDGET_CAP_ELEMENTS", fused.peak_elements(250, recordings, *sizes))
    fit = fused.rows_that_fit(rows, recordings, *sizes, _CARD)
    assert fit == 250
    with pytest.raises(torch.OutOfMemoryError):
        call(0, rows)
    parts = [call(first, min(fit, rows - first)) for first in range(0, rows, fit)]
    assert [part.final.shape[0] for part in parts] == [250 * recordings, 250 * recordings, 100 * recordings]
    for name in ("channels", "drive", "final"):
        assert torch.equal(torch.cat([getattr(part, name) for part in parts]), getattr(whole, name)), name


def test_a_row_run_alone_at_its_place_equals_that_row(typed):
    """A row run alone, given its global place (row0), draws what it drew in the batch: its recordings, driven and not,
    equal that row's recordings of the batch bit for bit."""
    spec, kernel = typed
    rows, recordings, k, clk = 64, 3, 37, _clock()
    key = fused.key_from_seed(9)
    scales = torch.full((rows, 1), 10.0, device=_CARD)
    whole = _simulate(kernel, spec, rows, recordings, key=key, clk=clk,
                      drive=fused.pack_drive(spec.compiled, _conditions(), scales, clk, rows, recordings))
    alone = _simulate(kernel, spec, 1, recordings, key=key, row0=k, clk=clk,
                      drive=fused.pack_drive(spec.compiled, _conditions(), scales[k:k + 1], clk, 1, recordings))
    for name in ("channels", "drive", "final"):
        assert torch.equal(getattr(alone, name), getattr(whole, name)[k * recordings:(k + 1) * recordings]), name


class _Launched(Exception):
    """A launch that a test forbids was reached."""


def _no_launch(self, grid, block, args):
    """In place of a kernel's launch, for a test that forbids one."""
    raise _Launched(self.name)


def test_a_call_over_the_memory_budget_is_refused_before_anything_is_allocated(typed, monkeypatch):
    """A call whose outputs would pass the memory budget today's planner plans against (forced below the call here,
    through the learned cap) raises an out-of-memory error today's halving recognises, naming the rows asked for and
    the rows that fit, before anything is allocated or launched; it notes nothing in the learned cap, which only an
    allocation that fails feeds."""
    spec, kernel = typed
    rows, recordings, clk = 64, 2, _clock()
    sizes = (kernel.n_channels, kernel.n_entries, clk.n_points, kernel.n_vars)
    cap = fused.peak_elements(40, recordings, *sizes)
    monkeypatch.setattr(pipeline, "_BUDGET_CAP_ELEMENTS", cap)
    monkeypatch.setattr(pipeline, "_budget_clean_runs", pipeline._budget_clean_runs)
    monkeypatch.setattr(nvrtc.Function, "__call__", _no_launch)
    assert fused.rows_that_fit(rows, recordings, *sizes, _CARD) == 40
    given = dict(params=_params(spec, rows), inits=_starts(rows, recordings), clk=clk, recordings_per_row=recordings,
                 drive=None, channel_scale=torch.ones((rows, 1), device=_CARD),
                 channel_offset=torch.zeros((rows, 1), device=_CARD), measurement_noise=torch.zeros(1, device=_CARD),
                 key=(1, 2), noise_key=(3, 4))
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated(_CARD)
    with pytest.raises(RuntimeError) as caught:
        fused.simulate(kernel, **given)
    assert pipeline._is_oom(caught.value)
    assert re.search(r"\b64 rows\b", str(caught.value)) and re.search(r"\b40 rows\b", str(caught.value))
    assert torch.cuda.memory_allocated(_CARD) == held
    assert pipeline._BUDGET_CAP_ELEMENTS == cap


def test_an_out_of_memory_at_the_allocation_is_noted_in_the_learned_cap(typed, monkeypatch):
    """Where the free memory was read too high, as on a card that drives a desktop, a call within the budget can still
    fail to allocate its outputs: that out-of-memory is noted in the planner's learned cap, the call's own elements the
    ones that failed, so that the next plan is lower, and raised for the caller to halve; nothing is launched."""
    spec, kernel = typed
    rows, recordings, clk = 64, 2, _clock()
    sizes = (kernel.n_channels, kernel.n_entries, clk.n_points, kernel.n_vars)
    monkeypatch.setattr(pipeline, "_BUDGET_CAP_ELEMENTS", None)
    monkeypatch.setattr(pipeline, "_budget_clean_runs", pipeline._budget_clean_runs)
    monkeypatch.setattr(nvrtc.Function, "__call__", _no_launch)
    allocate = torch.empty

    def short_of_memory(*args, **kwargs):
        if torch.device(kwargs.get("device", "cpu")).type == "cuda":
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return allocate(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", short_of_memory)
    with pytest.raises(torch.OutOfMemoryError):
        _simulate(kernel, spec, rows, recordings, key=(1, 2), clk=clk)
    failed = fused.peak_elements(rows, recordings, *sizes)
    assert pipeline._BUDGET_CAP_ELEMENTS == int(failed * pipeline._BUDGET_OOM_BACKOFF)


# ── the step, against today's compiled step ───────────────────────────────────────────────────────────────────────────
_STEPPED = [(_TYPED, False), (_TYPED, True), ("SHM", False), ("SHM2", False)]


def _shared_normals_case(spec, driven: bool, rows: int = 512):
    """The geometry the step is checked on: ``rows`` rows, a settling of 100 steps of 0.025 and then 51 frames 4 steps
    apart (300 fine steps), at a recorded step for each row between 0.015 and 0.02 (its time scale the frame's 0.25 ms
    over its four steps); the starts drawn for each row, and for SHM2 its two parameters, within its box; unit normals
    for every step; and, ``driven``, two tones and a decaying exponential on the entry point, each row at its own
    scale. Returns the clock, the parameters, the starts, the normals and the drive's pack (None, spontaneous)."""
    compiled = spec.compiled
    generator = torch.Generator(device=_CARD).manual_seed(7)
    step = torch.linspace(0.015, 0.02, rows, dtype=torch.float64)
    clk = clock.FrameClock(stride=4, step=step, t_scale=0.0625 / step, n_transient=100, transient_step=0.025,
                           n_points=51, dt_exp=0.25, chunk_len=config.CHUNK_LEN)
    n_vars = len(compiled.var_names)
    if spec.name == "SHM2":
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


def _todays_frames(step_fn, corrected: bool, clk, params, starts, normals, force):
    """Today's compiled step looped over ``clk``'s run on the given normals and drive, ``force`` (rows, drive channels,
    fine points): the step tensors as today's solver makes them, the step called twice on throwaway inputs first (the
    executor profiles a scripted function's first runs before it fuses it). Returns the states at the frames, (rows,
    variables, frames), and the final state."""
    rows = starts.shape[0]
    dt_settling = sdeint.step_tensors(clk.transient_step, rows, torch.float32, _CARD)
    dt_recorded = sdeint.step_tensors(clk.step, rows, torch.float32, _CARD)
    columns = params.unbind(1)
    n_steps = clk.n_transient + clk.stride * (clk.n_points - 1)

    def one(x, j):
        dt, sqrt_dt = dt_settling if j < clk.n_transient else dt_recorded
        if corrected:
            return step_fn(x, force[:, :, j], force[:, :, j + 1], normals[j], *columns, dt, sqrt_dt)
        return step_fn(x, force[:, :, j], normals[j], *columns, dt, sqrt_dt)

    with torch.no_grad():
        one(starts, 0)
        one(starts, clk.n_transient)
        frames, x = [], starts
        for j in range(n_steps + 1):
            if j >= clk.n_transient and (j - clk.n_transient) % clk.stride == 0:
                frames.append(x)
            if j < n_steps:
                x = one(x, j)
    return torch.stack(frames, dim=-1), x


def _on_shared_normals(spec, driven: bool, corrected: bool):
    """The kernel, reading the unit normals from a buffer, and today's compiled step, handed the same normals and the
    kernel's own drive, over the same run: (the kernel's result, today's frames, today's final state)."""
    compiled = spec.compiled
    clk, params, starts, normals, pack = _shared_normals_case(spec, driven)
    rows, n_steps = starts.shape[0], normals.shape[0]
    channels = [(f"v_{name}", name) for name in compiled.var_names]
    kernel = fused.build(compiled, channels, corrected=corrected, normals_from_buffer=True)
    result = fused.simulate(kernel, params=params, inits=starts, clk=clk, recordings_per_row=1, drive=pack,
                            channel_scale=torch.ones((rows, len(channels)), device=_CARD),
                            channel_offset=torch.zeros((rows, len(channels)), device=_CARD),
                            measurement_noise=torch.zeros(len(channels), device=_CARD), key=(0, 0), noise_key=(0, 0),
                            normals=normals)
    force = (_probe(pack, clk) if pack is not None else
             torch.zeros((rows, compiled.n_drive_channels, n_steps + 1), dtype=torch.float32, device=_CARD))
    step_fn = compiled.corrected_step_fn if corrected else compiled.compiled_step_fn
    assert step_fn is not None
    frames, final = _todays_frames(step_fn, corrected, clk, params, starts, normals, force)
    return result, frames, final


@pytest.mark.parametrize("name, driven", _STEPPED)
def test_the_plain_step_is_todays_to_the_bit(specs, name, driven):
    """Compiled with the compiler's default contraction into fused multiply-adds, as today's step is fused, the
    kernel's plain step equals today's compiled plain step to the bit at every frame and in the final state, on the
    same normals and the same drive, over the settling and the frames, every state finite and moving."""
    result, frames, final = _on_shared_normals(specs[name], driven, corrected=False)
    assert torch.isfinite(frames).all() and torch.isfinite(result.channels).all()
    assert (frames[:, :, 1:] != frames[:, :, :1]).any()
    assert torch.equal(result.channels, frames)
    assert torch.equal(result.final, final)


@pytest.mark.parametrize("name, driven", _STEPPED)
def test_the_corrected_step_follows_todays(specs, name, driven):
    """The kernel's corrected step, wherever the model admits it (each shipped model does), follows today's compiled
    corrected step on the same normals and the same drive within 1e-4, at every frame and in the final state."""
    spec = specs[name]
    assert not spec.compiled.self_dependent_noise
    result, frames, final = _on_shared_normals(spec, driven, corrected=True)
    assert torch.isfinite(frames).all()
    torch.testing.assert_close(result.channels, frames, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(result.final, final, rtol=1e-4, atol=1e-4)


# ── the drive ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_each_drive_kind_follows_its_exact_form(specs):
    """Over a recording of 60 s at the box's shortest time scale (3.55 ms: 12 fine steps a 1 ms frame, after a settling
    of 4,000 steps of 0.025), each kind against its exact form in double precision on the clock's double-precision
    times: a tone at 226 Hz and a triangle, each with an offset; a step whose onset is 1.2345 s; a decaying exponential
    from 2 s with a time constant of 0.7 s; each at a force scale of 4. Every fine point is within 2e-6 of the
    amplitude over the scale, and the step switches on at the first fine point at or after its onset. Today's tone,
    built in single precision on the clock's single-precision times, is the same tone less exactly: off by more than
    that bound, by less than 2 % of its amplitude."""
    compiled = specs[_TYPED].compiled
    clk = clock.FrameClock(stride=12, step=(1.0 / 3.55) / 12, t_scale=3.55, n_transient=4000, transient_step=0.025,
                           n_points=60_000, dt_exp=1.0, chunk_len=config.CHUNK_LEN)
    amp, scale = 2.0, 4.0
    tone = {"amp": amp, "freq": 0.226, "phase": 1.0, "offset": 0.5}
    triangle = {"amp": amp, "freq": 0.0731, "phase": 2.5, "offset": -0.3}
    step = {"amp": amp, "onset": 1234.5}
    decay = {"amp": amp, "onset": 2000.0, "tau": 700.0}
    conditions = [[drives.Component("F", "sin", tone)], [drives.Component("F", "triangular", triangle)],
                  [drives.Component("F", "step", step)], [drives.Component("F", "exponential", decay, -1.0)]]
    pack = fused.pack_drive(compiled, conditions, torch.full((1, 1), scale, device=_CARD), clk, 1, 4)
    got = _probe(pack, clk)[:, 0].double().cpu()
    t = clk.drive_times(torch.float64)[:got.shape[1]]

    def angle(settings):
        return 2 * math.pi * settings["freq"] * t + settings["phase"]

    exact = torch.stack([
        amp * torch.sin(angle(tone)) + tone["offset"],
        amp * (2 / math.pi) * torch.asin(torch.sin(angle(triangle))) + triangle["offset"],
        amp * (t >= step["onset"]).double(),
        torch.where(t >= decay["onset"], amp * torch.exp(-(t - decay["onset"]) / decay["tau"]), 0.0)]) / scale
    error = (got - exact).abs().max(dim=1).values
    assert (error <= 2e-6 * amp / scale).all(), error.tolist()
    first = int(torch.nonzero(t >= step["onset"])[0, 0])
    assert int(torch.nonzero(got[2])[0, 0]) == first and bool((got[2, first:] == amp / scale).all())
    today = drives.carrier("sin", tone, clk.drive_times(torch.float32))[0, :got.shape[1]].double() / scale
    assert 2e-6 * amp / scale < float((today - exact[0]).abs().max()) < 0.02 * amp / scale


def test_the_drive_is_exact_at_a_time_scale_for_each_row_and_onsets_in_the_settling(specs):
    """On a clock of a time scale for each row (``clock.rows_clock``, the clock every call of several rows runs on),
    two rows at 3.55 and 12 ms share one stride and a settling of 4,000 steps, each at its own time scale: the settling
    spans 0.355 s before the first frame in one row and 1.2 s in the other. A tone with an offset and a phase for each
    row, a step and a decaying exponential whose onsets fall inside both rows' settlings, each row at a scale of its
    own, follow their exact forms on the clock's double-precision times, row by row, within 2e-6 of the amplitude over
    the scale at every fine point; and the step switches on at each row's first fine point at or after its onset."""
    compiled = specs[_TYPED].compiled
    clk = clock.rows_clock(1.0, [3.55, 12.0], 6000, 0.025, 4000, config.CHUNK_LEN)
    assert clk.per_row and clk.stride == 12
    amp, phases = 2.0, torch.tensor([1.0, 2.5], dtype=torch.float64)
    tone = {"amp": amp, "freq": 0.226, "phase": phases, "offset": 0.5}
    step = {"amp": amp, "onset": -123.4567}
    decay = {"amp": amp, "onset": -234.5678, "tau": 500.0}
    scales = torch.tensor([[4.0], [7.0]], device=_CARD)
    conditions = [[drives.Component("F", "sin", tone)], [drives.Component("F", "step", step)],
                  [drives.Component("F", "exponential", decay, -1.0)]]
    got = _probe(fused.pack_drive(compiled, conditions, scales, clk, 2, 3), clk)[:, 0].double().cpu().reshape(2, 3, -1)
    t = clk.drive_times(torch.float64)[:, :got.shape[-1]]
    for row in range(2):
        assert t[row, 0] < decay["onset"] < step["onset"] < 0.0, row        # both onsets inside the row's settling
    scale = scales.double().cpu().unsqueeze(-1)
    exact = torch.stack([
        amp * torch.sin(2 * math.pi * tone["freq"] * t + phases.unsqueeze(1)) + tone["offset"],
        amp * (t >= step["onset"]).double(),
        torch.where(t >= decay["onset"], amp * torch.exp(-(t - decay["onset"]) / decay["tau"]), 0.0)], dim=1) / scale
    error = (got - exact).abs().amax(dim=-1)
    assert (error <= 2e-6 * amp / scale[:, :, 0]).all(), error.tolist()
    for row in range(2):
        first = int(torch.nonzero(t[row] >= step["onset"])[0, 0])
        assert int(torch.nonzero(got[row, 1])[0, 0]) == first and bool((got[row, 1, first:] != 0).all()), row


def test_an_offset_alone_drives_the_model(typed):
    """A tone of amplitude 0 and offset 0.5 is still a drive: the constant 0.5 over the scale at every frame, the same
    trajectory, bit for bit, as a step of 0.5 switched on before the run, and another than with no drive at all."""
    spec, kernel = typed
    rows, clk, key = 64, _clock(), fused.key_from_seed(17)
    scales = torch.full((rows, 1), 4.0, device=_CARD)

    def driven_by(component):
        return _simulate(kernel, spec, rows, 1, key=key, clk=clk,
                         drive=fused.pack_drive(spec.compiled, [[component]], scales, clk, rows, 1))

    offset_alone = driven_by(drives.Component("F", "sin", {"amp": 0.0, "freq": 0.226, "phase": 0.0, "offset": 0.5}))
    constant = driven_by(drives.Component("F", "step", {"amp": 0.5, "onset": -1e9}))
    undriven = _simulate(kernel, spec, rows, 1, key=key, clk=clk)
    assert torch.equal(offset_alone.drive, torch.full_like(offset_alone.drive, 0.125))
    _assert_same(offset_alone, constant)
    assert (offset_alone.channels != undriven.channels).float().mean() > 0.99


def test_the_drive_at_the_frames_is_the_one_simulated(typed):
    """The drive the result holds at each kept frame is the drive the kernel computes at that frame's fine point (its
    drive function run alone over every fine point): for a recording driven by one tone, for one driven by three
    components on one entry point, and for a spontaneous one, which reads 0; each row at its own scale."""
    spec, kernel = typed
    rows, recordings, clk = 32, 3, _clock()
    scales = torch.linspace(5.0, 15.0, rows, device=_CARD).unsqueeze(1)
    pack = fused.pack_drive(spec.compiled, _conditions(), scales, clk, rows, recordings)
    result = _simulate(kernel, spec, rows, recordings, key=fused.key_from_seed(19), drive=pack, clk=clk)
    fine = _probe(pack, clk)
    frames = clk.n_transient + clk.stride * torch.arange(clk.n_points)
    assert result.drive.shape == (rows * recordings, 1, clk.n_points)
    assert torch.equal(result.drive, fine[:, :, frames])
    assert torch.equal(result.drive[0::recordings], torch.zeros_like(result.drive[0::recordings]))
    assert (result.drive[1::recordings] != 0).all() and (result.drive[2::recordings] != 0).any()


# ── what is refused, and what blows up ────────────────────────────────────────────────────────────────────────────────
def test_a_recording_past_the_guard_is_refused(specs, monkeypatch):
    """A recording whose fine steps from its first frame reach 2^24, where the drive's phase stops being exact and a
    single-precision step count stops counting, is refused under the experiment before anything is launched, and so
    is a settling as long; a recording one step short of it reaches the launch."""
    kernel = fused.build(specs["SHM"].compiled, [("x", "x")], corrected=True)
    monkeypatch.setattr(nvrtc.Function, "__call__", _no_launch)

    def run(stride: int, n_points: int, n_transient: int):
        clk = clock.FrameClock(stride=stride, step=0.01, t_scale=1.0, n_transient=n_transient, transient_step=0.01,
                               n_points=n_points, dt_exp=1.0, chunk_len=config.CHUNK_LEN)
        fused.simulate(kernel, params=torch.zeros((1, 0), device=_CARD), inits=torch.ones((1, 2), device=_CARD),
                       clk=clk, recordings_per_row=1, drive=None, channel_scale=torch.ones((1, 1), device=_CARD),
                       channel_offset=torch.zeros((1, 1), device=_CARD),
                       measurement_noise=torch.zeros(1, device=_CARD), key=(1, 2), noise_key=(3, 4))

    assert fused.MAX_FINE_STEPS == 4096 * 4096 == 2 ** 24
    for stride, n_points, n_transient in ((4096, 4097, 10), (1, 2, 2 ** 24)):
        with pytest.raises(Refusal) as caught:
            run(stride, n_points, n_transient)
        assert caught.value.field == "experiment"
    with pytest.raises(_Launched):
        run(4095, 4098, 10)                                   # 4095 * 4097 = 2^24 - 1 fine steps


def test_a_recording_that_blows_up_spoils_only_itself():
    """A model that divides by a variable reaching 0: x falls at a unit rate and y grows as 1/x. From x = 2^-10, about
    1e-3, x reaches exactly 0 a few steps in, and y's frames are finite before that and not finite at every frame from
    there on, at the frames where today's compiled step makes them not finite on the same normals; x stays finite.
    The rows from x = 1 never get there: every frame finite, and equal, bit for bit, to those rows run without the
    others, at their places. Nothing crashes and nothing hangs."""
    compiled = user_model.parse_user_model(variables=[{"name": "x", "drift": "-1", "D": "0"},
                                                      {"name": "y", "drift": "1/x", "D": "0.01"}])
    channels = [("x", "x"), ("y", "y")]
    clk = clock.FrameClock(stride=1, step=2.0 ** -12, t_scale=1.0, n_transient=0, transient_step=2.0 ** -12,
                           n_points=32, dt_exp=2.0 ** -12, chunk_len=config.CHUNK_LEN)
    bad, good, recordings = 2, 6, 2
    x0 = torch.tensor([2.0 ** -10] * bad + [1.0] * good, device=_CARD).repeat_interleave(recordings)
    starts = torch.stack([x0, torch.zeros_like(x0)], dim=1)
    key = fused.key_from_seed(13)

    def run(kernel, rows, row0, these, normals=None):
        return fused.simulate(kernel, params=torch.zeros((rows, 0), device=_CARD), inits=these, clk=clk,
                              recordings_per_row=recordings, drive=None,
                              channel_scale=torch.ones((rows, 2), device=_CARD),
                              channel_offset=torch.zeros((rows, 2), device=_CARD),
                              measurement_noise=torch.zeros(2, device=_CARD), key=key, noise_key=(0, 0), row0=row0,
                              normals=normals)

    kernel = fused.build(compiled, channels, corrected=True)
    result = run(kernel, bad + good, 0, starts)
    spoiled = bad * recordings
    finite = torch.isfinite(result.channels[:spoiled, 1])
    first = int((~finite[0]).nonzero()[0, 0])
    assert 0 < first < clk.n_points - 1
    assert finite[:, :first].all() and not finite[:, first:].any()
    assert torch.isfinite(result.channels[:, 0]).all()
    assert torch.isfinite(result.channels[spoiled:]).all() and torch.isfinite(result.final[spoiled:]).all()
    alone = run(kernel, good, bad, starts[spoiled:])
    assert torch.equal(alone.channels, result.channels[spoiled:]) and torch.equal(alone.final, result.final[spoiled:])

    n = starts.shape[0]
    normals = torch.randn((clk.n_points - 1, n, 2), generator=torch.Generator(device=_CARD).manual_seed(3),
                          device=_CARD)
    on_buffer = run(fused.build(compiled, channels, corrected=True, normals_from_buffer=True), bad + good, 0, starts,
                    normals)
    today, _ = _todays_frames(user_model.build_corrected_step(compiled), True, clk, torch.zeros((n, 0), device=_CARD),
                              starts, normals, torch.zeros((n, 2, clk.n_points), device=_CARD))
    assert not torch.isfinite(on_buffer.channels).all()
    assert torch.equal(torch.isfinite(on_buffer.channels), torch.isfinite(today))


def test_measurement_noise_is_its_own_stream(specs):
    """Two channels of the same variable. A noise of 0 adds nothing: the two are equal, bit for bit, and a channel
    without noise stays bit for bit what it was when the other channel takes a noise of 2.0. That noise moves its
    channel by a standard deviation within 3 % of 2.0, centred on 0; it never moves the dynamics, whose final states
    stay bit for bit; and it is drawn from the measurement noise's own key, another key giving other noise."""
    spec = specs[_TYPED]
    kernel = fused.build(spec.compiled, [("a", "x"), ("b", "x")], corrected=True)
    key = fused.key_from_seed(23)
    quiet = _simulate(kernel, spec, 512, 2, key=key, noise_key=fused.key_from_seed(29))
    noisy = _simulate(kernel, spec, 512, 2, key=key, noise_key=fused.key_from_seed(29),
                      noise=torch.tensor([0.0, 2.0], device=_CARD))
    other = _simulate(kernel, spec, 512, 2, key=key, noise_key=fused.key_from_seed(31),
                      noise=torch.tensor([0.0, 2.0], device=_CARD))
    assert torch.equal(quiet.channels[:, 0], quiet.channels[:, 1])
    assert torch.equal(noisy.channels[:, 0], quiet.channels[:, 0])
    assert torch.equal(noisy.final, quiet.final) and torch.equal(other.final, quiet.final)
    added = (noisy.channels[:, 1] - quiet.channels[:, 1]).double()
    assert abs(float(added.std()) - 2.0) < 0.03 * 2.0
    assert abs(float(added.mean())) < 0.05
    assert torch.equal(other.channels[:, 0], quiet.channels[:, 0])
    assert (other.channels[:, 1] != noisy.channels[:, 1]).float().mean() > 0.99


@pytest.mark.parametrize("corrected", [False, True])
@pytest.mark.parametrize("name", SHIPPED)
def test_the_kernel_carries_no_double_precision_but_nvidias_trigonometry(specs, name, corrected):
    """Single precision only, as today's simulator computes on the card: the whole kernel of each shipped model, its
    noise drawn or read from a buffer, spontaneous and, for a model with an entry point, with one and with three
    components a recording, holds no double-precision instruction but the three inside NVIDIA's own sin, cos and tan."""
    compiled = specs[name].compiled
    channels = [(f"v_{variable}", variable) for variable in compiled.var_names]
    for from_buffer in (False, True):
        kernel = fused.build(compiled, channels, corrected=corrected, normals_from_buffer=from_buffer)
        layouts = [kernel] + ([fused._with_components(kernel, k) for k in (1, 3)] if compiled.entry_points else [])
        for layout in layouts:
            assert nvrtc.unexpected_double_precision(layout.ptx) == [], (name, corrected, from_buffer, layout.components)


def test_a_kernel_is_built_once_for_its_source_and_refuses_what_it_cannot_build(specs, monkeypatch):
    """A kernel is compiled once a process for its generated source, and built again only for another; so is each of
    its drive layouts, a kernel for recordings of so many components at an entry point, which ``build`` leaves at none
    and a driven call compiles on its first use, its second compiling nothing. A model whose noise names its own
    variable keeps the plain step, so asking it for the corrected one is a ValueError; and a model holding a constant
    single precision cannot hold is refused under the model, before anything is compiled."""
    spec = specs[_TYPED]
    compiled = spec.compiled
    first = fused.build(compiled, [("x", "x")], corrected=True)
    assert fused.build(compiled, [("x", "x")], corrected=True) is first and first.components == 0
    assert fused.build(compiled, [("x", "x")], corrected=False) is not first
    two = fused._with_components(first, 2)
    assert two.components == 2 and fused._with_components(first, 2) is two and fused._with_components(two, 0) is first
    compiles, real = [], nvrtc.compile_ptx
    monkeypatch.setattr(nvrtc, "compile_ptx", lambda *args, **kwargs: compiles.append(args[1]) or real(*args, **kwargs))
    clk = _clock()
    pack = fused.pack_drive(compiled, [[drives.Component("F", "sin", dict(_TONE)),
                                        drives.Component("F", "step", {"amp": 0.5, "onset": 7.0}),
                                        drives.Component("F", "sin", dict(_TONE, freq=0.05)),
                                        drives.Component("F", "step", {"amp": 0.25, "onset": 9.0})]],
                            torch.full((4, 1), 10.0, device=_CARD), clk, 4, 1)
    _simulate(first, spec, 4, 1, key=(1, 2), drive=pack, clk=clk)
    after_first = len(compiles)
    _simulate(first, spec, 4, 1, key=(1, 2), drive=pack, clk=clk)
    assert after_first <= 1 and len(compiles) == after_first
    own_noise = user_model.parse_user_model(variables=[{"name": "x", "drift": "-x", "D": "x^2"}])
    assert own_noise.self_dependent_noise
    with pytest.raises(ValueError, match="plain step"):
        fused.build(own_noise, [("x", "x")], corrected=True)
    assert not fused.build(own_noise, [("x", "x")], corrected=False).corrected
    too_large = user_model.parse_user_model(variables=[{"name": "x", "drift": "-x*1e39", "D": "0"}])
    with pytest.raises(Refusal) as caught:
        fused.build(too_large, [("x", "x")], corrected=False)
    assert caught.value.field == "model"


def test_what_the_kernel_would_misread_is_refused_before_the_launch(typed, monkeypatch):
    """Inputs the kernel would read out of bounds, or misread, are a ValueError before anything is launched: starts that
    are not one per recording, a channel scale that is not one per row and channel, unit normals handed to a kernel
    that draws its own, a drive packed for another number of recordings, and recordings whose global indices pass 2^32,
    where two recordings would draw the same normals."""
    spec, kernel = typed
    rows, recordings, clk = 4, 2, _clock()
    monkeypatch.setattr(nvrtc.Function, "__call__", _no_launch)
    good = dict(params=_params(spec, rows), inits=_starts(rows, recordings), clk=clk, recordings_per_row=recordings,
                drive=None, channel_scale=torch.ones((rows, 1), device=_CARD),
                channel_offset=torch.zeros((rows, 1), device=_CARD), measurement_noise=torch.zeros(1, device=_CARD),
                key=(1, 2), noise_key=(3, 4))
    with pytest.raises(_Launched):
        fused.simulate(kernel, **good)
    n_steps = clk.n_transient + clk.stride * (clk.n_points - 1)
    for change in ({"inits": _starts(rows, recordings + 1)},
                   {"channel_scale": torch.ones((rows, 2), device=_CARD)},
                   {"normals": torch.zeros((n_steps, rows * recordings, 3), device=_CARD)},
                   {"drive": fused.pack_drive(spec.compiled, _conditions()[:1], torch.ones((rows, 1), device=_CARD),
                                              clk, rows, 1)},
                   {"row0": 2 ** 31}):
        with pytest.raises(ValueError):
            fused.simulate(kernel, **{**good, **change})


def test_pack_drive_refuses_a_condition_the_model_cannot_take(specs):
    """A packed drive is refused, a ValueError, for conditions that are not one per recording slot, a component on an
    entry point the model does not declare (any component, on a model that declares none), a component whose settings
    are not its kind's, and scales that are not one per row and entry point."""
    typed_model, shm = specs[_TYPED].compiled, specs["SHM"].compiled
    clk, ones = _clock(), torch.ones((2, 1), device=_CARD)
    tone = drives.Component("F", "sin", dict(_TONE))
    with pytest.raises(ValueError):
        fused.pack_drive(typed_model, [[tone]], ones, clk, 2, 2)
    with pytest.raises(ValueError):
        fused.pack_drive(typed_model, [[drives.Component("G", "sin", dict(_TONE))]], ones, clk, 2, 1)
    with pytest.raises(ValueError):
        fused.pack_drive(shm, [[tone]], torch.ones((2, 0), device=_CARD), clk, 2, 1)
    with pytest.raises(ValueError):
        fused.pack_drive(typed_model, [[drives.Component("F", "step", dict(_TONE))]], ones, clk, 2, 1)
    with pytest.raises(ValueError):
        fused.pack_drive(typed_model, [[tone]], torch.ones((3, 1), device=_CARD), clk, 2, 1)
    assert fused.pack_drive(shm, [None], torch.ones((2, 0), device=_CARD), clk, 2, 1).shape[:2] == (2, 0)
