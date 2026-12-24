"""The fused simulation kernel on the card: each recording of a typed model simulated by one thread, the record clock,
the noise and the drive inside the kernel, and only the frames written.

THE STEP. On unit normals the kernel reads from a buffer, the kernel of the suites' hair bundle and of each small model
steps as the plain stepping (core/Models/stepping.py) does when it is handed the same normals and the same drive, over a
settling and then frames, spontaneous and, for a model with an entry point, driven: compiled without contraction into
fused multiply-adds, on either step, to the bit; compiled with the contraction, as every call's kernel is, within a
single-precision tolerance.

THE RANDOM NUMBERS. Philox4x32-10 gives Random123's published answers; two calls draw different noise, and so do the
recordings of one row; a key drawn again after torch's processor generator is restored, or made from a seed, reproduces
a call bit for bit; a batch its caller splits by rows into calls at their global places equals the batch run whole; and
a row run alone at its place equals that row of the batch.

MEMORY. A call is held whole: one over the memory budget, its packed drive counted, is refused by an out-of-memory
error before anything is allocated, and an allocation that fails is noted in the planner's learned cap.

THE MIXED CLOCK. One launch of the mixed-clock entry, each recording at a stride and a length of its own, gives each
recording, bit for bit, what the one-stride entry gives it in a launch of its own stride and length at the same global
places, driven or spontaneous, with measurement noise; and it holds each recording to the fine-step guard before anything is
allocated.

THE DRIVE. Each kind of component follows its exact form over a long recording, where today's single-precision tone
drifts, and on a clock of a time scale for each row with onsets inside the settling (the checks the processor's copy is
held to as well); an offset with no amplitude still drives the model; and the drive written at the frames is the one
the model was driven by.

AND: a recording past the fine-step guard is refused before anything is launched; a recording that blows up spoils its
own frames alone; the measurement noise is a stream of its own, normal in shape; a kernel carries no double precision
but NVIDIA's own trigonometry, and one whose PTX does is refused as it is built, before it is loaded, the refusal
counting the lines found in words that fit the count; and what the kernel would misread is refused before the launch.

Every test runs on the card. Nothing here writes a file: the models are registered in memory and taken out again.
"""
import functools
import re

import pytest
import torch
from scipy import stats

from core import drives
from core.Models import stepping, user_model
from core.refusals import Refusal
from core.SBI import clock, memory
from core.Solvers import fused, nvrtc
from tests._kernels import (_CARD, _KNOWN_ANSWERS, _PHILOX, _TONE, _TYPED, TYPED_AND_SMALL, _assert_same, _check_long_drive,
                            _check_rows_drive, _clock, _conditions, _long_drive, _params, _rows_drive,
                            _shared_normals_case, _starts, kernel_models)

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def specs(tmp_path_factory):
    """The suites' hair bundle, registered from its file as the window and the command line register it, and the small
    test models written under a folder of the module's own (and the printer's synthetic model with them, which this
    module does not use). The models this registered are taken out again when the module ends."""
    with kernel_models(tmp_path_factory.mktemp("small")) as found:
        yield found


@pytest.fixture(scope="module")
def typed(specs):
    """The typed 3D model and its kernel recording x, on the corrected step the model takes, its normals drawn."""
    spec = specs[_TYPED]
    return spec, fused.build(spec.compiled, [("x", "x")], corrected=True)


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


# The kernel's drive function run alone, at every fine point of a run, for each recording of a packed drive: the device
# function the simulation kernel calls at each step, so that a check can hand the plain stepping the same drive.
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
    cap) is refused as one call, and its caller splits it: calls of as many rows as fit (``rows_that_fit``, told the
    three components of the batch's packed drive), each at its rows' global place (``row0``), whole rows each, never a
    row's recordings apart. Since a recording's noise depends only on the key, its global index and the step, the calls
    equal the batch run whole, bit for bit, driven recordings included."""
    spec, kernel = typed
    rows, recordings, clk = 600, 3, _clock()
    key = fused.key_from_seed(5)
    scales = torch.full((rows, 1), 10.0, device=_CARD)

    def call(first: int, count: int) -> fused.Result:
        pack = fused.pack_drive(spec.compiled, _conditions(), scales[first:first + count], clk, count, recordings)
        return _simulate(kernel, spec, count, recordings, key=key, row0=first, drive=pack, clk=clk)

    whole = call(0, rows)
    sizes = (kernel.n_channels, kernel.n_entries, clk.n_points, kernel.n_vars)
    monkeypatch.setattr(memory, "_BUDGET_CAP_ELEMENTS", fused.peak_elements(250, recordings, *sizes, components=3))
    fit = fused.rows_that_fit(rows, recordings, *sizes, _CARD, components=3)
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
    monkeypatch.setattr(memory, "_BUDGET_CAP_ELEMENTS", cap)
    monkeypatch.setattr(memory, "_budget_clean_runs", memory._budget_clean_runs)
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
    assert memory.is_oom(caught.value)
    assert re.search(r"\b64 rows\b", str(caught.value)) and re.search(r"\b40 rows\b", str(caught.value))
    assert torch.cuda.memory_allocated(_CARD) == held
    assert memory._BUDGET_CAP_ELEMENTS == cap


def test_an_out_of_memory_at_the_allocation_is_noted_in_the_learned_cap(typed, monkeypatch):
    """Where the free memory was read too high, as on a card that drives a desktop, a call within the budget can still
    fail to allocate its outputs: that out-of-memory is noted in the planner's learned cap, the call's own elements the
    ones that failed, so that the next plan is lower, and raised for the caller to halve; nothing is launched."""
    spec, kernel = typed
    rows, recordings, clk = 64, 2, _clock()
    sizes = (kernel.n_channels, kernel.n_entries, clk.n_points, kernel.n_vars)
    monkeypatch.setattr(memory, "_BUDGET_CAP_ELEMENTS", None)
    monkeypatch.setattr(memory, "_budget_clean_runs", memory._budget_clean_runs)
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
    assert memory._BUDGET_CAP_ELEMENTS == int(failed * memory._BUDGET_OOM_BACKOFF)


# ── the mixed clock ───────────────────────────────────────────────────────────────────────────────────────────────────
# Time scales, in ms, at which a frame of 1 ms takes 11, 4 and 1 fine steps of at most 0.025 (the master box's fine
# step, its longest time scale 40 ms): six of each, so that every recording of a stride has a step of its own.
_MIXED_TIME_SCALES = {11: torch.linspace(3.64, 3.99, 6, dtype=torch.float64),
                      4: torch.linspace(10.0, 13.3, 6, dtype=torch.float64),
                      1: torch.linspace(40.0, 60.0, 6, dtype=torch.float64)}


def test_a_mixed_launch_equals_one_launch_a_stride_and_length_bit_for_bit(specs, monkeypatch):
    """One launch of the mixed-clock entry runs recordings of three strides (11, 4 and 1 fine steps a frame) by three
    lengths (64, 40 and 17 frames), in the order a set's batch puts them in, the longest first and, within a length, the
    longest stride first; at each stride and length two spontaneous recordings, two driven by a tone and two by a tone,
    a decaying exponential and a step, each recording at a step, a start, a value of the parameter k, a channel scale
    and offset and a drive scale of its own, with measurement noise on. Each recording's channel, its drive at the
    frames and its final state are, bit for bit, those the one-stride entry gives it in a launch of its own stride and
    length, at the same global places. The mixed launch's outputs run over its longest recording's frames, and a recording's
    frames past its own are never written: outputs allocated full of NaN hold NaN there after the launch."""
    spec = specs[_TYPED]
    compiled = spec.compiled
    single = fused.build(compiled, [("x", "x")], corrected=True)
    mixed = fused.build(compiled, [("x", "x")], corrected=True, mixed=True)
    assert mixed.mixed and not single.mixed and mixed.source != single.source
    conditions, each, row0 = _conditions(), 2, 5
    runs, strides, frames, t_scales = [], [], [], []
    for n_frames in (64, 40, 17):
        for stride in (11, 4, 1):
            scales = _MIXED_TIME_SCALES[stride]
            for slot in range(len(conditions)):
                first = len(strides)
                runs.append((first, first + each, slot))
                strides += [stride] * each
                frames += [n_frames] * each
                t_scales.append(scales[slot * each:(slot + 1) * each])
    n = len(strides)
    t_scales = torch.cat(t_scales)
    strides = torch.tensor(strides, dtype=torch.int64)
    assert torch.equal(clock.strides_for((1.0 / t_scales) / 0.025), strides)
    clk = fused.MixedClock(strides=strides, frames=torch.tensor(frames, dtype=torch.int64),
                           step=(1.0 / t_scales) / strides.double(), t_scale=t_scales, n_transient=40,
                           transient_step=0.025, dt_exp=1.0)
    params, starts = _params(spec, n), _starts(n, 1)
    params[:, compiled.param_names.index("k")] *= torch.linspace(0.9, 1.1, n, device=_CARD)
    channel_scale = torch.linspace(0.5, 1.5, n, device=_CARD).unsqueeze(1)
    channel_offset = torch.linspace(-1.0, 1.0, n, device=_CARD).unsqueeze(1)
    drive_scale = torch.linspace(5.0, 15.0, n, device=_CARD).unsqueeze(1)
    noise = torch.tensor([0.05], device=_CARD)
    key, noise_key = fused.key_from_seed(21), fused.key_from_seed(22)
    width = 1 + 3 * 9
    packed = torch.zeros((n, 1, width), device=_CARD)
    packed[:, :, 0] = 1.0
    wanted = []
    for first, stop, slot in runs:
        run = clk.run(first, stop)
        assert (run.stride, run.n_points) == (int(strides[first]), frames[first])
        pack = None
        if conditions[slot] is not None:
            pack = fused.pack_drive(compiled, [conditions[slot]], drive_scale[first:stop], run, stop - first, 1)
            packed[first:stop, :, :pack.shape[2]] = pack
        wanted.append(fused.simulate(single, params=params[first:stop], inits=starts[first:stop], clk=run,
                                     recordings_per_row=1, drive=pack, channel_scale=channel_scale[first:stop],
                                     channel_offset=channel_offset[first:stop], measurement_noise=noise, key=key,
                                     noise_key=noise_key, row0=row0 + first))
    real = torch.empty

    def empty(*args, **kwargs):
        made = real(*args, **kwargs)
        return made.fill_(float("nan")) if made.is_floating_point() else made

    with monkeypatch.context() as filled:
        filled.setattr(torch, "empty", empty)
        got = fused.simulate_mixed(mixed, params=params, inits=starts, clk=clk, drive=packed,
                                   channel_scale=channel_scale, channel_offset=channel_offset, measurement_noise=noise,
                                   key=key, noise_key=noise_key, row0=row0)
    assert got.channels.shape == (n, 1, 64) and got.drive.shape == (n, 1, 64) and got.final.shape == (n, 3)
    for (first, stop, slot), want in zip(runs, wanted):
        own = frames[first]
        assert torch.equal(got.channels[first:stop, :, :own], want.channels), (first, slot)
        assert torch.equal(got.drive[first:stop, :, :own], want.drive), (first, slot)
        assert torch.equal(got.final[first:stop], want.final), (first, slot)
        assert bool(torch.isnan(got.channels[first:stop, :, own:]).all()), (first, slot)
        assert bool(torch.isnan(got.drive[first:stop, :, own:]).all()), (first, slot)
    driven = [first for first, _stop, slot in runs if slot]
    assert all(bool((got.drive[first, :, :frames[first]] != 0).any()) for first in driven)
    assert not bool(torch.isnan(got.final).any())


def test_a_mixed_call_refuses_a_recording_past_the_guard(specs, monkeypatch):
    """The mixed-clock entry holds each recording of a call to the fine-step guard, before anything is allocated or
    launched: a recording whose fine steps after its first frame reach 2^24, though the recordings before it stay within
    the guard, refuses the call under the experiment, naming its own steps, and so does a settling as long; a call
    whose recordings each stop one step short of it reaches the launch."""
    kernel = fused.build(specs["SPRINGTEST"].compiled, [("x", "x")], corrected=True, mixed=True)
    monkeypatch.setattr(nvrtc.Function, "__call__", _no_launch)
    budget, read = memory.sim_memory_budget_elements, []

    def reading(*args, **kwargs):
        read.append(args)
        return budget(*args, **kwargs)

    monkeypatch.setattr(memory, "sim_memory_budget_elements", reading)

    def run(strides: list, frames: list, n_transient: int):
        count = len(strides)
        clk = fused.MixedClock(strides=torch.tensor(strides, dtype=torch.int64),
                               frames=torch.tensor(frames, dtype=torch.int64),
                               step=torch.full((count,), 0.01, dtype=torch.float64),
                               t_scale=torch.ones(count, dtype=torch.float64), n_transient=n_transient,
                               transient_step=0.01, dt_exp=1.0)
        fused.simulate_mixed(kernel, params=torch.zeros((count, 0), device=_CARD),
                             inits=torch.ones((count, 2), device=_CARD), clk=clk, drive=None,
                             channel_scale=torch.ones((count, 1), device=_CARD),
                             channel_offset=torch.zeros((count, 1), device=_CARD),
                             measurement_noise=torch.zeros(1, device=_CARD), key=(1, 2), noise_key=(3, 4))

    for strides, frames, n_transient, said in (([1, 2, 4096], [2, 3, 4097], 10, "16,777,216 fine steps after"),
                                               ([1, 1], [2, 2], 2 ** 24, "settle for 16,777,216 fine steps")):
        with pytest.raises(Refusal) as caught:
            run(strides, frames, n_transient)
        assert caught.value.field == "experiment" and said in caught.value.message, caught.value.message
    assert read == []
    with pytest.raises(_Launched):
        run([1, 4095], [2, 4098], 10)                         # 4095 * 4097 = 2^24 - 1 fine steps
    assert read


# ── the step, against the plain stepping ──────────────────────────────────────────────────────────────────────────────
_STEPPED = [(_TYPED, False), (_TYPED, True), ("SPRINGTEST", False), ("SPRINGTEST2", False)]


def _stepped_frames(compiled, corrected: bool, clk, params, starts, normals, force):
    """The plain stepping over ``clk``'s run on the given normals and drive, ``force`` (rows, drive channels, fine
    points): the settling at its step, then the recorded part from the settled state at the recorded step (one for each
    row on a clock of a step for each row). Returns the states at the frames, (rows, variables, frames), and the final
    state."""
    n_tr = clk.n_transient
    settled = stepping.integrate(compiled, starts, params, n_tr, clk.transient_step, normals=normals[:n_tr],
                                 drive=force[:, :, :n_tr + 1], corrected=corrected)
    recorded = stepping.integrate(compiled, settled[:, :, -1], params, normals.shape[0] - n_tr, clk.step,
                                  normals=normals[n_tr:], drive=force[:, :, n_tr:], corrected=corrected)
    return recorded[:, :, ::clk.stride], recorded[:, :, -1]


def _on_shared_normals(spec, driven: bool, corrected: bool, *, fmad: bool):
    """The kernel, compiled with or without the contraction into fused multiply-adds and reading the unit normals from a
    buffer, and the plain stepping, handed the same normals and the kernel's own drive, over the same run: (the kernel's
    result, the stepping's frames, its final state)."""
    compiled = spec.compiled
    clk, params, starts, normals, pack = _shared_normals_case(spec, driven)
    rows, n_steps = starts.shape[0], normals.shape[0]
    channels = [(f"v_{name}", name) for name in compiled.var_names]
    kernel = fused.build(compiled, channels, corrected=corrected, normals_from_buffer=True, fmad=fmad)
    result = fused.simulate(kernel, params=params, inits=starts, clk=clk, recordings_per_row=1, drive=pack,
                            channel_scale=torch.ones((rows, len(channels)), device=_CARD),
                            channel_offset=torch.zeros((rows, len(channels)), device=_CARD),
                            measurement_noise=torch.zeros(len(channels), device=_CARD), key=(0, 0), noise_key=(0, 0),
                            normals=normals)
    force = (_probe(pack, clk) if pack is not None else
             torch.zeros((rows, compiled.n_drive_channels, n_steps + 1), dtype=torch.float32, device=_CARD))
    frames, final = _stepped_frames(compiled, corrected, clk, params, starts, normals, force)
    return result, frames, final


def _held_to_the_stepping(spec, driven: bool, corrected: bool):
    """The kernel against the plain stepping on the same normals and the same drive, at every frame and in the final
    state: compiled without the contraction, to the bit; compiled with it, as every call's kernel is, within 1e-4.
    The stepping's frames are finite, and they move."""
    result, frames, final = _on_shared_normals(spec, driven, corrected, fmad=False)
    assert torch.isfinite(frames).all() and torch.isfinite(result.channels).all()
    assert (frames[:, :, 1:] != frames[:, :, :1]).any()
    assert torch.equal(result.channels, frames)
    assert torch.equal(result.final, final)
    contracted, _, _ = _on_shared_normals(spec, driven, corrected, fmad=True)
    torch.testing.assert_close(contracted.channels, frames, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(contracted.final, final, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("name, driven", _STEPPED)
def test_the_plain_step_is_the_steppings(specs, name, driven):
    """The kernel's plain step is the plain stepping's on the same normals and the same drive, over the settling and
    the frames, every state finite and moving: to the bit compiled without the contraction into fused multiply-adds,
    within 1e-4 compiled with it."""
    _held_to_the_stepping(specs[name], driven, corrected=False)


@pytest.mark.parametrize("name, driven", _STEPPED)
def test_the_corrected_step_is_the_steppings(specs, name, driven):
    """The kernel's corrected step, wherever the model admits it (each of these does), is the plain stepping's
    corrected step on the same normals and the same drive: to the bit compiled without the contraction into fused
    multiply-adds, within 1e-4 compiled with it."""
    spec = specs[name]
    assert not spec.compiled.self_dependent_noise
    _held_to_the_stepping(spec, driven, corrected=True)


# ── the drive ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_each_drive_kind_follows_its_exact_form(specs):
    """Over a recording of 60 s at a time scale of 3.55 ms, the training draws' at the 99th percentile of their fine
    steps (12 fine steps a 1 ms frame, after a settling of 4,000 steps of 0.025), each kind against its exact form in
    double precision on the clock's double-precision times: a tone at 226 Hz and a triangle, each with an offset; a
    step whose onset is 1.2345 s; a decaying exponential from 2 s with a time constant of 0.7 s; each at a force scale
    of 4. Every fine point is within 2e-6 of the amplitude over the scale, and the step switches on at the first fine
    point at or after its onset. Today's tone, built in single precision on the clock's single-precision times, is the
    same tone less exactly: off by more than that bound, by less than 2 % of its amplitude. (The processor's copy is
    held to the same forms, test_cpu_kernel.py.)"""
    clk, pack = _long_drive(specs[_TYPED].compiled, _CARD)
    _check_long_drive(_probe(pack, clk), clk)


def test_the_drive_is_exact_at_a_time_scale_for_each_row_and_onsets_in_the_settling(specs):
    """On a clock of one stride with a step and a time scale for each row, as the set simulation call hands the drive's
    packer one for the recordings of one stride, two rows at 3.55 and 12 ms share one stride and a settling of 4,000
    steps, each at its own time scale: the settling spans 0.355 s before the first frame in one row and 1.2 s in the
    other. A tone with an offset and a phase for each row, a step and a decaying exponential whose onsets fall inside
    both rows' settlings, each row at a scale of its own, follow their exact forms on the clock's double-precision
    times, row by row, within 2e-6 of the amplitude over the scale at every fine point; and the step switches on at each
    row's first fine point at or after its onset."""
    clk, pack = _rows_drive(specs[_TYPED].compiled, _CARD)
    _check_rows_drive(_probe(pack, clk), clk)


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
    kernel = fused.build(specs["SPRINGTEST"].compiled, [("x", "x")], corrected=True)
    monkeypatch.setattr(nvrtc.Function, "__call__", _no_launch)

    def run(stride: int, n_points: int, n_transient: int):
        clk = clock.FrameClock(stride=stride, step=0.01, t_scale=1.0, n_transient=n_transient, transient_step=0.01,
                               n_points=n_points, dt_exp=1.0)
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
    there on, at the frames where the plain stepping makes them not finite on the same normals; x stays finite.
    The rows from x = 1 never get there: every frame finite, and equal, bit for bit, to those rows run without the
    others, at their places. Nothing crashes and nothing hangs."""
    compiled = user_model.parse_user_model(variables=[{"name": "x", "drift": "-1", "D": "0"},
                                                      {"name": "y", "drift": "1/x", "D": "0.01"}])
    channels = [("x", "x"), ("y", "y")]
    clk = clock.FrameClock(stride=1, step=2.0 ** -12, t_scale=1.0, n_transient=0, transient_step=2.0 ** -12,
                           n_points=32, dt_exp=2.0 ** -12)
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
    stepped, _ = _stepped_frames(compiled, True, clk, torch.zeros((n, 0), device=_CARD), starts, normals,
                                 torch.zeros((n, 2, clk.n_points), device=_CARD))
    assert not torch.isfinite(on_buffer.channels).all()
    assert torch.equal(torch.isfinite(on_buffer.channels), torch.isfinite(stepped))


def test_measurement_noise_is_its_own_stream(specs):
    """Two channels of the same variable. A noise of 0 adds nothing: the two are equal, bit for bit, and a channel
    without noise stays bit for bit what it was when the other channel takes a noise of 2.0. That noise moves its
    channel by a standard deviation within 3 % of 2.0, centred on 0, in the shape of a normal law (over its 65,536
    draws, under the fixed keys, the Kolmogorov-Smirnov test does not tell it from one, p above 0.01); it never moves
    the dynamics, whose final states stay bit for bit; and it is drawn from the measurement noise's own key, another
    key giving other noise."""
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
    shape = stats.kstest((added / 2.0).flatten().cpu().numpy(), "norm")
    assert added.numel() == 65_536 and shape.pvalue > 0.01, shape
    assert torch.equal(other.channels[:, 0], quiet.channels[:, 0])
    assert (other.channels[:, 1] != noisy.channels[:, 1]).float().mean() > 0.99


@pytest.mark.parametrize("corrected", [False, True])
@pytest.mark.parametrize("name", TYPED_AND_SMALL)
def test_the_kernel_carries_no_double_precision_but_nvidias_trigonometry(specs, name, corrected):
    """Single precision only: the whole kernel of the suites' hair bundle and of each small test model, its
    noise drawn or read from a buffer, spontaneous and, for a model with an entry point, with one and with three
    components a recording, holds no double-precision instruction but the three inside NVIDIA's own sin, cos and tan."""
    compiled = specs[name].compiled
    channels = [(f"v_{variable}", variable) for variable in compiled.var_names]
    for from_buffer in (False, True):
        kernel = fused.build(compiled, channels, corrected=corrected, normals_from_buffer=from_buffer)
        layouts = [kernel] + ([fused.with_components(kernel, k) for k in (1, 3)] if compiled.entry_points else [])
        for layout in layouts:
            assert nvrtc.unexpected_double_precision(layout.ptx) == [], (name, corrected, from_buffer, layout.components)


def test_a_kernel_whose_ptx_computes_in_double_is_refused_as_it_is_built(specs, monkeypatch):
    """Each kernel's PTX is scanned as it is compiled (nvrtc.unexpected_double_precision), before it is loaded or kept:
    a scan that finds a line, a stand-in here for a compiler or a model that slipped a double into the kernel, makes the
    build raise nvrtc.CompileError naming the line, as any failure to build does, which a call's fallback takes; the
    kernel is not loaded, and not kept, so that the next build compiles it again."""
    compiled = specs[_TYPED].compiled
    monkeypatch.setattr(fused, "_BUILT", {})
    monkeypatch.setattr(fused, "_LAYOUTS", {})
    line = "add.f64 %fd3, %fd1, %fd2;"
    monkeypatch.setattr(nvrtc, "unexpected_double_precision", lambda ptx: [line])

    def loaded(ptx, name):
        raise AssertionError("a kernel whose PTX computes in double precision was loaded")

    monkeypatch.setattr(nvrtc, "load", loaded)
    with pytest.raises(nvrtc.CompileError) as caught:
        fused.build(compiled, [("x", "x")], corrected=True)
    assert line in str(caught.value) and fused._BUILT == {}, str(caught.value)


def test_the_double_precision_scan_says_one_line_for_one(specs, monkeypatch):
    """The refusal of a kernel whose PTX computes in double precision counts the lines the scan found in words that fit
    the count: "at 1 line:" when the scan finds one, and "at 2 lines:" when it finds two."""
    compiled = specs[_TYPED].compiled
    line = "add.f64 %fd3, %fd1, %fd2;"
    for found, said in ((1, "at 1 line:"), (2, "at 2 lines:")):
        monkeypatch.setattr(fused, "_BUILT", {})
        monkeypatch.setattr(fused, "_LAYOUTS", {})
        monkeypatch.setattr(nvrtc, "unexpected_double_precision", lambda ptx, many=found: [line] * many)
        with pytest.raises(nvrtc.CompileError) as caught:
            fused.build(compiled, [("x", "x")], corrected=True)
        assert said in str(caught.value), str(caught.value)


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
    two = fused.with_components(first, 2)
    assert two.components == 2 and fused.with_components(first, 2) is two and fused.with_components(two, 0) is first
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
    typed_model, small = specs[_TYPED].compiled, specs["SPRINGTEST"].compiled
    clk, ones = _clock(), torch.ones((2, 1), device=_CARD)
    tone = drives.Component("F", "sin", dict(_TONE))
    with pytest.raises(ValueError):
        fused.pack_drive(typed_model, [[tone]], ones, clk, 2, 2)
    with pytest.raises(ValueError):
        fused.pack_drive(typed_model, [[drives.Component("G", "sin", dict(_TONE))]], ones, clk, 2, 1)
    with pytest.raises(ValueError):
        fused.pack_drive(small, [[tone]], torch.ones((2, 0), device=_CARD), clk, 2, 1)
    with pytest.raises(ValueError):
        fused.pack_drive(typed_model, [[drives.Component("F", "step", dict(_TONE))]], ones, clk, 2, 1)
    with pytest.raises(ValueError):
        fused.pack_drive(typed_model, [[tone]], torch.ones((3, 1), device=_CARD), clk, 2, 1)
    assert fused.pack_drive(small, [None], torch.ones((2, 0), device=_CARD), clk, 2, 1).shape[:2] == (2, 0)
