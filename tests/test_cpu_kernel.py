"""The simulation kernel on the processor: the card kernel's printed C compiled for the processor by Zig's C compiler,
loaded with ctypes and run on every core.

THE ARITHMETIC. The printed model compiled for the processor follows the plain stepping's evaluation of the forms the
kernel computes (core/Models/stepping.py), on the processor's float32 tensors, within a float32 tolerance, at the
points of the printer's check on the card, for every shipped typed model and the synthetic model: each operation
rounds once, but the maths library is the processor's C library, not torch's.

THE RANDOM NUMBERS. The copy gives Random123's published answers, with no card, and draws the card's Philox words; a
step's fifth variable and a frame's fifth channel draw from the counter's second block; under one key the measurement
noise is not the dynamics' normals; two calls draw different noise, a key made from a seed reproduces a call bit for
bit, and a batch its caller splits by rows into calls at their global places equals the batch run whole, however the
recordings fall into the threads' slices.

THE DRIVE. The copy's drive follows the card's checks' exact forms, at their bound, over a long recording and on a clock
of a time scale for each row with onsets inside the settling.

THE CARD. Under one key the copy draws the card's words, turned into normals by its own maths library, so over the
card's short integration of the typed 3D model its frames follow the card kernel's within 1e-4, on both steps,
spontaneous and driven.

AND: the copy compiles, loads and runs under a temporary folder whose path holds a space and a letter outside ASCII; a
process that ends leaves no folder of its own, and a process's first build removes the folders of those that ended
without removing theirs, never one whose process runs; a call past the processor's memory budget, its packed drive
counted, is refused before anything is allocated; the host's checks refuse, before the launch, a recording past the
fine-step guard and what the copy would misread; a source Zig cannot compile, or does not compile in time, raises an
error carrying its report, the latter at once; and a copy is compiled once a process for its source.

The tests that compare with the card are marked for it; the others run on the processor alone. A process's first
compile builds Zig's C library for the processor into the process's own folder, which takes several seconds; so does
the first compile of the test of the accented path and of the child process, each in a folder of its own.
"""
import ctypes
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
import torch

from core import config, drives
from core.Models import cuda_model, user_model
from core.refusals import Refusal
from core.SBI import clock, memory
from core.Solvers import cpu_kernel, fused, nvrtc
from tests._kernels import (_CARD, _KNOWN_ANSWERS, _OUTPUTS, _PHILOX, _TONE, _TYPED, POINTWISE, _assert_same, _channels,
                            _check_long_drive, _check_rows_drive, _clock, _conditions, _long_drive, _params, _points,
                            _reference, _rows_drive, _shared_normals_case, _starts, kernel_models)

_PROCESSOR = torch.device("cpu")


@pytest.fixture(scope="module")
def specs(tmp_path_factory):
    """The shipped typed model, registered from its file as the window and the command line register it, the small
    test models written under a folder of the module's own, and the printer's synthetic model. The models this
    registered are taken out again when the module ends."""
    with kernel_models(tmp_path_factory.mktemp("small")) as found:
        yield found


# ── the arithmetic ────────────────────────────────────────────────────────────────────────────────────────────────────
def _evaluation_entry(compiled, n_channels: int) -> str:
    """The processor's evaluation entry point: for each of ``n`` points, the model's two functions called and everything
    they compute written out, as the card's evaluation kernel does for one thread. Every array holds one element at
    least, since C has no array of none."""
    nv, ne = len(compiled.var_names), compiled.n_drive_channels
    npar, ni = len(compiled.param_names), len(compiled.intermediate_names)
    return f"""
PRISM_EXPORT void prism_evaluate(const float* X, const float* P, const float* F, float* IM, float* DX, float* DD,
                                 float* G, float* CH, int n) {{
  int t, v, k, e, m, c;
  for (t = 0; t < n; ++t) {{
    float x[{nv}], p[{max(npar, 1)}], f[{ne}], dx[{nv}], g[{nv}], dd[{nv}], im[{max(ni, 1)}], ch[{max(n_channels, 1)}];
    for (v = 0; v < {nv}; ++v) x[v] = X[(long long)t * {nv} + v];
    for (k = 0; k < {npar}; ++k) p[k] = P[(long long)t * {npar} + k];
    for (e = 0; e < {ne}; ++e) f[e] = F[(long long)t * {ne} + e];
    prism_eval(x, f, p, dx, g, dd, im);
    prism_channels(x, p, ch);
    for (m = 0; m < {ni}; ++m) IM[(long long)t * {ni} + m] = im[m];
    for (v = 0; v < {nv}; ++v) {{
      DX[(long long)t * {nv} + v] = dx[v];
      DD[(long long)t * {nv} + v] = dd[v];
      G[(long long)t * {nv} + v] = g[v];
    }}
    for (c = 0; c < {n_channels}; ++c) CH[(long long)t * {n_channels} + c] = ch[c];
  }}
}}
"""


def _evaluate(compiled, channels, states, params, drives) -> dict:
    """The printed model's values at each point, compiled for the processor: (points, ...) float32."""
    library = cpu_kernel.load(cpu_kernel.PRELUDE + cuda_model.model_source(compiled, channels)
                              + _evaluation_entry(compiled, len(channels)))
    evaluate = library.prism_evaluate
    evaluate.argtypes, evaluate.restype = [ctypes.c_void_p] * 8 + [ctypes.c_int], None
    n, nv = states.shape[0], len(compiled.var_names)
    out = {"intermediates": torch.empty((n, len(compiled.intermediate_names))), "drift": torch.empty((n, nv)),
           "D": torch.empty((n, nv)), "g": torch.empty((n, nv)), "channels": torch.empty((n, len(channels)))}
    given = [t.contiguous() for t in (states, params, drives)]
    evaluate(*(t.data_ptr() for t in given + [out[key] for key in _OUTPUTS]), n)
    return out


@pytest.mark.parametrize("name", POINTWISE)
def test_printed_expressions_match_the_closures_on_the_processor(specs, name):
    """Compiled for the processor, every intermediate, drift, noise strength, noise amplitude and channel of each
    shipped typed model and of the synthetic model, at the printer's check's points (the first at plus and minus zero
    and at the smallest numbers either side), follows the reference, the plain stepping's evaluation of the forms the
    kernel computes, on the processor's float32 tensors (its columns contiguous, where torch takes a power as the card
    does): not a number, and infinite with its sign, where the reference is, and otherwise within 1e-5 of the value and
    1e-6 of its column's largest. Each operation rounds once, no product fused into a sum, but the maths library is the
    processor's C library, not the one torch's kernels call."""
    spec = specs[name]
    channels = _channels(spec)
    states, params, drives = _points(spec, 4096, seed=2, device=_PROCESSOR)
    want = _reference(spec, channels, states, params, drives)
    got = _evaluate(spec.compiled, channels, states, params, drives)
    for key in _OUTPUTS:
        assert got[key].shape == want[key].shape, key
        assert torch.equal(torch.isnan(got[key]), torch.isnan(want[key])), key
        infinite = torch.isinf(want[key])
        assert torch.equal(torch.isinf(got[key]), infinite), key
        assert torch.equal(got[key][infinite], want[key][infinite]), key
        for c in range(want[key].shape[1]):
            finite = torch.isfinite(want[key][:, c])
            if not finite.any():
                continue
            w, v = want[key][finite, c], got[key][finite, c]
            bound = 1e-5 * w.abs() + 1e-6 * w.abs().max().clamp(min=1e-30)
            assert ((v - w).abs() <= bound).all(), (key, c, ((v - w).abs() / bound).max().item())


# ── the random numbers ────────────────────────────────────────────────────────────────────────────────────────────────
_WORDS = r"""
PRISM_EXPORT void philox_words(const unsigned int* in, unsigned int* out, int count) {
  int i;
  for (i = 0; i < count; ++i) {
    prism_u4 c;
    prism_u4 r;
    c.x = in[6 * i]; c.y = in[6 * i + 1]; c.z = in[6 * i + 2]; c.w = in[6 * i + 3];
    r = prism_philox(c, in[6 * i + 4], in[6 * i + 5]);
    out[4 * i] = r.x; out[4 * i + 1] = r.y; out[4 * i + 2] = r.z; out[4 * i + 3] = r.w;
  }
}
"""


def _signed(given: list[int]) -> torch.Tensor:
    """Unsigned 32-bit words as the int32 tensor a kernel reads them from, bit for bit."""
    return torch.tensor([w - 2 ** 32 if w >= 2 ** 31 else w for w in given], dtype=torch.int32)


def _copy_words(given: list[int]) -> list[int]:
    """The words Philox4x32-10, compiled for the processor, draws at each (counter, key) of ``given``, six words each:
    four unsigned 32-bit words for each, in order."""
    library = cpu_kernel.load(cpu_kernel.PRELUDE + fused.RANDOM_SOURCE + _WORDS)
    words = library.philox_words
    words.argtypes, words.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int], None
    count = len(given) // 6
    signed, out = _signed(given), torch.zeros(4 * count, dtype=torch.int32)    # held while the library reads them
    words(signed.data_ptr(), out.data_ptr(), count)
    return [w % 2 ** 32 for w in out.tolist()]


def test_the_copy_gives_random123s_known_answers():
    """Philox4x32-10 compiled for the processor gives Random123's three published (counter, key, result) vectors, on a
    machine with no card as on any other."""
    got = _copy_words([w for counter, key, _ in _KNOWN_ANSWERS for w in (*counter, *key)])
    assert [tuple(got[4 * k:4 * k + 4]) for k in range(len(_KNOWN_ANSWERS))] == [want for _, _, want in _KNOWN_ANSWERS]


@pytest.mark.gpu
def test_the_copy_draws_the_cards_philox_words():
    """At Random123's three published counters and keys and at 1,000 drawn at random, Philox4x32-10 compiled for the
    processor gives the card's own words, word for word: for the same call the copy draws what the card draws."""
    drawn = torch.randint(0, 2 ** 32, (1000, 6), generator=torch.Generator().manual_seed(11), dtype=torch.int64)
    given = [w for counter, key, _ in _KNOWN_ANSWERS for w in (*counter, *key)] + drawn.flatten().tolist()
    count = len(given) // 6
    card = nvrtc.load(nvrtc.compile_ptx(fused.CARD_PRELUDE + fused.RANDOM_SOURCE + _PHILOX, "known_answers"),
                      "known_answers")
    on_card = torch.zeros(4 * count, dtype=torch.int32, device=_CARD)
    card((1, 1, 1), (count, 1, 1), [_signed(given).to(_CARD), on_card])
    torch.cuda.synchronize()
    assert _copy_words(given) == [w % 2 ** 32 for w in on_card.cpu().tolist()]


def _run(kernel, spec, rows: int, recordings: int, *, key, row0: int = 0, drive=None, clk=None) -> fused.Result:
    """The copy ``kernel`` over ``rows`` rows of the typed 3D model at its file's values, from the starts the card's
    checks start from, each channel at a scale of 1 and an offset of 0, with no measurement noise."""
    channels = kernel.n_channels
    return cpu_kernel.simulate(kernel, params=_params(spec, rows, _PROCESSOR),
                               inits=_starts(rows, recordings, row0, _PROCESSOR), clk=_clock() if clk is None else clk,
                               recordings_per_row=recordings, drive=drive, channel_scale=torch.ones((rows, channels)),
                               channel_offset=torch.zeros((rows, channels)), measurement_noise=torch.zeros(channels),
                               key=key, noise_key=(0, 0), row0=row0)


def test_the_copy_keeps_the_random_contract(specs, monkeypatch):
    """The copy keeps the card's contract for its noise. Two calls, each drawing its key from torch's processor
    generator, differ at every frame; a key made from a seed reproduces a call bit for bit, and another seed gives
    other noise. A batch its caller splits by rows into calls at their global places equals the batch run whole, bit
    for bit, driven recordings included, however its recordings fall into the threads' slices: the whole batch shared
    over every core, each part over as many, and the whole batch on one thread alone."""
    spec = specs[_TYPED]
    kernel = cpu_kernel.build(spec.compiled, [("x", "x")], corrected=True)
    a, b = _run(kernel, spec, 64, 2, key=fused.draw_key()), _run(kernel, spec, 64, 2, key=fused.draw_key())
    assert torch.isfinite(a.channels).all() and torch.isfinite(b.channels).all()
    assert (a.channels != b.channels).float().mean() > 0.99
    seven = _run(kernel, spec, 64, 2, key=fused.key_from_seed(7))
    _assert_same(_run(kernel, spec, 64, 2, key=fused.key_from_seed(7)), seven)
    assert (_run(kernel, spec, 64, 2, key=fused.key_from_seed(8)).channels != seven.channels).float().mean() > 0.99

    rows, recordings, clk, key = 48, 3, _clock(), fused.key_from_seed(5)
    scales = torch.full((rows, 1), 10.0)

    def call(first: int, count: int) -> fused.Result:
        pack = fused.pack_drive(spec.compiled, _conditions(), scales[first:first + count], clk, count, recordings)
        return _run(kernel, spec, count, recordings, key=key, row0=first, drive=pack, clk=clk)

    whole = call(0, rows)
    parts = [call(first, count) for first, count in ((0, 20), (20, 17), (37, 11))]
    for name in ("channels", "drive", "final"):
        assert torch.equal(torch.cat([getattr(part, name) for part in parts]), getattr(whole, name)), name
    monkeypatch.setattr(cpu_kernel, "_threads", lambda count: 1)
    _assert_same(call(0, rows), whole)


def test_the_counter_s_block_word_reaches_a_fifth_variable_and_a_fifth_channel():
    """A step draws its normals four at a time, a block of the counter for each four variables, and a frame its
    measurement noise four channels a block, so a fifth variable's normals and a fifth channel's noise come from the
    counter's second block. Five variables of one law from one start: the fifth's path is not the first's at any frame
    after the first, as it would be, bit for bit, were the block word left out. One noisy variable recorded six times,
    five of the channels with a noise of 1 and one without: the fifth's noise is not the first's."""
    names = [f"v{k}" for k in range(5)]
    five = user_model.parse_user_model(variables=[{"name": name, "drift": f"-{name}", "D": "0.5"} for name in names])
    one, clk = _decaying()
    rows, key = 16, fused.key_from_seed(47)

    def run(compiled, channels, noise):
        kernel = cpu_kernel.build(compiled, channels, corrected=True)
        n_vars, n_channels = len(compiled.var_names), len(channels)
        return cpu_kernel.simulate(kernel, params=torch.zeros((rows, 0)), inits=torch.ones((rows, n_vars)), clk=clk,
                                   recordings_per_row=1, drive=None, channel_scale=torch.ones((rows, n_channels)),
                                   channel_offset=torch.zeros((rows, n_channels)), measurement_noise=noise, key=key,
                                   noise_key=fused.key_from_seed(53)).channels

    paths = run(five, [(name, name) for name in names], torch.zeros(5))
    assert torch.isfinite(paths).all()
    assert (paths[:, 4, 1:] != paths[:, 0, 1:]).all(), "the fifth variable drew the first's normals"
    channels = run(one, [(f"c{k}", "x") for k in range(6)], torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.0]))
    noise = channels[:, :5] - channels[:, 5:]
    assert (noise[:, 4] != noise[:, 0]).all(), "the fifth channel drew the first's noise"


def test_the_measurement_noise_is_not_the_dynamics_normals_under_one_key():
    """A call of simulate_recordings makes the dynamics' key from its seed and the measurement noise's from its noise
    seed, so one number given for both makes one key, and then only the counter's stream word, 0 for the dynamics and 1
    for the noise, keeps the two apart. On a clock of no settling and one fine step a frame, a frame's noise and the
    step after it are drawn at counters that differ in that word alone. Under one key, a noisy channel's noise, read
    against a quiet channel of the same variable, is not correlated with the variable's next increment, which that
    step's normal drives; were the word left out, the two would be the same normal."""
    compiled, _ = _decaying()
    clk = clock.FrameClock(stride=1, step=0.01, t_scale=1.0, n_transient=0, transient_step=0.01, n_points=64,
                           dt_exp=0.01, chunk_len=config.CHUNK_LEN)
    kernel = cpu_kernel.build(compiled, [("noisy", "x"), ("quiet", "x")], corrected=False)
    rows, key = 256, fused.key_from_seed(0)
    assert fused.key_from_seed(0) == key
    result = cpu_kernel.simulate(kernel, params=torch.zeros((rows, 0)), inits=torch.zeros((rows, 1)), clk=clk,
                                 recordings_per_row=1, drive=None, channel_scale=torch.ones((rows, 2)),
                                 channel_offset=torch.zeros((rows, 2)), measurement_noise=torch.tensor([1.0, 0.0]),
                                 key=key, noise_key=key)
    noisy, quiet = result.channels[:, 0].double(), result.channels[:, 1].double()
    noise = (noisy - quiet)[:, :-1].flatten()                     # each frame's noise, the last's left out
    increment = (quiet[:, 1:] - quiet[:, :-1]).flatten()          # the step after each frame
    correlation = float(torch.corrcoef(torch.stack([noise, increment]))[0, 1])
    assert abs(correlation) < 0.1, correlation


# ── the drive ─────────────────────────────────────────────────────────────────────────────────────────────────────────
# The drive function run alone at every fine point of a run, for each recording of a packed drive, compiled for the
# processor as the copy is: the card's checks' probe, a loop over the recordings in place of the card's threads.
_DRIVE_PROBE = r"""
PRISM_EXPORT void drive_probe(const float* settings, float* out, int count, int entries, int width, int first,
                              int points) {
  const int nk = (width - 1) / PRISM_DW;
  float f[16];
  int t, j, e;
  for (t = 0; t < count; ++t) {
    for (j = 0; j < points; ++j) {
      prism_drive(first + j, settings + (long long)t * entries * width, entries, nk, f);
      for (e = 0; e < entries; ++e) out[((long long)t * entries + e) * points + j] = f[e];
    }
  }
}
"""


def _drive_at_every_point(pack: torch.Tensor, clk: clock.FrameClock) -> torch.Tensor:
    """The drive the copy computes from ``pack`` at every fine point of ``clk``'s run, from the settling's first to the
    last frame's, ``(recordings, entries, points)``: ``fused.DRIVE_SOURCE`` after the processor's prelude, compiled by
    Zig's C compiler with the copy's flags in the process's folder."""
    library = cpu_kernel.load(cpu_kernel.PRELUDE + fused.DRIVE_SOURCE + _DRIVE_PROBE)
    probe = library.drive_probe
    probe.argtypes, probe.restype = [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 5, None
    count, entries, width = pack.shape
    points = clk.n_transient + clk.stride * (clk.n_points - 1) + 1
    settings = pack.to(device="cpu", dtype=torch.float32).contiguous()
    out = torch.empty((count, entries, points), dtype=torch.float32)
    probe(settings.data_ptr(), out.data_ptr(), count, entries, width, -clk.n_transient, points)
    return out


def test_the_copy_s_drive_follows_its_exact_forms(specs):
    """The copy evaluates its drive by the card's text, compiled for the processor, and is held to the card's checks'
    exact forms at their bound: over a recording of 60 s at stride 12 (a tone and a triangle with offsets, a step and a
    decaying exponential, every fine point within 2e-6 of the amplitude over the scale, the step switching on at the
    first fine point at or after its onset), and on a clock of a time scale for each row with onsets inside both rows'
    settlings, row by row."""
    compiled = specs[_TYPED].compiled
    clk, pack = _long_drive(compiled, _PROCESSOR)
    _check_long_drive(_drive_at_every_point(pack, clk), clk)
    clk, pack = _rows_drive(compiled, _PROCESSOR)
    _check_rows_drive(_drive_at_every_point(pack, clk), clk)


# ── against the card ──────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
@pytest.mark.parametrize("driven", [False, True])
@pytest.mark.parametrize("corrected", [False, True])
def test_the_copy_follows_the_card_on_shared_normals(specs, corrected, driven):
    """The card's short integration of the typed 3D model (a settling of 100 steps of 0.025, then 51 frames 4 steps
    apart at a recorded step for each row; starts drawn in its box; spontaneous, and driven by two tones and a decaying
    exponential at a scale for each row), 256 rows on the plain and on the corrected step, under one key, with a
    measurement noise on one channel under another. The copy draws the card's words for the same counters and turns
    them into normals with its own maths library, so its frames, the drive at them and the final states follow the
    card kernel's within 1e-4."""
    spec = specs[_TYPED]
    compiled = spec.compiled
    clk, params, starts, _, pack = _shared_normals_case(spec, driven, rows=256)
    channels = [(f"v_{name}", name) for name in compiled.var_names]
    rows, noise = params.shape[0], torch.tensor([0.0, 0.25, 0.0])

    def run(target, kernel, device) -> fused.Result:
        return target.simulate(kernel, params=params.to(device), inits=starts.to(device), clk=clk, recordings_per_row=1,
                               drive=None if pack is None else pack.to(device),
                               channel_scale=torch.ones((rows, len(channels)), device=device),
                               channel_offset=torch.zeros((rows, len(channels)), device=device),
                               measurement_noise=noise.to(device), key=fused.key_from_seed(41),
                               noise_key=fused.key_from_seed(43))

    card = run(fused, fused.build(compiled, channels, corrected=corrected), _CARD)
    copy = run(cpu_kernel, cpu_kernel.build(compiled, channels, corrected=corrected), _PROCESSOR)
    assert torch.isfinite(card.channels).all() and (card.channels[..., 1:] != card.channels[..., :1]).any()
    for name in ("channels", "drive", "final"):
        torch.testing.assert_close(getattr(copy, name), getattr(card, name).cpu(), rtol=1e-4, atol=1e-4)


# ── the process's folder ──────────────────────────────────────────────────────────────────────────────────────────────
def _decaying() -> tuple:
    """A variable decaying to 0 with noise, recorded as itself, and a record clock of 32 frames 4 steps apart after a
    settling of 10 steps."""
    compiled = user_model.parse_user_model(variables=[{"name": "x", "drift": "-x", "D": "0.5"}])
    clk = clock.FrameClock(stride=4, step=0.01, t_scale=1.0, n_transient=10, transient_step=0.01, n_points=32,
                           dt_exp=0.04, chunk_len=config.CHUNK_LEN)
    return compiled, clk


def test_the_copy_compiles_under_a_path_with_spaces_and_accents(tmp_path, monkeypatch):
    """A user's temporary folder may sit under a profile whose name holds a space or a letter outside ASCII, and then
    TEMP, TMP and TMPDIR name it, for this process and for Zig's compiler, which inherits them. With all three at
    "temp folder é", a process's first build finds its temporary folder there (tempfile.gettempdir()), makes its folder
    there and compiles there, Zig's caches with it, and loads its library from there: one recording runs, its frames
    finite and moving; released, the folder is removed."""
    accented = tmp_path / "temp folder é"
    accented.mkdir()
    for name in ("TEMP", "TMP", "TMPDIR"):
        monkeypatch.setenv(name, str(accented))
    monkeypatch.setattr(tempfile, "tempdir", None)            # found again from the environment, as a process finds it
    # A process whose first build this is: no folder of its own yet, and no kernel built.
    monkeypatch.setattr(cpu_kernel, "_WORKSPACE", None)
    monkeypatch.setattr(cpu_kernel, "_BUILT", {})
    monkeypatch.setattr(cpu_kernel, "_LAYOUTS", {})
    compiled, clk = _decaying()
    kernel = cpu_kernel.build(compiled, [("x", "x")], corrected=True)
    workspace = cpu_kernel._WORKSPACE
    try:
        assert workspace.folder.parent == accented
        result = cpu_kernel.simulate(kernel, params=torch.zeros((1, 0)), inits=torch.ones((1, 1)), clk=clk,
                                     recordings_per_row=1, drive=None, channel_scale=torch.ones((1, 1)),
                                     channel_offset=torch.zeros((1, 1)), measurement_noise=torch.zeros(1),
                                     key=(1, 2), noise_key=(3, 4))
        assert result.channels.shape == (1, 1, 32) and torch.isfinite(result.channels).all()
        assert (result.channels[0, 0, 1:] != result.channels[0, 0, :1]).all()
    finally:
        workspace.close()
    assert not workspace.folder.exists()


_CHILD = """
import torch
from core import config
from core.Models import user_model
from core.SBI import clock
from core.Solvers import cpu_kernel
compiled = user_model.parse_user_model(variables=[{"name": "x", "drift": "-x", "D": "0.5"}])
clk = clock.FrameClock(stride=4, step=0.01, t_scale=1.0, n_transient=10, transient_step=0.01, n_points=32,
                       dt_exp=0.04, chunk_len=config.CHUNK_LEN)
kernel = cpu_kernel.build(compiled, [("x", "x")], corrected=True)
result = cpu_kernel.simulate(kernel, params=torch.zeros((1, 0)), inits=torch.ones((1, 1)), clk=clk,
                             recordings_per_row=1, drive=None, channel_scale=torch.ones((1, 1)),
                             channel_offset=torch.zeros((1, 1)), measurement_noise=torch.zeros(1), key=(1, 2),
                             noise_key=(3, 4))
assert bool(torch.isfinite(result.channels).all())
print(cpu_kernel._WORKSPACE.folder)
"""


def test_a_finished_process_leaves_no_folder_behind(tmp_path):
    """A loaded library cannot be deleted until it is released or its process ends: so the copy releases its libraries
    and removes its folder as its process exits, and a process's first build removes the folders of processes that
    ended without removing theirs (one stopped by force), never one whose process still runs. A child process whose
    temporary folder holds a folder such a stopped process left and one a running process holds builds and runs a
    kernel and exits: its own folder is gone, and so is the stopped process's, while the running one's is kept."""
    temp = tmp_path / "temp"
    stopped, running = temp / f"{cpu_kernel._PREFIX}stopped", temp / f"{cpu_kernel._PREFIX}running"
    for folder in (stopped, running):
        folder.mkdir(parents=True)
        (folder / "left.c").write_text("int left;\n", encoding="utf-8")
    (stopped / "alive").write_bytes(b"")
    held = open(running / "alive", "wb")                # as the running process holds it
    try:
        if os.name != "nt":
            import fcntl
            fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = dict(os.environ, TMP=str(temp), TEMP=str(temp), TMPDIR=str(temp), KMP_DUPLICATE_LIB_OK="TRUE")
        done = subprocess.run([sys.executable, "-c", _CHILD], cwd=str(config.REPO_ROOT), env=env, capture_output=True,
                              text=True, timeout=600)
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
        own = Path(done.stdout.strip().splitlines()[-1])
        assert own.parent == temp and own.name.startswith(cpu_kernel._PREFIX)
        assert not own.exists()
        assert not stopped.exists()
        assert (running / "left.c").exists()
    finally:
        held.close()


# ── memory, failures and the build ────────────────────────────────────────────────────────────────────────────────────
class _Allocated(Exception):
    """An allocation that a test forbids was reached."""


class _Launched(Exception):
    """A launch that a test forbids was reached."""


def _no_launch(layout, count, args):
    """In place of the copy's launch, for a test that forbids one."""
    raise _Launched


def test_a_recording_past_the_guard_is_refused_on_the_processor(specs, monkeypatch):
    """The host's checks are one code for both targets (fused._simulated), and the copy keeps them: a recording whose
    fine steps from its first frame reach 2^24, where the drive's phase stops being exact and a single-precision step
    count stops counting, is refused under the experiment before anything is launched, and so is a settling as long; a
    recording one step short of it reaches the launch, stood in for here, so that the case costs no run of 16 million
    steps."""
    kernel = cpu_kernel.build(specs["SPRINGTEST"].compiled, [("x", "x")], corrected=True)
    monkeypatch.setattr(cpu_kernel, "_launch", _no_launch)

    def run(stride: int, n_points: int, n_transient: int):
        clk = clock.FrameClock(stride=stride, step=0.01, t_scale=1.0, n_transient=n_transient, transient_step=0.01,
                               n_points=n_points, dt_exp=1.0, chunk_len=config.CHUNK_LEN)
        cpu_kernel.simulate(kernel, params=torch.zeros((1, 0)), inits=torch.ones((1, 2)), clk=clk,
                            recordings_per_row=1, drive=None, channel_scale=torch.ones((1, 1)),
                            channel_offset=torch.zeros((1, 1)), measurement_noise=torch.zeros(1), key=(1, 2),
                            noise_key=(3, 4))

    for stride, n_points, n_transient in ((4096, 4097, 10), (1, 2, 2 ** 24)):
        with pytest.raises(Refusal) as caught:
            run(stride, n_points, n_transient)
        assert caught.value.field == "experiment"
    with pytest.raises(_Launched):
        run(4095, 4098, 10)                                   # 4095 * 4097 = 2^24 - 1 fine steps


def test_what_the_copy_would_misread_is_refused_before_the_launch(specs, monkeypatch):
    """The copy keeps the card's checks of what the kernel would read out of bounds or misread, a ValueError before
    anything is launched: starts that are not one per recording, a channel scale that is not one per row and channel, a
    drive packed for another number of recordings, recordings whose global indices pass 2^32, where two recordings would
    draw the same normals, and any unit normals, which the copy never reads, drawing its own."""
    spec = specs[_TYPED]
    kernel = cpu_kernel.build(spec.compiled, [("x", "x")], corrected=True)
    rows, recordings, clk = 4, 2, _clock()
    monkeypatch.setattr(cpu_kernel, "_launch", _no_launch)
    good = dict(params=_params(spec, rows, _PROCESSOR), inits=_starts(rows, recordings, 0, _PROCESSOR), clk=clk,
                recordings_per_row=recordings, drive=None, channel_scale=torch.ones((rows, 1)),
                channel_offset=torch.zeros((rows, 1)), measurement_noise=torch.zeros(1), key=(1, 2), noise_key=(3, 4))
    with pytest.raises(_Launched):
        cpu_kernel.simulate(kernel, **good)
    n_steps = clk.n_transient + clk.stride * (clk.n_points - 1)
    for change in ({"inits": _starts(rows, recordings + 1, 0, _PROCESSOR)},
                   {"channel_scale": torch.ones((rows, 2))},
                   {"normals": torch.zeros((n_steps, rows * recordings, 3))},
                   {"drive": fused.pack_drive(spec.compiled, _conditions()[:1], torch.ones((rows, 1)), clk, rows, 1)},
                   {"row0": 2 ** 31}):
        with pytest.raises(ValueError):
            cpu_kernel.simulate(kernel, **{**good, **change})


def test_a_call_past_the_processors_budget_is_refused_before_anything_is_allocated(specs, monkeypatch):
    """The copy holds a call whole, as the card's kernel does, against the budget today's planner plans against on the
    processor (a fixed 4 GiB there, within the learned cap and the memory limit; forced here below the call through
    the learned cap): rows_that_fit gives the rows that fit it on the processor too, and a call past it raises an
    out-of-memory error today's halving recognises, naming the rows asked for and the rows that fit, before anything
    is allocated or run. The rows that fit then run."""
    spec = specs[_TYPED]
    kernel = cpu_kernel.build(spec.compiled, [("x", "x")], corrected=True)
    rows, recordings, clk = 64, 2, _clock()
    sizes = (kernel.n_channels, kernel.n_entries, clk.n_points, kernel.n_vars)
    monkeypatch.setattr(memory, "_BUDGET_CAP_ELEMENTS", fused.peak_elements(40, recordings, *sizes))
    monkeypatch.setattr(memory, "_budget_clean_runs", memory._budget_clean_runs)
    assert fused.rows_that_fit(rows, recordings, *sizes, _PROCESSOR) == 40
    allocate = torch.empty

    def forbidden(*args, **kwargs):
        raise _Allocated

    monkeypatch.setattr(torch, "empty", forbidden)
    with pytest.raises(RuntimeError) as caught:
        _run(kernel, spec, rows, recordings, key=(1, 2), clk=clk)
    assert memory.is_oom(caught.value)
    assert re.search(r"\b64 rows\b", str(caught.value)) and re.search(r"\b40 rows\b", str(caught.value))
    monkeypatch.setattr(torch, "empty", allocate)
    assert torch.isfinite(_run(kernel, spec, 40, recordings, key=(1, 2), clk=clk).channels).all()


def test_a_packed_drive_is_counted_in_a_call_s_memory(specs, monkeypatch):
    """A driven call holds its packed drive beside its outputs: for each recording, at each entry point, its scale and
    nine numbers a component (pack_drive), which outweigh a short recording's frames. One recording a row of two
    frames, driven by a tone, a decaying exponential and a step at F, packs 28 numbers against the 10 of its channel
    and drive at its frames, its start and its final state. With the learned cap at what 64 rows' outputs, starts and
    final states alone hold, the call is refused, an out-of-memory error naming the 64 rows asked for and the 16 that
    fit with their pack, before anything is allocated; rows_that_fit, told the components, gives those 16, which then
    run; and a call that packs no drive is counted as it always was."""
    spec = specs[_TYPED]
    kernel = cpu_kernel.build(spec.compiled, [("x", "x")], corrected=True)
    rows, recordings = 64, 1
    clk = clock.FrameClock(stride=1, step=0.01, t_scale=1.0, n_transient=1, transient_step=0.01, n_points=2,
                           dt_exp=0.01, chunk_len=config.CHUNK_LEN)
    pack = fused.pack_drive(spec.compiled, [_conditions()[2]], torch.full((rows, 1), 10.0), clk, rows, recordings)
    assert pack.shape == (rows * recordings, 1, 1 + 3 * 9)
    outputs = rows * recordings * ((1 + 1) * clk.n_points + 2 * 3)    # the channel and the drive at each frame, x0, xf
    monkeypatch.setattr(memory, "_BUDGET_CAP_ELEMENTS", outputs)
    monkeypatch.setattr(memory, "_budget_clean_runs", memory._budget_clean_runs)
    allocate = torch.empty

    def forbidden(*args, **kwargs):
        raise _Allocated

    monkeypatch.setattr(torch, "empty", forbidden)
    with pytest.raises(torch.OutOfMemoryError) as caught:
        _run(kernel, spec, rows, recordings, key=(1, 2), drive=pack, clk=clk)
    assert re.search(r"\b64 rows\b", str(caught.value)) and re.search(r"\b16 rows\b", str(caught.value))
    monkeypatch.setattr(torch, "empty", allocate)
    sizes = (kernel.n_channels, kernel.n_entries, clk.n_points, kernel.n_vars)
    assert fused.peak_elements(rows, recordings, *sizes) == outputs
    assert fused.peak_elements(rows, recordings, *sizes, components=3) == outputs + rows * recordings * (1 + 3 * 9)
    assert fused.rows_that_fit(rows, recordings, *sizes, _PROCESSOR) == rows
    assert fused.rows_that_fit(rows, recordings, *sizes, _PROCESSOR, components=3) == 16
    assert torch.isfinite(_run(kernel, spec, 16, recordings, key=(1, 2), drive=pack[:16], clk=clk).channels).all()


def test_an_allocation_the_processor_refuses_is_an_out_of_memory_error_that_leaves_the_cap(specs, monkeypatch):
    """Where the processor's memory holds less than its fixed budget, torch's processor allocator refuses a call's
    outputs in a plain RuntimeError, which today's halving does not recognise. The copy raises it as an out-of-memory
    error, chained from torch's own, so that a caller halves the call as on the card; and it leaves the planner's
    learned cap as it was, the card's cap, which a refusal of the processor's memory says nothing about. Nothing is
    run. Here each output asks torch's allocator for 4 PiB, which it refuses as it refuses any request past the
    memory."""
    spec = specs[_TYPED]
    kernel = cpu_kernel.build(spec.compiled, [("x", "x")], corrected=True)
    monkeypatch.setattr(memory, "_BUDGET_CAP_ELEMENTS", None)
    monkeypatch.setattr(memory, "_budget_clean_runs", memory._budget_clean_runs)
    cap = memory._budget_cap()
    allocate = torch.empty

    def short_of_memory(*args, **kwargs):
        return allocate((2 ** 50,), dtype=torch.float32)

    def launched(*args, **kwargs):
        raise AssertionError("a call whose outputs were refused was run")

    monkeypatch.setattr(torch, "empty", short_of_memory)
    monkeypatch.setattr(cpu_kernel, "_launch", launched)
    with pytest.raises(torch.OutOfMemoryError) as caught:
        _run(kernel, spec, 64, 2, key=(1, 2))
    assert memory.is_oom(caught.value)
    assert isinstance(caught.value.__cause__, RuntimeError) and not memory.is_oom(caught.value.__cause__)
    assert memory._budget_cap() == cap


def test_a_source_zig_cannot_compile_raises_its_report():
    """Zig's C compiler runs here, the copy's one dependency. A source it cannot compile raises CompileError, whose text
    and log hold the compiler's own report, the bad token in it."""
    assert cpu_kernel.available()
    with pytest.raises(cpu_kernel.CompileError) as caught:
        cpu_kernel.load(cpu_kernel.PRELUDE + "PRISM_EXPORT void broken(void) { prism_stray_token; }\n")
    assert "prism_stray_token" in caught.value.log
    assert "prism_stray_token" in str(caught.value)


def test_every_failure_to_build_the_copy_is_a_compile_error(tmp_path, monkeypatch):
    """Every failure to build or load the copy is a CompileError, chained from its cause, the one error a caller turns
    into a refusal: here the process's folder cannot be made, its temporary folder being a file; and then, a folder
    made, Zig's compiler cannot be started."""
    monkeypatch.setattr(cpu_kernel, "_BUILT", {})
    monkeypatch.setattr(cpu_kernel, "_LAYOUTS", {})
    compiled, _ = _decaying()
    blocked = tmp_path / "a file"
    blocked.write_text("not a folder\n", encoding="utf-8")
    monkeypatch.setattr(tempfile, "tempdir", str(blocked))
    monkeypatch.setattr(cpu_kernel, "_WORKSPACE", None)
    with pytest.raises(cpu_kernel.CompileError) as caught:
        cpu_kernel.build(compiled, [("x", "x")], corrected=True)
    assert isinstance(caught.value.__cause__, OSError) and cpu_kernel._WORKSPACE is None
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(cpu_kernel, "_python", lambda: str(tmp_path / "no python here.exe"))
    try:
        with pytest.raises(cpu_kernel.CompileError) as caught:
            cpu_kernel.build(compiled, [("x", "x")], corrected=True)
        assert isinstance(caught.value.__cause__, OSError)
    finally:
        if cpu_kernel._WORKSPACE is not None:
            cpu_kernel._WORKSPACE.close()


def test_a_compile_past_its_time_is_stopped(tmp_path, monkeypatch):
    """A compile still running when its time is up is stopped, with every process it started, and raises CompileError
    saying so. Here the time is one second, and the compile a process's first, which builds Zig's C library for about
    15 s: the error comes within 10 s, as it would not were Zig left running, since Zig runs as the child of the
    interpreter that starts it (python -m ziglang) and holds the pipe its report is read from until it ends."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(cpu_kernel, "_WORKSPACE", None)
    monkeypatch.setattr(cpu_kernel, "COMPILE_SECONDS", 1.0)
    started = time.monotonic()
    try:
        with pytest.raises(cpu_kernel.CompileError, match="did not finish"):
            cpu_kernel.load(cpu_kernel.PRELUDE + "PRISM_EXPORT int one(void) { return 1; }\n")
        elapsed = time.monotonic() - started
    finally:
        cpu_kernel._WORKSPACE.close()
    assert elapsed < 10.0, elapsed


def test_a_copy_is_built_once_for_its_source_and_refuses_what_it_cannot_build(specs, monkeypatch):
    """A copy is compiled once a process for its generated source, and again only for another; so is each of its drive
    layouts, which ``build`` leaves at none and a driven call compiles on its first use, its second compiling nothing.
    A model whose noise names its own variable keeps the plain step, so asking it for the corrected one is a
    ValueError; and a model holding a constant single precision cannot hold is refused under the model, before
    anything is compiled."""
    spec = specs[_TYPED]
    compiled = spec.compiled
    first = cpu_kernel.build(compiled, [("x", "x")], corrected=True)
    assert cpu_kernel.build(compiled, [("x", "x")], corrected=True) is first and first.components == 0
    assert cpu_kernel.build(compiled, [("x", "x")], corrected=False) is not first
    two = cpu_kernel._with_components(first, 2)
    assert two.components == 2 and cpu_kernel._with_components(first, 2) is two
    assert cpu_kernel._with_components(two, 0) is first
    compiles, real = [], cpu_kernel._compile
    monkeypatch.setattr(cpu_kernel, "_compile", lambda source, folder: compiles.append(source) or real(source, folder))
    clk = _clock()
    pack = fused.pack_drive(compiled, [[drives.Component("F", "sin", dict(_TONE)),
                                        drives.Component("F", "step", {"amp": 0.5, "onset": 7.0}),
                                        drives.Component("F", "sin", dict(_TONE, freq=0.05)),
                                        drives.Component("F", "step", {"amp": 0.25, "onset": 9.0})]],
                            torch.full((4, 1), 10.0), clk, 4, 1)
    _run(first, spec, 4, 1, key=(1, 2), drive=pack, clk=clk)
    after_first = len(compiles)
    _run(first, spec, 4, 1, key=(1, 2), drive=pack, clk=clk)
    assert after_first <= 1 and len(compiles) == after_first
    own_noise = user_model.parse_user_model(variables=[{"name": "x", "drift": "-x", "D": "x^2"}])
    with pytest.raises(ValueError, match="plain step"):
        cpu_kernel.build(own_noise, [("x", "x")], corrected=True)
    too_large = user_model.parse_user_model(variables=[{"name": "x", "drift": "-x*1e39", "D": "0"}])
    with pytest.raises(Refusal) as caught:
        cpu_kernel.build(too_large, [("x", "x")], corrected=False)
    assert caught.value.field == "model" and len(compiles) == after_first
