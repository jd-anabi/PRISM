"""The generic set computed on the card a sub-batch at a time, each shape's computation captured once as a CUDA graph
and replayed (core/SBI/statistics_graphs.py).

WHAT THESE LOCK DOWN
    * The graphed numbers are the direct computation's (``statistic_sets.compute``), bit for bit: at 1, 7, 256 and
      1,000 recordings of 1,000 and 10,000 frames, and 1,000 of 8,577 frames, a length at which cuFFT's workspace
      grows; noise, oscillations driven by one tone or two, a constant recording and one that is not finite among them;
      spontaneous, driven with tones, driven without, and driven on one entry point, whose drive is read as it lies;
      parts of the generic set beside today's features, joined in the order chosen; and a choice without the driven
      numbers, which the graphs then do not compute.
    * A batch is cut into sub-batches of as many recordings as the frames budget holds, at least one, the last filled
      up with recordings of zeros, whose numbers are dropped: a short last sub-batch reads the same bits, whatever
      recordings that shape's sub-batches held before.
    * The peak's width read at a ladder bucketed to a power of two at or above the batch's highest peak bin, or past
      the recording's length, is the width read at that bin, bit for bit, and so are the 47 numbers.
    * Nothing the graphs capture reads a value back to the processor: torch's synchronisation check, set to raise,
      raises nothing while both parts are captured and replayed (the one read between the parts waits on an event,
      which the check does not count).
    * A shape seen before is replayed without being captured again. When torch's cuFFT plan cache lets the graphs'
      plans go (cleared, as an out-of-memory recovery clears it), the graphs are captured again rather than replayed
      onto freed memory, whatever transforms run between the clear and the next call; while the cache is full, the
      numbers are computed directly, with one warning record.
    * On the processor the numbers are the direct computation's, and nothing is captured; what is not a batch on the
      graphs' device, a budget below one frame and a choice that is not one are refused.

The card's tests are marked for the card. Nothing here writes a file.
"""
import logging
import math

import numpy as np
import pytest
import scipy.signal
import torch

from core.SBI import generic_set
from core.SBI import statistic_sets as sets
from core.SBI import statistics_graphs as graphs

ON_THE_CARD = pytest.param("cuda", marks=pytest.mark.gpu)
DT = 1e-3                 # the frame interval, in seconds: a tone's frequency is in Hz
KINDS = ("one tone", "white noise", "two tones", "an AR(1) process", "constant", "not finite", "an oscillation")
SIGNATURES = ("spontaneous", "driven", "a drive without tones", "driven on one entry point")
GENERIC = len(generic_set.GENERIC_NAMES)                       # version 2's 47, then the 26 driven numbers
PRESENT = [GENERIC + i for i, name in enumerate(generic_set.DRIVEN_NAMES) if "_present_" in name]


def _card():
    return torch.device("cuda", torch.cuda.current_device())


def _bits(t):
    """A float32 tensor's bits, so that NaN compares equal to the same NaN."""
    return t.detach().cpu().contiguous().view(torch.int32)


def _tone(n, f, amplitude, phase):
    return amplitude * np.sin(2 * np.pi * f * DT * np.arange(n) + phase)


def _row(kind, n, rng):
    """One recording of ``kind`` at n frames: its response (n,), its drive (2, n) and its tones (2, 2), NaN where none.
    A tone's frequency is log-uniform from 5 to 150 Hz; its response a gain and a shift at the tone and at twice it,
    in noise."""
    drive = np.zeros((2, n))
    tones = np.full((2, 2), np.nan)
    if kind == "white noise":
        return rng.standard_normal(n), drive, tones
    if kind == "an AR(1) process":
        return scipy.signal.lfilter([1.0], [1.0, -0.95], rng.standard_normal(n)), drive, tones
    if kind == "an oscillation":
        phase = np.cumsum(2 * np.pi * 0.02 + 0.05 * rng.standard_normal(n))
        return np.cos(phase) + 0.3 * rng.standard_normal(n), drive, tones
    response = 0.3 * rng.standard_normal(n) + rng.normal(0.0, 2.0)
    for i in range(2 if kind == "two tones" else 1):
        f = math.exp(rng.uniform(math.log(5.0), math.log(150.0)))
        amplitude, phase = math.exp(rng.uniform(math.log(0.1), math.log(10.0))), rng.uniform(0, 2 * np.pi)
        drive[i] += _tone(n, f, amplitude, phase)
        for k in (1, 2):
            gain, shift = math.exp(rng.uniform(-2.0, 0.5)) / k, rng.uniform(0, 2 * np.pi)
            response += gain * amplitude * np.sin(2 * np.pi * k * f * DT * np.arange(n) + k * phase + shift)
        tones[i] = (f, i)
    if kind == "constant":
        response = np.full(n, 2.5)
    if kind == "not finite":
        response[n // 3] = np.nan
    return response, drive, tones


def _batch(rows, n, seed):
    """``rows`` recordings at n frames, the kinds in turn: responses (rows, n), drives (rows, 2, n), tones (rows, 2,
    2)."""
    rng = np.random.default_rng(seed)
    made = [_row(KINDS[i % len(KINDS)], n, rng) for i in range(rows)]
    return tuple(np.stack([one[part] for one in made]) for part in range(3))


def _inputs(batch, signature, device):
    """A SetInput of a batch, float32 recordings and drive: spontaneous, driven with its tones, driven without, or
    driven on one entry point (the two entry points' drives summed onto one, every tone's entry point 0)."""
    responses, drives, tones = batch
    traces = torch.as_tensor(responses, dtype=torch.float32, device=device)
    if signature == "spontaneous":
        return sets.SetInput(traces, DT)
    if signature == "driven on one entry point":
        drives = drives.sum(axis=1, keepdims=True)
        tones = np.stack([tones[..., 0], np.where(np.isnan(tones[..., 1]), np.nan, 0.0)], axis=-1)
    drive = torch.as_tensor(drives, dtype=torch.float32, device=device)
    held = None if signature == "a drive without tones" else torch.as_tensor(tones, dtype=torch.float64, device=device)
    return sets.SetInput(traces, DT, drive=drive, tones=held)


def _same(graphed, chosen, inputs, where):
    """The graphed numbers of ``inputs`` against the direct computation's, bit for bit; returns them."""
    want = sets.compute(chosen, inputs)
    got = graphed(inputs)
    assert got.dtype == torch.float32 and got.device == inputs.traces.device and got.shape == want.shape, where
    assert torch.equal(_bits(got), _bits(want)), where
    return got


# ── the numbers ─────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_the_graphed_set_equals_the_direct_computation_bit_for_bit():
    """The whole generic set, graphed, against the direct computation, bit for bit: 1, 7, 256 and 1,000 recordings of
    1,000 and 10,000 frames (one sub-batch each, filled up with recordings of zeros, but the 1,000 of 10,000 frames,
    which take two: 512, then 488 and 24 of zeros), and 1,000 of 8,577 frames, one of the development family's lengths
    at which cuFFT's workspace grows (two sub-batches: 596, then 404 and 192 of zeros); noise, oscillations driven by
    one tone or two, a constant recording and one that is not finite among them; spontaneous, driven with tones, driven
    without, and driven on one entry point, whose one track is read as it lies, not gathered. The comparison reaches
    the driven numbers: the tones' flags read 1 in a driven batch, the 26 read 0 in a spontaneous one, and the
    recording that is not finite reads NaN."""
    chosen = [sets.choose("generic")]
    graphed = graphs.GraphedStatistics(chosen, device=_card())
    cases = [(n, rows) for n in (1000, 10000) for rows in (1, 7, 256, 1000)] + [(8577, 1000)]
    for n, rows in cases:
        batch = _batch(rows, n, seed=rows + n)
        for signature in SIGNATURES:
            got = _same(graphed, chosen, _inputs(batch, signature, _card()), (n, rows, signature))
            if signature.startswith("driven"):
                assert bool((got[:, PRESENT] == 1).any()), (n, rows, signature)
            if signature == "spontaneous":
                finite = torch.isfinite(got).all(dim=1)
                assert bool((got[finite][:, GENERIC:] == 0).all()), (n, rows)
            if rows >= len(KINDS):
                assert bool(torch.isnan(got[KINDS.index("not finite")]).all()), (n, rows, signature)
    assert graphed.shapes == ((5120, 1000), (512, 10000), (596, 8577))


@pytest.mark.gpu
def test_a_choice_reads_what_compute_reads_part_for_part(monkeypatch):
    """Parts of the generic set beside today's features, in the order chosen, bit for bit as ``compute`` joins them;
    and a choice of the generic set without its driven numbers, which the graphs then do not compute, bit for bit
    too."""
    inputs = _inputs(_batch(7, 1000, seed=17), "driven", _card())
    chosen = [sets.choose("generic", ["spectrum", "driven"]), sets.choose("features"), sets.choose("generic", ["peak"])]
    _same(graphs.GraphedStatistics(chosen, device=_card()), chosen, inputs, "parts beside today's features")
    plain = [sets.choose("generic", ["spectrum", "peak", "shape"])]
    want = sets.compute(plain, inputs)

    def refused(_inputs):
        raise AssertionError("the driven numbers were computed for a choice without them")

    monkeypatch.setattr(generic_set, "driven_numbers", refused)
    got = graphs.GraphedStatistics(plain, device=_card())(inputs)
    assert torch.equal(_bits(got), _bits(want))


@pytest.mark.gpu
def test_a_short_last_sub_batch_reads_the_same_bits():
    """With a budget of three recordings a sub-batch: nine recordings (three full sub-batches), then seven others (the
    last sub-batch one recording and two of zeros, where the nine's last two were), then one; each bit for bit the
    direct computation's, at 1,000 frames and at 4,097 (an odd length), driven and spontaneous, one shape's graphs
    serving all three."""
    chosen = [sets.choose("generic")]
    for n in (1000, 4097):
        graphed = graphs.GraphedStatistics(chosen, device=_card(), budget=3 * n)
        for rows, seed in ((9, 1), (7, 2), (1, 3)):
            batch = _batch(rows, n, seed=seed)
            for signature in ("driven", "spontaneous"):
                _same(graphed, chosen, _inputs(batch, signature, _card()), (n, rows, signature))
        assert graphed.shapes == ((3, n),)


def _slow_and_mixed(n, device):
    """Two batches at n frames: oscillations at 0.02 cycles a frame, whose peaks lie at about a twenty-fifth of the
    spectrum (so that the power of two above the highest lengthens the ladder), a constant recording among them; and
    one of each kind, whose noise puts peaks anywhere."""
    rng = np.random.default_rng(n)
    slow = np.stack([_row("an oscillation", n, rng)[0] for _ in range(6)] + [np.full(n, -1.0)])
    return [torch.as_tensor(x, dtype=torch.float32, device=device) for x in (slow, _batch(7, n, seed=n)[0])]


@pytest.mark.parametrize("device", ["cpu", ON_THE_CARD])
def test_a_bucketed_widest_reads_the_same_bits_as_the_exact_one(device):
    """The peak's width read at a ladder for any widest from the batch's highest peak bin up, the power of two at or
    above it, twice that, and past the recording's length among them, is the width read at that bin, bit for bit in
    float64, and so are the 47 numbers, which are version 2's: at 1,000 and 10,000 frames, on low peaks and on peaks
    anywhere."""
    for n in (1000, 10000):
        for low, x in zip((True, False), _slow_and_mixed(n, device)):
            at = generic_set.before_the_width(x)
            exact = int(at.peak.max())
            want_width = generic_set._peak_width(at.power, at.peak, n, exact)
            want = _bits(generic_set.with_the_width(at, exact))
            assert torch.equal(want, _bits(generic_set.version_2(x, DT))), (device, n)
            bucket = graphs.widest_bucket(exact)
            if low:   # the peaks low: the power of two above reads a longer ladder over wider spans
                assert exact < bucket < n // 10, (n, exact)
            for widest in sorted({exact + 1, bucket, 2 * bucket, 2 * n + 1}):
                width = generic_set._peak_width(at.power, at.peak, n, widest)
                assert torch.equal(width.cpu().view(torch.int64), want_width.cpu().view(torch.int64)), (n, widest)
                assert torch.equal(_bits(generic_set.with_the_width(at, widest)), want), (n, widest)


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype feature:UserWarning")
def test_no_device_to_host_read_happens_inside_a_captured_part():
    """With torch's synchronisation check set to raise, a fresh cache captures both parts of each shape (their
    warm-ups among it) and replays them, spontaneous and driven, at 1,000 and 10,000 frames, and nothing raises: no
    value is read back to the processor inside a captured part, and the read between the two is a wait on an event.
    The direct computation runs first, outside the check: it makes the constants the graphs read, once a process, and
    takes the one read the graphs split around."""
    chosen = [sets.choose("generic")]
    for n in (1000, 10000):
        batch = _batch(7, n, seed=5 + n)
        for signature in ("spontaneous", "driven"):
            inputs = _inputs(batch, signature, _card())
            want = sets.compute(chosen, inputs)
            graphed = graphs.GraphedStatistics(chosen, device=_card())
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                got = graphed(inputs)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            assert graphed.captures == 2, (n, signature)
            assert torch.equal(_bits(got), _bits(want)), (n, signature)


@pytest.mark.gpu
def test_sub_batches_are_sized_by_frames():
    """As many recordings a sub-batch as the budget's frames hold, at least one: 5,120 of 1,000 frames and 512 of
    10,000 at the default of 5,120,000 frames; the widest bin rounded up to a power of two, at least 1; a length or a
    budget below one frame refused. A batch's graphs hold the rows the budget gives, at each length (each looked at as
    it is computed: a shape that needs a larger buffer drops the graphs held before it)."""
    assert graphs.FRAMES_PER_SUB_BATCH == 5_120_000
    assert [graphs.sub_batch_rows(n) for n in (1000, 10000, 60000, 5_120_000, 5_120_001)] == [5120, 512, 85, 1, 1]
    assert [graphs.sub_batch_rows(n, budget=250) for n in (1, 100, 125, 126, 300)] == [250, 2, 2, 1, 1]
    assert [graphs.widest_bucket(w) for w in (0, 1, 2, 3, 4, 5, 409, 512, 513, 10000)] == \
        [1, 1, 2, 4, 4, 8, 512, 512, 1024, 16384]
    for bad in (0, -5):
        with pytest.raises(ValueError):
            graphs.sub_batch_rows(bad)
        with pytest.raises(ValueError):
            graphs.sub_batch_rows(1000, budget=bad)
    chosen = [sets.choose("generic")]
    graphed = graphs.GraphedStatistics(chosen, device=_card(), budget=5000)
    for n, rows, held in ((1000, 12, 5), (2000, 5, 2), (6000, 2, 1)):
        _same(graphed, chosen, _inputs(_batch(rows, n, seed=n), "driven", _card()), (n, rows))
        assert graphed.shapes[-1] == (held, n), graphed.shapes


# ── the cache ───────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_a_shape_seen_before_is_replayed_without_capturing_again():
    """A batch, then the same recordings in another order: the second call captures nothing (its highest peak bin, and
    so its power of two, are the first's) and reads the direct computation's bits, the first's rows in its order."""
    chosen = [sets.choose("generic")]
    graphed = graphs.GraphedStatistics(chosen, device=_card())
    batch = _batch(256, 10000, seed=23)
    first = _same(graphed, chosen, _inputs(batch, "driven", _card()), "first")
    assert graphed.captures == 2
    order = np.random.default_rng(29).permutation(256)
    again = _same(graphed, chosen, _inputs(tuple(part[order] for part in batch), "driven", _card()), "again")
    assert graphed.captures == 2
    assert torch.equal(_bits(again), _bits(first)[torch.as_tensor(order)])


@pytest.mark.gpu
def test_a_plan_cache_that_lets_the_graphs_plans_go_makes_them_captured_again(caplog):
    """cuFFT's plans, which the graphs replay, live in torch's plan cache. Cleared between two calls (as an
    out-of-memory recovery clears it), the second call captures its graphs again and reads the direct computation's
    bits, where a replay would reach freed memory; while the cache is full, so that any FFT may evict a plan, the
    numbers are computed directly, nothing captured, with one warning record however many calls; the cache given room
    again, the graphs are captured again."""
    chosen = [sets.choose("generic")]
    graphed = graphs.GraphedStatistics(chosen, device=_card())
    inputs = _inputs(_batch(7, 1000, seed=31), "driven", _card())
    _same(graphed, chosen, inputs, "first")
    assert graphed.captures == 2
    cache = torch.backends.cuda.cufft_plan_cache[_card().index]
    cache.clear()
    _same(graphed, chosen, inputs, "after the cache was cleared")
    assert graphed.captures == 4
    room = cache.max_size
    try:
        cache.max_size = max(cache.size, 1)
        with caplog.at_level(logging.WARNING, logger="core.SBI.statistics_graphs"):
            for _ in range(2):
                _same(graphed, chosen, inputs, "the cache full")
    finally:
        cache.max_size = room
    assert graphed.captures == 4
    assert len([r for r in caplog.records if r.name == "core.SBI.statistics_graphs"]) == 1, caplog.records
    _same(graphed, chosen, inputs, "the cache given room again")
    assert graphed.captures == 6


@pytest.mark.gpu
def test_a_cleared_plan_cache_is_seen_whatever_runs_before_the_next_call():
    """cuFFT's plan cache cleared, then, before the next graphed call, a direct computation that makes plans of its
    own, among them the float64 transform of one recording of 30,030 frames that its driven numbers ask for: the next
    call still captures its graphs again, rather than replaying them onto the plans the clear let go, and reads the
    direct computation's bits."""
    chosen = [sets.choose("generic")]
    graphed = graphs.GraphedStatistics(chosen, device=_card())
    inputs = _inputs(_batch(7, 1000, seed=47), "driven", _card())
    _same(graphed, chosen, inputs, "first")
    assert graphed.captures == 2
    torch.backends.cuda.cufft_plan_cache[_card().index].clear()
    sets.compute(chosen, _inputs(_batch(1, 30030, seed=53), "driven", _card()))
    got = graphed(inputs)
    assert graphed.captures == 4
    assert torch.equal(_bits(got), _bits(sets.compute(chosen, inputs)))


@pytest.mark.gpu
def test_drop_lets_the_graphs_go_and_the_next_call_captures_them_again():
    """``drop`` lets every graph, its memory and the buffer go; the next call captures what it needs again and reads
    the same bits."""
    chosen = [sets.choose("generic")]
    graphed = graphs.GraphedStatistics(chosen, device=_card())
    inputs = _inputs(_batch(7, 1000, seed=37), "spontaneous", _card())
    _same(graphed, chosen, inputs, "first")
    graphed.drop()
    assert graphed.shapes == ()
    _same(graphed, chosen, inputs, "after the drop")
    assert graphed.captures == 4 and graphed.shapes == ((5120, 1000),)


# ── the processor, and the refusals ─────────────────────────────────────────────────────────────────────────────────
def test_on_the_processor_the_numbers_are_the_direct_computations():
    """On the processor the graphs' call is the direct computation: the same bits, nothing captured."""
    chosen = [sets.choose("generic"), sets.choose("generic", ["peak"])]
    graphed = graphs.GraphedStatistics(chosen, device="cpu")
    for signature in SIGNATURES:
        _same(graphed, chosen, _inputs(_batch(7, 1000, seed=41), signature, "cpu"), signature)
    assert graphed.captures == 0 and graphed.shapes == ()


def test_what_is_not_a_batch_on_the_graphs_device_is_refused():
    """A batch that is not a SetInput, a SetInput on another device, a budget below one frame, and a choice that is not
    one are refused before anything is computed."""
    chosen = [sets.choose("generic")]
    graphed = graphs.GraphedStatistics(chosen, device="cpu")
    with pytest.raises(TypeError):
        graphed(torch.zeros(2, 100))
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match="device"):
            graphs.GraphedStatistics(chosen, device=_card())(_inputs(_batch(2, 100, seed=43), "spontaneous", "cpu"))
    for budget in (0, -1, 2.5, True):
        with pytest.raises((ValueError, TypeError)):
            graphs.GraphedStatistics(chosen, device="cpu", budget=budget)
    with pytest.raises(TypeError):
        graphs.GraphedStatistics(["generic"], device="cpu")
