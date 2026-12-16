"""The between set (core/SBI/between_set.py): the numbers read off a pair of a recording's variables, how the two move
together, and how the statistic sets lay them out beside each variable's own (core/SBI/statistic_sets.py).

A reader checks each formula here against its reference, both written out below: the coherence against scipy's own
Welch estimates (``scipy.signal.csd`` and ``scipy.signal.welch`` summed over each band's bins, and
``scipy.signal.coherence`` at a band of one bin), the cross-correlation against ``numpy.correlate``, all in float64.

WHAT THESE LOCK DOWN
    * Each band's spectra and coherence are scipy's one-sided Welch density estimates of the pair standardised (segments
      of 256 frames, 128 apart, a periodic Hann window, each segment less its mean) summed over the band's bins before
      the ratio, the bands the generic set's own from its fourth, each holding at least a bin of a segment; in a band of
      one bin the coherence is scipy's per bin. Each lag's cross-correlation is numpy's correlate of the pair less its
      means at that lag, over the root of the product of their sums of squares; a lag past the recording reads 0.
    * Known answers: two independent noises read each band's coherence between 1/n and 1/m on average, n the segments
      times the bins the band holds and m the half of each that are independent, at 1,000 and 10,000 frames, and below
      0.03 at 10,000; a noise and its linear filter read in every band the coherence a filter's response gives over the
      band's bins, near 1, and the filter's phase in the cross-spectrum; a delayed copy's cross-correlation peaks at its
      delay.
    * Properties: an offset or a scale of either recording moves no number beyond float32's resolution; a recording
      reads the same numbers, bit for bit, whatever recordings are read beside it, on the processor and on the card;
      float32 stays within its stated tolerance of the float64 reference, on the processor and on the card.
    * Edges: a constant trace, and one holding a frame that is not finite, read a row that is not finite, its flag among
      it, and the recording is left out of what the trainer reads; the shortest recording of the development family's
      grid holds the segments the bias needs and reads finite numbers, and one shorter than a segment reads its
      coherences 0; a pair with either variable hidden reads 0, its flag 0.
    * The registry and the columns: the set is named, versioned and flagged, chosen like any; the columns of several
      variables place each pair's numbers, in the experiment's order, after the variables' own and before their
      presence flags; a pair set is refused where there is no pair to read.
    * On the card: the set holds no more of the card a frame of a recording than the generic set does.

The card's tests are marked for the card. Nothing here writes a file.
"""
import functools
import math

import numpy as np
import pytest
import scipy.signal
import torch

from core import config
from core.experiments import read_experiment
from core.SBI import between_set, design_draws, generic_set, memory, set_simulation
from core.SBI import statistic_sets as sets

ON_THE_CARD = pytest.param("cuda", marks=pytest.mark.gpu)

# The set's definitions, restated here for the references: frequencies in cycles a frame, lags in frames.
SEGMENT, STEP = 256, 128
EDGES = np.geomspace(1e-3, 0.5, 13)[3:]          # the generic set's band edges, from its fourth band's lower one
LAGS = (-64, -16, -4, -1, 0, 1, 4, 16, 64)
# Each band's bins of a segment, [first, past): every band holds at least one; the Nyquist bin, 128, is in none.
BINS = ((2, 3), (3, 4), (4, 6), (6, 10), (10, 17), (17, 28), (28, 46), (46, 77), (77, 128))
COHERENCE = tuple(f"coherence_{i:02d}" for i in range(1, 10))
XCORR = ("xcorr_m64", "xcorr_m16", "xcorr_m4", "xcorr_m1", "xcorr_0", "xcorr_1", "xcorr_4", "xcorr_16", "xcorr_64")
NAMES = COHERENCE + XCORR + ("both_kept",)
FLAG = NAMES.index("both_kept")
WELCH = dict(fs=1.0, window="hann", nperseg=SEGMENT, noverlap=SEGMENT - STEP, detrend="constant",
             scaling="density")


def _bits(t):
    """A float32 tensor's bits, so that NaN compares equal to the same NaN."""
    return t.detach().cpu().contiguous().view(torch.int32)


def _between(first, second, device="cpu", frame_interval=1.0):
    """The between set's numbers of a batch of pairs, through the set's own call: (rows, 19) in the recordings'
    precision's float32, as a tensor on ``device``."""
    first = torch.as_tensor(np.asarray(first) if not isinstance(first, torch.Tensor) else first).to(device)
    second = torch.as_tensor(np.asarray(second) if not isinstance(second, torch.Tensor) else second).to(device)
    got = between_set.compute(sets.SetInput(first, frame_interval), sets.SetInput(second, frame_interval))
    assert got.dtype == torch.float32 and got.device == first.device and got.shape == (first.shape[0], len(NAMES))
    return got


def _numbers(first, second, device="cpu"):
    return _between(first, second, device).cpu().double().numpy()


# ── the recordings ──────────────────────────────────────────────────────────────────────────────────────────────────
def _ou(n, a, rng, size=None):
    shape = (n,) if size is None else (size, n)
    return scipy.signal.lfilter([1.0], [1.0, -a], rng.standard_normal(shape), axis=-1)


def _noisy_sinusoid(n, f, diffusion, noise, rng):
    phase = np.cumsum(2 * np.pi * f + diffusion * rng.standard_normal(n))
    return np.cos(phase) + noise * rng.standard_normal(n)


def _kinds(n, seed):
    """Pairs of four kinds, float64, as (first, second), each (4, n): an Ornstein-Uhlenbeck process and its low-passed,
    delayed copy in noise (coherent in the low bands, less so above); a noisy oscillation and an open probability read
    off it through a logistic, in noise (a nonlinear coupling); two independent noises; and a process and its delayed
    copy, scaled and offset, in noise."""
    rng = np.random.default_rng(seed)
    ou = _ou(n + 8, 0.95, rng)
    lowpassed = scipy.signal.lfilter([0.2], [1.0, -0.8], ou)
    oscillation = _noisy_sinusoid(n, 0.02, 0.05, 0.3, rng)
    gated = 1 / (1 + np.exp(-2 * oscillation)) + 0.05 * rng.standard_normal(n)
    other = _ou(n + 4, 0.8, rng)
    first = np.stack([ou[8:], oscillation, rng.standard_normal(n), other[4:]])
    second = np.stack([lowpassed[5:n + 5] + 0.3 * rng.standard_normal(n), gated, rng.standard_normal(n),
                       3.0 + 0.5 * other[:n] + 0.2 * rng.standard_normal(n)])
    return first, second


# ── the references ──────────────────────────────────────────────────────────────────────────────────────────────────
def _standardised(x):
    """Each row less its mean over its population standard deviation, in float64."""
    x = np.asarray(x, dtype=np.float64)
    z = x - x.mean(axis=-1, keepdims=True)
    return z / z.std(axis=-1, keepdims=True)


def _reference_spectra(first, second):
    """scipy's one-sided Welch density estimates of the pair standardised, each summed over each band's bins: the two
    auto-spectra and the cross-spectrum, (rows, 9) each, the cross-spectrum complex (conj(X) Y, scipy's)."""
    zx, zy = _standardised(first), _standardised(second)
    f, pxy = scipy.signal.csd(zx, zy, **WELCH)
    _, pxx = scipy.signal.welch(zx, **WELCH)
    _, pyy = scipy.signal.welch(zy, **WELCH)
    assert np.allclose(f, np.arange(SEGMENT // 2 + 1) / SEGMENT)
    for (lo, hi), (first_bin, past) in zip(zip(EDGES[:-1], EDGES[1:]), BINS):
        assert np.flatnonzero((f >= lo) & (f < hi)).tolist() == list(range(first_bin, past))
    summed = [np.stack([p[..., a:b].sum(axis=-1) for a, b in BINS], axis=-1) for p in (pxx, pyy, pxy)]
    return summed[0], summed[1], summed[2]


def _reference_coherence(first, second):
    xx, yy, xy = _reference_spectra(first, second)
    return np.abs(xy) ** 2 / (xx * yy)


def _reference_xcorr(first, second):
    """numpy's correlate of the pair less its means at each lag (the second read ``lag`` frames after the first), over
    the root of the product of their sums of squares; 0 at a lag of the recording's length or more."""
    x = np.asarray(first, dtype=np.float64)
    y = np.asarray(second, dtype=np.float64)
    out = np.zeros((x.shape[0], len(LAGS)))
    n = x.shape[1]
    for r in range(x.shape[0]):
        a, b = x[r] - x[r].mean(), y[r] - y[r].mean()
        full = np.correlate(b, a, mode="full")          # full[n - 1 + lag] = sum over t of a[t] b[t + lag]
        for j, lag in enumerate(LAGS):
            if abs(lag) < n:
                out[r, j] = full[n - 1 + lag] / math.sqrt(np.sum(a * a) * np.sum(b * b))
    return out


def _segments(n):
    return (n - SEGMENT) // STEP + 1 if n >= SEGMENT else 0


# ── each formula against its reference ──────────────────────────────────────────────────────────────────────────────
def test_each_bands_coherence_is_the_float64_references_band_averaged_spectra():
    """The module run in float64 on pairs of each kind at 1,000, 10,000 and 60,000 frames, against scipy's Welch
    estimates: the bands, their bins and the segments are as stated; each band's two auto-spectra and its
    cross-spectrum (``between_set.spectra``) are scipy's summed over the band's bins, and its coherence their ratio,
    |Sxy|^2 / (Sxx Syy); in the two bands of one bin (bins 2 and 3) the coherence is scipy's per bin.

    Tolerance: 1e-9 of each spectrum (the cross-spectrum's parts of the root of the two auto-spectra's product, which
    they cannot exceed), and 1e-9 in a coherence. Both sides are float64: the module's FFT is numpy's and scipy's its
    own, and the two sum over segments and bins in other orders, each term carrying about 1e-16 of the band's power
    (measured, 1e-15 apart in a spectrum and in a coherence); a wrong bin, window, detrending or scaling moves a band by
    more than 1e-3 of itself. The bands are the generic set's own from its fourth, and the lags 0 and some of its
    autocorrelation's, each way."""
    assert between_set.BANDS == tuple(zip(EDGES[:-1], EDGES[1:])) and between_set.LAGS == LAGS
    assert between_set.NAMES == NAMES and (between_set.SEGMENT, between_set.STEP) == (SEGMENT, STEP)
    assert between_set.BINS == BINS and np.array_equal(generic_set._BAND_EDGES[3:], EDGES)
    assert {abs(lag) for lag in LAGS if lag} <= set(generic_set._ACF_LAGS)
    for n in (1000, 10000, 60000):
        first, second = _kinds(n, seed=n + 1)
        xx, yy, xy = _reference_spectra(first, second)
        got = between_set.spectra(sets.SetInput(torch.as_tensor(first), 1.0),
                                  sets.SetInput(torch.as_tensor(second), 1.0))
        assert all(part.dtype == torch.float64 and part.shape == (4, 9) for part in got), n
        scale = np.sqrt(xx * yy)
        np.testing.assert_allclose(got.xx.numpy(), xx, rtol=1e-9, atol=0, err_msg=f"Sxx at {n}")
        np.testing.assert_allclose(got.yy.numpy(), yy, rtol=1e-9, atol=0, err_msg=f"Syy at {n}")
        assert np.all(np.abs(got.xy_real.numpy() - xy.real) <= 1e-9 * scale), n
        assert np.all(np.abs(got.xy_imag.numpy() - xy.imag) <= 1e-9 * scale), n
        want = np.abs(xy) ** 2 / (xx * yy)
        computed = _float64_coherence(first, second)
        assert np.all(np.abs(computed - want) <= 1e-9), n
        _, per_bin = scipy.signal.coherence(_standardised(first), _standardised(second),
                                            **{key: value for key, value in WELCH.items() if key != "scaling"})
        assert np.all(np.abs(computed[:, :2] - per_bin[:, [2, 3]]) <= 1e-9), n
        returned = _numbers(first, second)[:, :9]      # the call's float32, the float64 coherence rounded once
        assert np.all(np.abs(returned - computed) <= 6e-8 * np.maximum(computed, 1e-30)), n
        assert np.all((returned >= 0) & (returned <= 1)), n


def _float64_coherence(first, second):
    """The module's coherence in float64, before it is rounded to the float32 a call returns: its spectra's ratio."""
    got = between_set.spectra(sets.SetInput(torch.as_tensor(first), 1.0),
                              sets.SetInput(torch.as_tensor(second), 1.0))
    return ((got.xy_real ** 2 + got.xy_imag ** 2) / (got.xx * got.yy)).numpy()


def test_each_lags_cross_correlation_is_numpys_correlate_normalised():
    """The module run in float64 on pairs of each kind at 40 (shorter than the two longest lags, which read 0 there),
    1,000, 10,000 and 60,000 frames: each lag's number is numpy's correlate of the pair less its means at that lag over
    the root of the product of their sums of squares, a positive lag reading the second variable after the first.

    Tolerance: 1e-11. Both sides are float64 sums of up to 60,000 products of order 1 each way, taken in other orders
    (the module's in windows of 64 after the recordings are standardised, numpy's at once), each product carrying
    about 1e-16 of itself, 6e-12 apart if every rounding fell one way (measured, 7e-16); a lag read one frame off moves
    a process's number by more than 1e-3."""
    for n in (40, 1000, 10000, 60000):
        first, second = _kinds(n, seed=n + 3)
        x = torch.as_tensor(first)
        got = between_set.compute(sets.SetInput(x, 1.0), sets.SetInput(torch.as_tensor(second), 1.0))
        want = _reference_xcorr(first, second)
        assert np.all(np.abs(_float64_xcorr(first, second) - want) <= 1e-11), n
        assert np.all(np.abs(got.double().numpy()[:, 9:18] - want) <= 1e-6), n   # rounded to the float32 returned
        if n == 40:
            assert np.all(want[:, [0, 8]] == 0) and np.all(got.numpy()[:, [9, 17]] == 0)


def _float64_xcorr(first, second):
    """The module's cross-correlation in float64, before it is rounded to the float32 a call returns."""
    return between_set.cross_correlation(sets.SetInput(torch.as_tensor(first), 1.0),
                                         sets.SetInput(torch.as_tensor(second), 1.0)).numpy()


# ── known answers ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_two_independent_noises_read_coherence_near_0_within_the_bias_at_the_segments_used():
    """Independent white noises, 400 pairs of 1,000 frames and 200 of 10,000. A coherence averaged over n independent
    complex samples of two independent noises is Beta(1, n - 1), of mean 1/n: never 0 at a finite count, its bias.
    A band holds the segments' count K times its bins' count B of samples, not all independent: segments overlapping by
    half under a Hann window are nearly so (their power estimates correlate by 1/36), and every other one is wholly
    so; a Hann window's neighbouring bins correlate by 4/9 in power, and bins two apart by 1/36. So the samples
    independent of each other lie between ceil(K/2) ceil(B/2) and K B, and each band's mean coherence lies between
    1/(K B) and 1/(ceil(K/2) ceil(B/2)), within four standard errors of the mean over the pairs: at 1,000 frames
    (6 segments) from 1/6 to 1/3 in the bands of one bin, at 10,000 (77) from 1/77 to 1/39 there and from 2.5e-4 to
    9.9e-4 in the widest band (51 bins). At 10,000 frames every band reads below 0.03. Each lag's cross-correlation is
    0 within four standard errors, 1/sqrt(N) each over the root of the pairs. Measured: 0.16 and 0.17 in the bands of
    one bin at 1,000 frames, 0.014 and 0.016 at 10,000, and 4.3e-4 in the widest band at 10,000, every band within its
    bounds; the lags within 2.5 standard errors of 0."""
    rng = np.random.default_rng(101)
    for n, rows in ((1000, 400), (10000, 200)):
        first, second = rng.standard_normal((rows, n)), rng.standard_normal((rows, n))
        got = _numbers(first.astype(np.float32), second.astype(np.float32))
        k = _segments(n)
        assert k == {1000: 6, 10000: 77}[n]
        for band, (a, b) in enumerate(BINS):
            bins = b - a
            mean = got[:, band].mean()
            error = got[:, band].std() / math.sqrt(rows)
            least, most = 1 / (k * bins), 1 / (math.ceil(k / 2) * math.ceil(bins / 2))
            assert least - 4 * error <= mean <= most + 4 * error, (n, band, mean, least, most, error)
            if n == 10000:
                assert mean < 0.03, (band, mean)
        for j in range(9):
            assert abs(got[:, 9 + j].mean()) <= 4 / math.sqrt(n * rows), (n, LAGS[j], got[:, 9 + j].mean())


TAPS = (1.0, 0.3, 0.1)


def _filtered(n, rng):
    """Three white noises of n frames and each through the filter ``TAPS``, y(t) = x(t) + 0.3 x(t - 1) + 0.1 x(t - 2),
    the filter reading the noise's frames before the first too."""
    noise = rng.standard_normal((3, n + 2))
    return noise[:, 2:], scipy.signal.lfilter(TAPS, [1.0], noise, axis=-1)[:, 2:]


def test_a_noise_and_its_linear_filter_read_coherence_near_1_and_the_filters_phase_in_the_cross_spectrum():
    """A white noise and the noise through the filter h = (1, 0.3, 0.1), whose response is H(f) = 1 + 0.3 exp(-2 pi i
    f) + 0.1 exp(-4 pi i f), and that filtered noise times 1.5 plus 7, at 1,000 and 10,000 frames. In the noiseless
    limit each segment's transform of the second is H times the first's at each bin, so a band's sums are Sxy = sum
    H(f_k) Sxx(f_k) and Syy = sum |H(f_k)|^2 Sxx(f_k) over its bins, and its coherence |sum H Sxx|^2 / (sum |H|^2 Sxx
    sum Sxx): 1 where H is constant over the band, and less, by the Cauchy-Schwarz inequality, as much as H varies
    over it. This H is smooth: every band reads above 0.99, the widest the least (measured, 0.9921 at 1,000 frames).
    Each band's coherence is that answer within 5e-4 (the window tapers each segment and the filter reads the frames
    before the segment, so that the second's segment is not exactly H times the first's; measured, within 7.3e-5), and
    the phase of its cross-spectrum the phase of sum H Sxx within 0.01 rad (measured, within 1.5e-3), Sxx scipy's own
    per bin. The filtered noise scaled and offset reads the same, and the numbers the set returns, in float32, read
    every band's coherence above 0.99 too."""
    rng = np.random.default_rng(103)
    k = np.arange(SEGMENT // 2 + 1)
    response = np.polyval(np.array(TAPS)[::-1], np.exp(-2j * np.pi * k / SEGMENT))
    for n in (1000, 10000):
        noise, filtered = _filtered(n, rng)
        _f, pxx = scipy.signal.welch(_standardised(noise), **WELCH)
        across = np.stack([(response[a:b] * pxx[:, a:b]).sum(axis=-1) for a, b in BINS], axis=-1)
        within = np.stack([(np.abs(response[a:b]) ** 2 * pxx[:, a:b]).sum(axis=-1) for a, b in BINS], axis=-1)
        alone = np.stack([pxx[:, a:b].sum(axis=-1) for a, b in BINS], axis=-1)
        answer = np.abs(across) ** 2 / (within * alone)
        assert np.all(answer > 0.99), (n, answer.min())
        for second in (filtered, 1.5 * filtered + 7.0):
            got = between_set.spectra(sets.SetInput(torch.as_tensor(noise), 1.0),
                                      sets.SetInput(torch.as_tensor(second), 1.0))
            coherence = ((got.xy_real ** 2 + got.xy_imag ** 2) / (got.xx * got.yy)).numpy()
            assert np.all(np.abs(coherence - answer) <= 5e-4), (n, np.abs(coherence - answer).max())
            phase = np.arctan2(got.xy_imag.numpy(), got.xy_real.numpy())
            difference = np.angle(np.exp(1j * (phase - np.angle(across))))
            assert np.all(np.abs(difference) <= 0.01), (n, np.abs(difference).max())
            assert np.all(_numbers(noise.astype(np.float32), second.astype(np.float32))[:, :9] > 0.99), n


def test_a_delayed_copy_peaks_at_its_delay():
    """A white noise and its copy delayed by d frames, the second reading the first d frames later (d of 1, 4, 16 and
    64, and -4, the copy read earlier), at 1,000 and 10,000 frames: the cross-correlation is largest at the lag d, where
    it reads the frames the two share, 1 - |d|/N, within 5/sqrt(N); at every other lag it is 0 within 5/sqrt(N), five
    times the standard error of a correlation of N frames of white noise (measured, 3.2/sqrt(N) at most, and the peak
    within 0.3/sqrt(N) of its value). A noise and itself read 1 at lag 0 and a coherence of 1 in every band."""
    rng = np.random.default_rng(107)
    for n in (1000, 10000):
        for d in (1, 4, 16, 64, -4):
            source = rng.standard_normal((2, n + abs(d)))
            if d > 0:
                first, second = source[:, d:], source[:, :n]          # second[t] = first[t - d]
            else:
                first, second = source[:, :n], source[:, -d:]         # second[t] = first[t + |d|]
            got = _numbers(first.astype(np.float32), second.astype(np.float32))[:, 9:18]
            at = LAGS.index(d)
            assert np.all(np.argmax(got, axis=1) == at), (n, d, got)
            assert np.all(np.abs(got[:, at] - (1 - abs(d) / n)) <= 5 / math.sqrt(n)), (n, d, got[:, at])
            others = np.delete(got, at, axis=1)
            assert np.all(np.abs(others) <= 5 / math.sqrt(n)), (n, d, others)
        same = rng.standard_normal((2, n)).astype(np.float32)
        got = _numbers(same, same)
        assert np.allclose(got[:, 9 + LAGS.index(0)], 1.0, atol=1e-6) and np.allclose(got[:, :9], 1.0, atol=1e-6)


# ── properties ──────────────────────────────────────────────────────────────────────────────────────────────────────
# Each number's largest deviation in float32 from the float64 reference, as the suite allows it: about ten times the
# largest measured on the kinds of pairs above at 1,000, 10,000 and 60,000 frames, on the processor and on the card
# (``test_float32_on_the_card_is_the_float64_reference_within_its_tolerance`` gives the measurement).
COHERENCE_TOLERANCE = 5e-6
XCORR_TOLERANCE = 1e-6


def test_the_numbers_do_not_move_with_either_recordings_offset_or_scale():
    """Pairs of each kind, each recording standardised, then either recording, or both, put in float32 at scale *
    (z + offset), scales 1e-20, 1 and 1e20 (whose squares leave float32's range) and offsets 0 and 1e3: every number
    finite, the flag 1, and within its float32 tolerance of the pair at scale 1 and offset 0, and at the offset of 1e3
    within 5e-5 more: a float32 near 1e3 spreads holds each frame only to within half of 2^-14, 3e-5 of the spread, a
    noise of that size added to the recording, which moves a band's coherence by as much at most where the band holds
    as little of the pair's power as that noise does (measured, 7.4e-6 in a coherence and 7.2e-7 in a correlation at
    the offset of 1e3, and 3e-7 and 2.4e-7 at the scales alone)."""
    first, second = (_standardised(one) for one in _kinds(10000, seed=109))
    want = _numbers(first.astype(np.float32), second.astype(np.float32))
    for offset in (0.0, 1e3):
        for scale in (1e-20, 1.0, 1e20):
            more = 0.0 if offset == 0 else 5e-5
            moved = (scale * (first + offset)).astype(np.float32), (scale * (second + offset)).astype(np.float32)
            for got in (_numbers(moved[0], second.astype(np.float32)), _numbers(first.astype(np.float32), moved[1]),
                        _numbers(*moved)):
                assert np.all(np.isfinite(got)) and np.all(got[:, FLAG] == 1), (offset, scale)
                assert np.all(np.abs(got[:, :9] - want[:, :9]) <= COHERENCE_TOLERANCE + more), (offset, scale)
                assert np.all(np.abs(got[:, 9:18] - want[:, 9:18]) <= XCORR_TOLERANCE + more), (offset, scale)


def _with_edges(first, second):
    """The pairs, then a pair whose first is constant and one whose second holds a NaN."""
    n = first.shape[1]
    spoiled = second[:1] * np.where(np.arange(n) == n // 2, np.nan, 1.0)
    return (np.concatenate([first, np.full((1, n), 3.0), first[:1]]),
            np.concatenate([second, second[:1], spoiled]))


@pytest.mark.parametrize("device", ["cpu", ON_THE_CARD])
def test_a_recording_reads_the_same_numbers_whatever_is_read_beside_it(device):
    """Bit for bit, against the whole batch: each pair alone, each half of the batch, and the batch held time-major (a
    (frames, rows) block handed over transposed, as a simulator's frame-major output is), at 1,000, 10,000 and 60,000
    frames, a pair with a constant trace and one with a frame that is not finite among them; and 1,024 pairs of 1,000
    frames against their halves of 512 and some of their rows alone, the cut a halved sub-batch makes."""
    for n in (1000, 10000, 60000):
        first, second = _with_edges(*_kinds(n, seed=113 + n))
        x = torch.as_tensor(first.astype(np.float32)).to(device)
        y = torch.as_tensor(second.astype(np.float32)).to(device)
        whole = _bits(_between(x, y))
        for i in range(x.shape[0]):
            assert torch.equal(_bits(_between(x[i:i + 1], y[i:i + 1]))[0], whole[i]), (n, i)
        half = x.shape[0] // 2
        halves = torch.cat([_bits(_between(x[:half], y[:half])), _bits(_between(x[half:], y[half:]))])
        assert torch.equal(halves, whole), n
        x_major, y_major = x.t().contiguous().t(), y.t().contiguous().t()
        assert not x_major.is_contiguous()
        assert torch.equal(_bits(_between(x_major, y_major)), whole), n
    rng = np.random.default_rng(127)
    x = torch.as_tensor(_ou(1000, 0.9, rng, size=1024).astype(np.float32)).to(device)
    y = torch.as_tensor((0.5 * x.cpu().numpy() + rng.standard_normal((1024, 1000))).astype(np.float32)).to(device)
    whole = _bits(_between(x, y))
    halves = torch.cat([_bits(_between(x[:512], y[:512])), _bits(_between(x[512:], y[512:]))])
    assert torch.equal(halves, whole)
    for i in (0, 1, 511, 512, 1023):
        assert torch.equal(_bits(_between(x[i:i + 1], y[i:i + 1]))[0], whole[i]), i


@pytest.mark.parametrize("device", ["cpu", ON_THE_CARD])
def test_float32_on_the_card_is_the_float64_reference_within_its_tolerance(device):
    """Pairs of each kind at 1,000, 10,000 and 60,000 frames, put in float32 and read on ``device``, against the float64
    references (scipy's and numpy's, above): each coherence within 5e-6 and each cross-correlation within 1e-6, the
    flag 1 on both sides.

    Why these tolerances: the recordings are rounded to float32 on both sides, and what is left is the module's own
    float32 arithmetic. Each bin of a segment's float32 transform carries the FFT's rounding, about 1e-7 of the
    segment's power, so that a band holding a share s of it reads its spectra to about 1e-7/s of themselves, and its
    coherence to as much; each sum over the segments and the bins is taken in float32 windows of 64, about 1e-7 more. A
    cross-correlation is a sum over the frames of float32 products of the recordings standardised in float32, each
    rounded to about 6e-8 of itself, taken in float32 windows of 64 and then in double: some 1e-7 is its error.
    Measured, the largest deviations were 5.3e-7 in a coherence (4.2e-7 on the processor) and 1.0e-7 in a
    cross-correlation; each tolerance is about ten times its largest, as the generic set's are."""
    for n in (1000, 10000, 60000):
        first, second = _kinds(n, seed=131 + n)
        got = _numbers(first.astype(np.float32), second.astype(np.float32), device)
        assert np.all(got[:, FLAG] == 1), n
        coherence = np.abs(got[:, :9] - _reference_coherence(first.astype(np.float32), second.astype(np.float32)))
        xcorr = np.abs(got[:, 9:18] - _reference_xcorr(first.astype(np.float32), second.astype(np.float32)))
        assert np.all(coherence <= COHERENCE_TOLERANCE), (device, n, coherence.max(axis=0))
        assert np.all(xcorr <= XCORR_TOLERANCE), (device, n, xcorr.max(axis=0))


# ── edges ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def _columns(variables=("x", "p")):
    return sets.columns_of((sets.choose("generic"), sets.choose("between")), variables)


def _reduced(first, second, kept):
    """A batch of pairs reduced as the set simulation call reduces a group (``set_simulation.reduce_group``), the
    generic set read on each variable and the between set on the pair, on the processor: the group."""
    traces = torch.as_tensor(np.stack([first, second], axis=1).astype(np.float32))
    n, _variables, frames = traces.shape
    columns = _columns()
    return set_simulation.reduce_group(
        traces, torch.zeros((n, 0, frames)), torch.full((n, 2, 2), math.nan, dtype=torch.float64),
        kept=torch.as_tensor(kept), rows=torch.arange(n), slots=torch.zeros(n, dtype=torch.int64), frame_interval=1.0,
        statistics=functools.partial(sets.compute, columns.chosen), columns=columns), columns


def test_a_constant_trace_reads_numbers_that_are_not_finite_and_its_row_is_left_out():
    """A pair whose first, second or both are constant (at 0, -2.5, 3 and 1e3, whose float32 mean is not its value),
    beside a pair that is not: the constant pairs' rows are all NaN, the flag among them (a coherence and a correlation
    of a recording that does not move are 0/0); the other pair reads its own numbers, bit for bit. Reduced as the set
    call reduces a group, both variables kept, the constant pairs are not finite and the trainer leaves them out; with
    the constant variable hidden the pair's numbers are 0 and the recording is finite."""
    n = 1000
    first, second = _kinds(n, seed=137)
    for value in (0.0, -2.5, 3.0, 1e3):
        flat = np.full(n, value)
        x = np.stack([flat, first[0], flat, first[1]])
        y = np.stack([second[0], flat, flat, second[1]])
        got = _between(x.astype(np.float32), y.astype(np.float32))
        assert bool(torch.isnan(got[:3]).all()), value
        assert torch.equal(_bits(got[3]), _bits(_between(x[3:].astype(np.float32), y[3:].astype(np.float32))[0]))
        group, columns = _reduced(x, y, np.ones((4, 2), dtype=bool))
        pair = slice(2 * 73, 2 * 73 + len(NAMES))
        assert columns.names[pair] == tuple(f"x-p:{name}" for name in NAMES)
        assert group.finite.tolist() == [False, False, False, True], value
        assert bool(torch.isnan(group.statistics[:3, pair]).all())
        hidden, _columns_again = _reduced(x, y, np.array([[False, True], [True, False], [True, True], [True, True]]))
        assert hidden.finite.tolist() == [True, True, False, True], value
        assert not bool(hidden.statistics[:2, pair].any())


@pytest.mark.parametrize("device", ["cpu", ON_THE_CARD])
def test_a_trace_holding_a_non_finite_frame_reads_numbers_that_are_not_finite(device):
    """A NaN, an infinity or a negative infinity in one frame of the first recording, or of the second: that pair's
    row all NaN, the flag among it; its neighbours the numbers they have beside a finite pair in its place, bit for
    bit."""
    n = 2000
    first, second = _kinds(n, seed=139)
    for bad_value in (np.nan, np.inf, -np.inf):
        for spoil_first in (True, False):
            bad_first, bad_second = first.copy(), second.copy()
            (bad_first if spoil_first else bad_second)[1, n // 3] = bad_value
            got = _between(bad_first.astype(np.float32), bad_second.astype(np.float32), device)
            assert bool(torch.isnan(got[1]).all()), (bad_value, spoil_first)
            clean = _between(first.astype(np.float32), second.astype(np.float32), device)
            assert torch.equal(_bits(got[[0, 2, 3]]), _bits(clean[[0, 2, 3]])), (bad_value, spoil_first)


@pytest.mark.parametrize("device", ["cpu", ON_THE_CARD])
def test_the_shortest_recording_of_the_grid_reads_finite_numbers(device):
    """The development family's grid of lengths opens at 1,000 frames (its box of lengths from 1 s, at frames of 1
    ms). Its recordings hold six segments of 256 frames, 128 apart: at least the five the bias needs, so that two
    independent noises read a band of one bin at a coherence of 1/3 at most on average (below one, from the count of
    independent segments, ceil(K/2)), where one or two segments would read it near 1 or 1/2 for any pair. There, pairs
    of every kind, and of a noisy oscillation and its open probability driven at a tone, read finite numbers, each
    coherence from 0 to 1 and each correlation from -1 to 1, the flag 1. A recording shorter than a segment, as other
    families' shortest may be (240 and 255 frames, and 4, the fewest the set reads), reads its coherences 0 and its
    correlations finite: no segment, no coherence measured."""
    experiment = read_experiment(config.experiments_folder("HAIRBUNDLEGATINGSPRING3D") / "development-two.json")
    shortest = design_draws.length_grid(experiment.family.length, experiment.frame_interval)[0]
    assert shortest == 1000 and _segments(shortest) == 6 >= 5
    first, second = _kinds(shortest, seed=149)
    t = np.arange(shortest) * experiment.frame_interval
    driven = np.sin(2 * np.pi * 31.64 * t) + 0.2 * np.random.default_rng(151).standard_normal(shortest)
    first = np.concatenate([first, driven[None]])
    second = np.concatenate([second, (1 / (1 + np.exp(-3 * driven)))[None]])
    got = _numbers(first.astype(np.float32), second.astype(np.float32), device)
    assert np.all(np.isfinite(got)) and np.all(got[:, FLAG] == 1)
    assert np.all((got[:, :9] >= 0) & (got[:, :9] <= 1)) and np.all(np.abs(got[:, 9:18]) <= 1 + 1e-6)
    for n in (255, 240, 4):
        first, second = _kinds(max(n, 8), seed=157 + n)
        got = _numbers(first[:, :n].astype(np.float32), second[:, :n].astype(np.float32), device)
        assert np.all(np.isfinite(got)) and np.all(got[:, :9] == 0) and np.all(got[:, FLAG] == 1), n
    with pytest.raises(ValueError, match="at least 4 frames"):
        _between(np.zeros((1, 3), np.float32), np.ones((1, 3), np.float32))


def test_a_pair_with_one_variable_hidden_reads_0_and_its_flag_0():
    """Laid out in the columns of two variables (``statistic_sets.compute_columns``), the generic set on each and the
    between set on the pair: where both are kept, the pair reads the between set's numbers, bit for bit, its flag 1;
    where either is hidden, every number of the pair is 0 and its flag 0, whatever the hidden variable's recording
    holds (a constant one, one with a frame that is not finite), and the row is finite. Of three variables, each of the
    three pairs reads 0 where either of its own is hidden, and its numbers where both are kept."""
    n = 1000
    first, second = _kinds(n, seed=163)
    second[0] = 3.0
    second[1, 10] = np.nan
    x, p = (torch.as_tensor(one.astype(np.float32)) for one in (first, second))
    columns = _columns()
    kept = torch.tensor([[True, False], [True, False], [True, True], [False, True]])
    got = sets.compute_columns(columns, [sets.SetInput(x, 1.0), sets.SetInput(p, 1.0)], kept)
    pair = slice(146, 146 + len(NAMES))
    assert bool(torch.isfinite(got).all())
    assert not bool(got[[0, 1, 3], pair].any())
    assert torch.equal(_bits(got[2, pair]), _bits(_between(x, p)[2])) and float(got[2, 146 + FLAG]) == 1.0
    assert columns.flags[146 + FLAG] == 146 + FLAG and all(columns.flags[146 + i] == 146 + FLAG for i in range(18))
    q = torch.as_tensor(_kinds(n, seed=167)[0].astype(np.float32))
    three = _columns(("x", "p", "q"))
    inputs = [sets.SetInput(one, 1.0) for one in (x, p, q)]
    kept = torch.tensor([[True, True, True], [True, False, True], [False, True, True], [True, True, False]])
    got = sets.compute_columns(three, inputs, kept)
    for j, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
        block = slice(3 * 73 + j * len(NAMES), 3 * 73 + (j + 1) * len(NAMES))
        both = kept[:, a] & kept[:, b]
        want = _between((x, p, q)[a], (x, p, q)[b])
        assert torch.equal(_bits(got[both, block]), _bits(want[both])), (a, b)
        assert not bool(got[~both, block].any()), (a, b)


# ── the registry and the columns ────────────────────────────────────────────────────────────────────────────────────
def test_the_between_set_carries_its_name_version_names_flags_and_groups():
    """The registry holds it as ``between``, version 1, a set of pairs (the other sets are not), its 19 names, its
    flag marking every number, and its two groups; chosen whole or in part as any set is, a flag coming with what it
    marks."""
    between = between_set.BETWEEN
    assert sets.SETS["between"] is between and list(sets.SETS) == ["generic", "features", "between"]
    assert (between.name, between.version, between.pairs, between.names) == ("between", 1, True, NAMES)
    assert not sets.GENERIC.pairs and not sets.FEATURES.pairs
    assert between.flags == {"both_kept": COHERENCE + XCORR}
    assert between.groups == {"coherence": COHERENCE, "cross_correlation": XCORR}
    assert sets.choose("between").names == NAMES
    assert sets.choose("between", ["cross_correlation"]).names == XCORR + ("both_kept",)
    assert sets.choose("between", ["coherence_03"]).names == ("coherence_03", "both_kept")


def test_the_columns_place_each_pairs_numbers_after_the_variables_own_in_the_experiments_order():
    """Of three variables a, b and c, the generic set's acf_1 on each and the between set's coherence on each pair: each
    variable's number, a's, b's and c's, named with its variable; then each pair's, (a, b), (a, c), (b, c), named with
    the pair (``a-b:coherence_01``), each marked by the pair's own flag; then the presence flags, each its own. A part a
    choice a variable, then a part a pair set a pair (``numbers:between@a-b``), then the presence flags. Computed, each
    pair's block is the between set's of its two recordings, the first the earlier in the experiment's order."""
    chosen = (sets.choose("generic", ["acf_1"]), sets.choose("between", ["coherence"]))
    columns = sets.columns_of(chosen, ("a", "b", "c"))
    assert columns.chosen == chosen[:1] and columns.pairs == chosen[1:]
    pair_names = COHERENCE + ("both_kept",)
    assert columns.names == (("a:acf_1", "b:acf_1", "c:acf_1")
                             + tuple(f"{pair}:{name}" for pair in ("a-b", "a-c", "b-c") for name in pair_names)
                             + ("a:presence", "b:presence", "c:presence"))
    assert columns.width == 3 + 3 * 10 + 3 == len(columns.flags)
    presence = 33
    want = [presence, presence + 1, presence + 2]
    for j in range(3):
        start = 3 + 10 * j
        want += [start + 9] * 10
    want += [presence, presence + 1, presence + 2]
    assert list(columns.flags) == want
    assert columns.parts == (("numbers:generic@a", 1), ("numbers:generic@b", 1), ("numbers:generic@c", 1),
                             ("numbers:between@a-b", 10), ("numbers:between@a-c", 10), ("numbers:between@b-c", 10),
                             ("presence", 3))
    recordings = [torch.as_tensor(_kinds(1000, seed=170 + k)[k % 2].astype(np.float32)) for k in range(3)]
    got = sets.compute_columns(columns, [sets.SetInput(one, 1.0) for one in recordings],
                               torch.ones((4, 3), dtype=torch.bool))
    places = list(chosen[1].columns)
    for j, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
        want = _between(recordings[a], recordings[b])[:, places]
        assert torch.equal(_bits(got[:, 3 + 10 * j:13 + 10 * j]), _bits(want)), (a, b)
    assert bool((got[:, 33:] == 1).all())


def test_a_pair_set_is_refused_where_it_cannot_be_read():
    """The between set reads a pair: computed as a set of one variable's recordings, or laid out on one variable, it is
    a ValueError, and so is a set of pairs with a number no flag of its own marks (a pair's numbers are 0 where either
    variable is hidden, which only a flag of the pair can say); so are a pair whose recordings are not the same rows
    and frames on one device in one precision, and a TypeError one that is not two ``SetInput``s."""
    x = sets.SetInput(torch.zeros((2, 1000)), 1.0)
    with pytest.raises(ValueError, match="pair"):
        sets.compute([sets.choose("between")], x)
    with pytest.raises(ValueError, match="pair"):
        sets.columns_of((sets.choose("generic"), sets.choose("between")), ("x",))
    unmarked = sets.StatisticSet(name="unmarked", version=1, names=("a", "b", "flag"), flags={"flag": ("a",)},
                                 groups={}, compute=between_set.compute, pairs=True)
    with pytest.raises(ValueError, match="'b'.*no flag"):
        sets.columns_of((sets.choose("generic"), sets.Chosen(unmarked, (0, 1, 2))), ("x", "p"))
    for other in (torch.zeros((3, 1000)), torch.zeros((2, 999)), torch.zeros((2, 1000), dtype=torch.float64),
                  torch.zeros((2, 1000), device="meta")):
        with pytest.raises(ValueError, match="pair"):
            between_set.compute(x, sets.SetInput(other, 1.0))
    with pytest.raises(TypeError, match="SetInput"):
        between_set.compute(x, torch.zeros((2, 1000)))


# ── on the card ─────────────────────────────────────────────────────────────────────────────────────────────────────
# What the set simulation call counts a sub-batch's reduction at, a frame of a recording, for the two variables of a
# pair: the between set is computed beside no graph and counted by nothing else, so it must fit in it.
_PAIR_COUNT_BYTES_A_FRAME = 2 * set_simulation._REDUCTION_BYTES_A_FRAME


@pytest.mark.gpu
def test_the_between_set_fits_the_reductions_count_of_a_pair_of_variables():
    """The most the between set holds on the card while it computes a batch of pairs, both recordings among it, from
    torch's count of the memory allocated, in bytes a frame of a recording (a pair of variables of one recording): at
    1,024 recordings of 1,000 frames, and at 60,000 frames as many as the card's memory budget holds at that figure, at
    most 1,024, it is no more than what the set simulation call counts the reduction of two variables at, 2 x 24 = 48
    bytes a frame (``beside_bytes``), the one count it is computed inside: the generic set's own figure lives in its
    graphs' pool, which the between set never touches. Measured, about 41 bytes at 1,000 frames and 45 at 10,000 and
    60,000, at 1 to 1,024 recordings."""
    card = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device="cuda").manual_seed(173)
    for n in (1000, 60000):
        rows = 1024
        if n == 60000:
            budget = 4 * memory.sim_memory_budget_elements(card, torch.float32)
            rows = max(1, min(1024, budget // (_PAIR_COUNT_BYTES_A_FRAME * n)))
        torch.cuda.synchronize(card)
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated(card)
        first = torch.randn((rows, n), device=card, generator=generator)
        second = torch.randn((rows, n), device=card, generator=generator).mul_(0.5).add_(first)
        torch.cuda.synchronize(card)
        torch.cuda.reset_peak_memory_stats(card)
        got = between_set.compute(sets.SetInput(first, 1.0), sets.SetInput(second, 1.0))
        torch.cuda.synchronize(card)
        held = (torch.cuda.max_memory_allocated(card) - before) / (rows * n)
        assert bool(torch.isfinite(got).all()) and got.shape == (rows, len(NAMES))
        assert held <= _PAIR_COUNT_BYTES_A_FRAME, (n, rows, held)
        del got, first, second
        torch.cuda.empty_cache()
