"""The statistic sets a posterior can read (core/SBI/statistic_sets.py, the generic set's code in
core/SBI/generic_set.py): the generic set's first 47 numbers against independent float64 references and known answers,
their properties and their edges, today's features through the set, and choosing. Its 26 driven numbers have a suite of
their own (tests/test_driven_numbers.py).

WHAT THESE LOCK DOWN
    * The generic set is version 3: version 2's 47 numbers, bit for bit, then the 26 driven numbers, a group of their
      own, whose flags mark what they flag; chosen without that group it reads version 2's numbers alone.
    * Each of the generic set's 47 numbers equals an independent float64 computation of its definition, written here in
      numpy and scipy, on Ornstein-Uhlenbeck, noisy-sinusoid and skewed recordings of 1,000, 10,000 and 60,000 frames,
      the module run in float64; the flags are equal. The references share nothing with the module but the definitions:
      numpy's own FFT of the zero-padded recording for the spectrum, a direct sum for the autocorrelation, numpy's
      convolution for the smoothed spectrum, scipy.signal.hilbert for the analytic signal, numpy.unwrap for its phase,
      numpy.quantile, numpy.polynomial.hermite_e, numpy.polyfit for the roll-off.
    * Known answers: white noise and an Ornstein-Uhlenbeck process give their spectrum's band fractions and their
      autocorrelation within four sampling errors, and no clear peak; a noisy sinusoid gives its frequency, a clear
      peak, its phase walk's diffusion and a steady envelope; resonances whose lines are from 6 to 130 bins wide at
      10,000 frames, and at 1,000 and 60,000, give their width within 30 % at the median, the width widening with the
      line's; Gaussian samples give Hermite coefficients within four
      sampling errors and a skewed distribution its third; a reversible signal reads no irreversibility and a sawtooth
      does; filtered noise reads a low bicoherence and a quadratically coupled signal a high one, at the pairs the
      coupling makes.
    * Properties: an offset or a scale changes no number beyond float32's resolution, an amplitude of 1e-20 or 1e20
      included, whose squares leave float32's range; a stationary recording's start changes no number beyond its
      sampling error; a batch gives what its rows give one at a time, bit for bit, on the processor and on the card;
      float32 stays within each number's stated tolerance of float64.
    * Edges: a constant recording gives finite numbers with both flags 0; a recording with a frame that is not finite
      gives a row of NaN in either set, its neighbours untouched; a recording with no spectral peak sets the numbers the
      peak's flag marks to 0.
    * Today's features: the set hands over groups A to F and their eight flags as today's code computes them, on the
      recordings' device in float32; on a fixed batch whose rows hold each flag at 0 and at 1, their numbers, version
      1, are pinned bit for bit on the processor, a digest for each group and one for the flags; and computing them
      imports nothing of today's training.
    * Choosing: a subset brings the flags of what it names, a group stands for its names, the sets are joined in the
      order chosen, and an unknown set or name, or an empty choice, is refused, naming the known names, the nearest
      first.
    * The columns of several variables: for one variable the chosen sets' own names, flags, numbers and one part a
      choice; for two, each variable's numbers, its names prefixed with it, then one presence flag a variable, a part
      for each choice on each variable and one for the presence flags; each variable's numbers its sets computed on its
      own recordings, bit for bit, through the sets and, on the card, through the generic set's graphs replaying one
      shape's for both; a number no flag of its set marks marked by its variable's presence flag, and a hidden
      variable's numbers, flags and presence 0; and columns that cannot be laid out refused.
    * On the card: the generic set's two kernels compile and load, and each set runs at the shortest and the longest
      recordings, spontaneous and driven, the longest in as many as the card's memory budget holds, at most 1,024.

The card's tests are marked for the card. Nothing here writes a file.
"""
import hashlib
import logging
import math

import numpy as np
import pytest
import scipy.signal
import torch
from numpy.polynomial import hermite_e

from core.SBI import between_set, memory
from core.SBI import generic_set
from core.SBI import statistic_sets as sets
from core.SBI import statistics, summaries

NAMES = (*(f"band_{i:02d}" for i in range(1, 13)), "peak_freq", "peak_width", "peak_clear", "rolloff",
         *(f"acf_{lag}" for lag in (1, 2, 4, 8, 16, 32, 64, 128)), *(f"hermite_{k}" for k in (3, 4, 5, 6)),
         "quantile_05", "quantile_25", "quantile_50", "quantile_75", "quantile_95",
         "envelope_cv", "inst_freq_spread", "phase_diffusion", "envelope_freq_corr",
         "irreversibility_1", "irreversibility_4", "irreversibility_16",
         "increment_kurtosis_1", "increment_kurtosis_4", "increment_kurtosis_16",
         "bicoherence_peak", "bicoherence_mean", "crossing_cv", "crossings_enough")
FLAGS = ("peak_clear", "crossings_enough")
MARKED_BY_THE_PEAK = ("envelope_cv", "inst_freq_spread", "phase_diffusion", "envelope_freq_corr", "bicoherence_peak")
# The driven numbers, for each tone (two, in order of frequency): at each multiple of its frequency the gain, the
# phase's cosine and sine, and the flag that marks them; then the coherence, which the fundamental's flag marks too.
DRIVEN = tuple(name for c in (1, 2) for name in (
    *(f"tone{c}_{what}_{k}f" for k in (1, 2, 3) for what in ("gain", "phase_cos", "phase_sin", "present")),
    f"tone{c}_coherence"))
DRIVEN_FLAGS = {f"tone{c}_present_{k}f": (*(f"tone{c}_{what}_{k}f" for what in ("gain", "phase_cos", "phase_sin")),
                                          *((f"tone{c}_coherence",) if k == 1 else ()))
                for c in (1, 2) for k in (1, 2, 3)}
ON_THE_CARD = pytest.param("cuda", marks=pytest.mark.gpu)


def _generic(recordings, device="cpu"):
    """Version 2 of the generic set, its first 47 numbers, of a batch of recordings, as a float64 numpy array: the
    module runs in the recordings' dtype."""
    x = torch.as_tensor(np.asarray(recordings)).to(device)
    out = generic_set.version_2(x, 1.0)
    assert out.dtype == torch.float32 and out.device == x.device and out.shape == (x.shape[0], len(NAMES))
    return out.cpu().double().numpy()


def _computed(chosen, recordings, frame_interval, drive=None, tones=None):
    """The chosen sets' numbers for a batch of recordings, through the registry."""
    return sets.compute(chosen, sets.SetInput(recordings, frame_interval, drive=drive, tones=tones))


def _named(row):
    return dict(zip(NAMES, row))


def _bits(t):
    """A float32 tensor's bits, so that NaN compares equal to the same NaN."""
    return t.detach().cpu().contiguous().view(torch.int32)


# ── the references ──────────────────────────────────────────────────────────────────────────────────────────────────
# The generic set's definitions, restated here for the references: frequencies in cycles a frame, bins those of the
# recording zero-padded to twice its length, lags in frames.
BAND_EDGES = np.geomspace(1e-3, 0.5, 13)
ROLLOFF_EDGES = np.geomspace(0.05, 0.5, 9)
ACF_LAGS = (1, 2, 4, 8, 16, 32, 64, 128)
QUANTILES = {"05": 0.05, "25": 0.25, "50": 0.5, "75": 0.75, "95": 0.95}
INCREMENT_LAGS = (1, 4, 16)
PEAK_SMOOTHING, CLARITY_SMOOTHING, CLARITY_FACTOR = 5, 21, 4.0
WIDTH_SHARE = 0.8           # the peak's width is read at a smoothing at most this share of the width it finds
WIDEST_BAND = 50            # the bicoherence's band reaches at most this many bins to each side
PAIR_FREQUENCIES = (0.01, 0.02, 0.04, 0.08, 0.16)


def _ratio(a, b):
    """a over b, and 0 where b is 0: a constant recording's 0/0."""
    return a / b if b != 0 else 0.0


def _pearson(a, b):
    am, bm = a - a.mean(), b - b.mean()
    return _ratio(np.sum(am * bm), math.sqrt(np.sum(am * am) * np.sum(bm * bm)))


def _moving_mean(p, width):
    """The mean of each bin and its neighbours within width // 2, over the bins that exist."""
    kernel = np.ones(width)
    return np.convolve(p, kernel, "same") / np.convolve(np.ones_like(p), kernel, "same")


def _band(f, lo, hi, last):
    return (f >= lo) & ((f <= hi) if last else (f < hi))


def _bicoherence(X, n, k1, k2):
    """The squared bicoherence at the bins (k1, k2), summed over the band of neighbouring bins (k1 + j, k2 + j,
    k1 + k2 + 2j), |j| at most a quarter of the lower bin and at most WIDEST_BAND, a term with a bin outside 1..n left
    out."""
    reach = min(WIDEST_BAND, min(k1, k2) // 4)
    j = np.arange(-reach, reach + 1)
    a, b = k1 + j, k2 + j
    c = a + b
    ok = (a >= 1) & (b >= 1) & (c <= n)
    a, b, c = a[ok], b[ok], c[ok]
    pair = X[a] * X[b]
    num = abs(np.sum(pair * np.conj(X[c]))) ** 2
    den = np.sum(abs(pair) ** 2) * np.sum(abs(X[c]) ** 2)
    return _ratio(num, den)


def _spectrum_of(x):
    """z, X and P of one recording: z less its mean over its population standard deviation (zeros for a constant
    recording), X its real FFT zero-padded to twice its length, P = |X|^2."""
    x = np.asarray(x, dtype=np.float64)
    spread = x.std()
    z = (x - x.mean()) / spread if spread > 0 else np.zeros(x.size)
    X = np.fft.rfft(z, n=2 * x.size)
    return z, X, X.real ** 2 + X.imag ** 2


def _peak_bin(P, n):
    """P smoothed over 5 bins, and the bin of its largest value, DC and the bins below 2/n cycles a frame left out."""
    S = _moving_mean(P, PEAK_SMOOTHING)
    allowed = np.flatnonzero(np.arange(n + 1) / (2 * n) >= 2.0 / n)
    return S, int(allowed[np.argmax(S[allowed])])


def _clarity(P, kp):
    """P smoothed over 21 bins at the peak's bin, and the lower median of it over the bins from half to twice that."""
    k = np.arange(P.size)
    W = _moving_mean(P, CLARITY_SMOOTHING)
    around = np.sort(W[(2 * k >= kp) & (k <= 2 * kp)])
    return W[kp], around[(around.size - 1) // 2]


def _width_ladder(n):
    """The half-widths of the smoothings the peak's width is read at: 0, and each power of two h with 2h + 1 at most
    n."""
    ladder, h = [0], 1
    while 2 * h + 1 <= n:
        ladder.append(h)
        h *= 2
    return ladder


def _crossings(S, at, level, k, n):
    """The sides of a width about the sample `at` of S (its samples at the bins k): each the nearest sample at or below
    `level`, placed by linear interpolation between it and the sample inside it; a side with none at 0 or n."""
    left = np.flatnonzero(S[:at] <= level)
    if left.size:
        j = left[-1]
        x_left = k[j] + (k[j + 1] - k[j]) * _ratio(level - S[j], S[j + 1] - S[j])
    else:
        x_left = 0.0
    right = at + 1 + np.flatnonzero(S[at + 1:] <= level)
    if right.size:
        m = right[0]
        x_right = k[m - 1] + (k[m] - k[m - 1]) * _ratio(S[m - 1] - level, S[m - 1] - S[m])
    else:
        x_right = float(n)
    return x_left, x_right


def _peak_width(P, kp, n):
    """The peak's half-power full width above its floor, in bins, read at the widest smoothing that resolves it: at
    each half-width h of the ladder, P every max(1, h // 2) bins from 0, each the mean of the bins within h of it (by
    cumulative sums); the top the largest within max(2, 2h) bins of kp; the floor the lower decile of the values from
    half to twice kp, at most half the top; the width between the crossings of the mean of the top and the floor, less
    the smoothing's own 2h + 1 bins in quadrature. The widest smoothing at most WIDTH_SHARE of the width it finds, its
    width within half to twice kp, is read; the unsmoothed P when none is."""
    sums = np.concatenate([[0.0], np.cumsum(P)])
    chosen = None
    for h in _width_ladder(n):
        k = np.arange(0, n + 1, max(1, h // 2))
        lo, hi = np.maximum(k - h, 0), np.minimum(k + h, n)
        S = (sums[hi + 1] - sums[lo]) / (hi - lo + 1)
        near = np.flatnonzero(np.abs(k - kp) <= max(2, 2 * h))
        at = near[np.argmax(S[near])]
        around = np.sort(S[(2 * k >= kp) & (k <= 2 * kp)])
        floor = min(around[(around.size - 1) // 10], S[at] / 2) if around.size else 0.0
        x_left, x_right = _crossings(S, at, (S[at] + floor) / 2, k, n)
        width = x_right - x_left
        own = 2 * h + 1 if h else 0
        if chosen is None or (own <= WIDTH_SHARE * width and 2 * x_left >= kp and x_right <= 2 * kp):
            chosen = math.sqrt(max(width * width - own * own, 0.0))
    return chosen


def _reference(x):
    """The generic set of one recording, from its definitions, in float64, as a dict of name to number."""
    n = np.asarray(x).size
    out = {}
    z, X, P = _spectrum_of(x)
    k = np.arange(n + 1)
    f = k / (2 * n)
    total = P[1:].sum()
    p = P / total if total > 0 else np.zeros_like(P)
    for i in range(12):
        out[f"band_{i + 1:02d}"] = math.log(max(p[_band(f, BAND_EDGES[i], BAND_EDGES[i + 1], i == 11) & (k >= 1)].sum(),
                                                1e-12))
    kp = _peak_bin(P, n)[1]
    fp = kp / (2 * n)
    out["peak_freq"] = math.log(fp)
    out["peak_width"] = math.log(_peak_width(P, kp, n) / kp)
    top, median = _clarity(P, kp)
    clear = bool(top > 0 and top >= CLARITY_FACTOR * median)
    out["peak_clear"] = float(clear)
    centres, levels = [], []
    for i in range(8):
        lo, hi = ROLLOFF_EDGES[i], ROLLOFF_EDGES[i + 1]
        centres.append((math.log(lo) + math.log(hi)) / 2)
        levels.append(math.log(max(p[_band(f, lo, hi, i == 7)].mean(), 1e-30)))
    out["rolloff"] = np.polyfit(centres, levels, 1)[0] if total > 0 else 0.0
    # the autocorrelation, by direct sums
    r0 = z @ z
    for lag in ACF_LAGS:
        out[f"acf_{lag}"] = _ratio(z[:-lag] @ z[lag:], r0) if lag < n else 0.0
    for order in (3, 4, 5, 6):
        out[f"hermite_{order}"] = hermite_e.hermeval(z, [0] * order + [1]).mean() / math.factorial(order)
    for label, q in QUANTILES.items():
        out[f"quantile_{label}"] = np.quantile(z, q)
    # around the peak: the analytic signal of z band-passed flat within a quarter of the peak's frequency and tapered
    # to nothing at half of it, its first n samples, 5 % dropped at each end
    flagged = dict.fromkeys(MARKED_BY_THE_PEAK, 0.0)
    if clear:
        r = np.abs(k - kp) / kp
        window = np.where(r <= 0.25, 1.0, np.where(r < 0.5, np.cos(2 * np.pi * (r - 0.25)) ** 2, 0.0))
        a = scipy.signal.hilbert(np.fft.irfft(window * X, n=2 * n))[:n]
        trim = n // 20
        a = a[trim:n - trim]
        envelope = np.abs(a)
        phase = np.unwrap(np.angle(a))
        inst = np.diff(phase) / (2 * np.pi)
        tau = (16 * n + kp) // (2 * kp)            # four periods, in whole frames, rounded half up
        walk = phase[tau:] - phase[:-tau]
        flagged.update(envelope_cv=_ratio(envelope.std(), envelope.mean()), inst_freq_spread=inst.std() / fp,
                       phase_diffusion=walk.var() / (2 * tau) / (2 * np.pi * fp) if walk.size >= 2 else 0.0,
                       envelope_freq_corr=_pearson(envelope[:-1], inst), bicoherence_peak=_bicoherence(X, n, kp, kp))
    out.update(flagged)
    for lag in INCREMENT_LAGS:
        d = z[lag:] - z[:-lag]
        m2 = np.mean(d ** 2)
        out[f"irreversibility_{lag}"] = _ratio(np.mean(d ** 3), m2 ** 1.5)
        out[f"increment_kurtosis_{lag}"] = _ratio(np.mean(d ** 4), m2 ** 2) - 3.0
    bins = [int(math.floor(fr * 2 * n + 0.5)) for fr in PAIR_FREQUENCIES]
    out["bicoherence_mean"] = float(np.mean([_bicoherence(X, n, a, b) for i, a in enumerate(bins) for b in bins[i:]]))
    up = np.flatnonzero((z[:-1] < 0) & (z[1:] >= 0))
    times = up + z[up] / (z[up] - z[up + 1])
    enough = up.size >= 3
    gaps = np.diff(times)
    out["crossing_cv"] = _ratio(gaps.std(), gaps.mean()) if enough else 0.0
    out["crossings_enough"] = float(enough)
    return out


# ── recordings ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _ou(n, a, rng):
    """A stationary AR(1) recording, the Ornstein-Uhlenbeck process sampled at its frames: x[t] = a x[t-1] + e[t]."""
    e = rng.standard_normal(n)
    e[0] /= math.sqrt(1 - a * a)
    return scipy.signal.lfilter([1.0], [1.0, -a], e)


def _phase_walk(n, f0, diffusion, rng):
    """A phase advancing 2 pi f0 a frame, diffusing by `diffusion` square radians a frame."""
    return rng.uniform(0, 2 * np.pi) + np.cumsum(2 * np.pi * f0 + math.sqrt(2 * diffusion) * rng.standard_normal(n))


def _noisy_sinusoid(n, f0, diffusion, noise, rng):
    return np.cos(_phase_walk(n, f0, diffusion, rng)) + noise * rng.standard_normal(n)


def _skewed(n, rng):
    """A skewed oscillation: the exponential of a noisy sinusoid."""
    return np.exp(0.8 * _noisy_sinusoid(n, 0.03, 1e-3, 0.3, rng))


def _resonators(n, r, count, rng, f0=0.05):
    """count recordings of a resonance: the AR(2) process x[t] = 2 r cos(2 pi f0) x[t - 1] - r^2 x[t - 2] + e[t] of pole
    radius r, each after a settling of 20 / (1 - r) frames."""
    a1, a2 = 2 * r * math.cos(2 * math.pi * f0), -r * r
    settling = int(20 / (1 - r))
    e = rng.standard_normal((count, settling + n))
    return scipy.signal.lfilter([1.0], [1.0, -a1, -a2], e, axis=1)[:, settling:]


def _resonance_width(n, r, f0=0.05):
    """The resonance's own spectrum's full width at half its top, in bins of n frames zero-padded to 2n, found on a grid
    of 2,000,001 frequencies (2.5e-7 cycles a frame apart)."""
    f = np.linspace(0.0, 0.5, 2_000_001)
    a1, a2 = 2 * r * math.cos(2 * math.pi * f0), -r * r
    spectrum = 1.0 / np.abs(1 - a1 * np.exp(-2j * np.pi * f) - a2 * np.exp(-4j * np.pi * f)) ** 2
    inside = np.flatnonzero(spectrum >= spectrum.max() / 2)
    return (f[inside[-1]] - f[inside[0]]) * 2 * n


KINDS = {
    "Ornstein-Uhlenbeck": lambda n, rng: _ou(n, 0.95, rng),
    "noisy sinusoid": lambda n, rng: _noisy_sinusoid(n, 0.02, 2e-3, 0.5, rng),
    "skewed": _skewed,
}


def _mixed(n, seed):
    """One recording of each kind at n frames, as rows."""
    rng = np.random.default_rng(seed)
    return np.stack([make(n, rng) for make in KINDS.values()])


def _many(count, n, seed):
    """count recordings at n frames, as rows, the three kinds in turn."""
    rng = np.random.default_rng(seed)
    makers = list(KINDS.values())
    return np.stack([makers[i % len(makers)](n, rng) for i in range(count)])


# ── against the references ──────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("n", [1000, 10000, 60000])
def test_every_generic_statistic_equals_its_float64_reference(n):
    recordings = _mixed(n, seed=n)
    got = _generic(recordings)
    for row, kind in enumerate(KINDS):
        want = _reference(recordings[row])
        for col, name in enumerate(NAMES):
            if name in FLAGS:
                assert got[row, col] == want[name], (kind, name, got[row, col], want[name])
            else:
                np.testing.assert_allclose(got[row, col], want[name], rtol=1e-6, atol=1e-9, err_msg=f"{kind} {name}")
    # the comparison reached both sides of the peak's flag
    assert [_named(row)["peak_clear"] for row in got] == [0.0, 1.0, 1.0]


# ── known answers ───────────────────────────────────────────────────────────────────────────────────────────────────
def _bartlett_error(a, lag, n):
    """The standard error of an AR(1) recording's sample autocorrelation at a lag (Bartlett's formula)."""
    return math.sqrt(((1 + a * a) * (1 - a ** (2 * lag)) / (1 - a * a) - 2 * lag * a ** (2 * lag)) / n)


@pytest.mark.parametrize("a", [0.0, 0.8], ids=["white noise", "Ornstein-Uhlenbeck"])
def test_white_noise_and_an_ornstein_uhlenbeck_process_give_their_known_spectrum_and_autocorrelation(a):
    """Each band's fraction of the power within four sampling errors of the spectrum's own share over the band's bins
    (the AR(1) spectrum, flat for white noise); each autocorrelation within four of Bartlett's standard errors of
    a^lag, which for white noise is 4 / sqrt(n); and no clear peak.

    A fraction is the ratio of two sums of the zero-padded periodogram's bins, the band's and the total, the band's
    inside the total. A sum of bins whose expected values are s has the relative variance 2 sum(s^2) / sum(s)^2 (2 / m
    for m bins of a flat spectrum: a bin and its padded neighbours are correlated), so the fraction F has the relative
    variance (1 - 2F) times the band's plus the total's; the total's is the larger for the Ornstein-Uhlenbeck process,
    whose power gathers at its lowest frequencies."""
    n = 60000
    got = _named(_generic(_ou(n, a, np.random.default_rng(7))[None])[0])
    k = np.arange(n + 1)
    f = k / (2 * n)
    spectrum = 1.0 / (1 + a * a - 2 * a * np.cos(2 * np.pi * f))
    total = spectrum[1:].sum()
    total_variance = 2 * np.sum(spectrum[1:] ** 2) / total ** 2
    for i in range(12):
        band = spectrum[_band(f, BAND_EDGES[i], BAND_EDGES[i + 1], i == 11) & (k >= 1)]
        expected = band.sum() / total
        band_variance = 2 * np.sum(band ** 2) / band.sum() ** 2
        error = expected * math.sqrt(band_variance * (1 - 2 * expected) + total_variance)
        assert abs(math.exp(got[f"band_{i + 1:02d}"]) - expected) <= 4 * error, (i + 1, got[f"band_{i + 1:02d}"])
    for lag in ACF_LAGS:
        assert abs(got[f"acf_{lag}"] - a ** lag) <= 4 * _bartlett_error(a, lag, n), (lag, got[f"acf_{lag}"])
    assert got["peak_clear"] == 0.0


def test_a_noisy_sinusoid_gives_its_peak_envelope_and_phase_diffusion():
    """A cosine of a diffusing phase, with no amplitude noise: its peak within one bin of its frequency and clear; its
    phase diffusion within 20 % of its own phase walk's, read the same way over the same frames; its envelope steady."""
    n, f0, diffusion = 60000, 0.05, 2e-5
    phase = _phase_walk(n, f0, diffusion, np.random.default_rng(11))
    got = _named(_generic(np.cos(phase)[None])[0])
    assert abs(math.exp(got["peak_freq"]) - f0) <= 1 / (2 * n)
    assert got["peak_clear"] == 1.0
    trim, tau = n // 20, round(4 / f0)
    kept = phase[trim:n - trim]
    walk = kept[tau:] - kept[:-tau]
    expected = walk.var() / (2 * tau) / (2 * np.pi * f0)
    assert abs(got["phase_diffusion"] / expected - 1) <= 0.2, (got["phase_diffusion"], expected)
    assert got["envelope_cv"] < 0.05


def _widths_read(recordings, n):
    """The peak's widths the generic set reads, in bins of the zero-padded spectrum: exp(peak_width) times the peak's
    bin."""
    got = _generic(recordings)
    return np.exp(got[:, NAMES.index("peak_width")] + got[:, NAMES.index("peak_freq")]) * 2 * n


# How far the median width read over a resonance's recordings may lie from its line's own, as a share of it. A line a
# few bins wide holds few independent bins of the periodogram, so that a single recording's width is read with a wide
# spread (its 10th to 90th percentiles from about a fifth to twice the line's at 6 to 13 bins, and from 0.83 to 1.23 of
# it at 130); the recordings are as many as hold the median's own spread, measured over 30 other seeds, to a standard
# deviation of 0.10 of the line's width at its narrowest, 6.4 bins at 10,000 frames, and of 0.01 to 0.07 at the others.
RESONANCE_TOLERANCE = 0.3


def test_the_peak_width_follows_the_width_of_a_resonance():
    """Resonances at 0.05 cycles a frame whose lines are from 6 to 130 bins wide at half power (pole radii from 0.999 to
    0.98), 200 recordings of 10,000 frames of each: the median width read lies within 30 % of the line's own, found on
    the resonance's own spectrum, so that a line twenty times wider reads about twenty times wider."""
    n = 10_000
    rng = np.random.default_rng(67)
    for r in (0.999, 0.998, 0.995, 0.99, 0.98):
        true = _resonance_width(n, r)
        read = float(np.median(_widths_read(_resonators(n, r, 200, rng), n)))
        assert abs(read / true - 1) <= RESONANCE_TOLERANCE, (r, true, read)


def test_the_peak_width_follows_a_resonance_at_the_shortest_and_the_longest_recordings():
    """At 1,000 frames, resonances whose lines are from 6 to 34 bins wide (pole radii 0.99 to 0.95), 400 recordings of
    each, and at 60,000, from 38 to 780 bins wide (0.999 to 0.98), 40 of each: the median width read lies within 30 %
    of the line's own, and widens with it."""
    rng = np.random.default_rng(71)
    for n, radii, count in ((1_000, (0.99, 0.98, 0.95), 400), (60_000, (0.999, 0.995, 0.98), 40)):
        medians = []
        for r in radii:
            true = _resonance_width(n, r)
            medians.append(float(np.median(_widths_read(_resonators(n, r, count, rng), n))))
            assert abs(medians[-1] / true - 1) <= RESONANCE_TOLERANCE, (n, r, true, medians[-1])
        assert medians == sorted(medians), (n, medians)


def test_the_peak_reads_clear_from_four_times_the_median_around_it():
    """Forty resonances, from barely to sharply peaked: the flag reads 1 exactly where the peak's power smoothed over 21
    bins reaches 4 times its lower median from half to twice the peak's frequency, as the reference computes it; the
    ratios come within 5 % of 4 on both sides, so that another factor or another smoothing would move a flag."""
    n, f0 = 10000, 0.05
    rng = np.random.default_rng(61)
    recordings = np.stack([scipy.signal.lfilter([1.0], [1.0, -2 * r * math.cos(2 * math.pi * f0), r * r],
                                                rng.standard_normal(n)) for r in np.linspace(0.86, 0.95, 40)])
    flags = _generic(recordings)[:, NAMES.index("peak_clear")]
    ratios = []
    for x in recordings:
        P = _spectrum_of(x)[2]
        top, median = _clarity(P, _peak_bin(P, n)[1])
        ratios.append(top / median)
    ratios = np.array(ratios)
    assert np.array_equal(flags, (ratios >= CLARITY_FACTOR).astype(float)), (flags, ratios)
    assert 4.0 <= ratios[ratios >= 4].min() < 4.2 and 3.8 < ratios[ratios < 4].max() < 4.0, np.sort(ratios)


def test_gaussian_samples_have_hermite_coefficients_within_their_sampling_error():
    """Each coefficient within four of its standard errors of 0: E[He_k(z)^2] is k!, so mean(He_k(z)) / k! has the
    error 1 / sqrt(k! n)."""
    n = 60000
    got = _generic(np.random.default_rng(3).standard_normal((8, n)))
    for order in (3, 4, 5, 6):
        coefficient = got[:, NAMES.index(f"hermite_{order}")]
        assert np.all(np.abs(coefficient) <= 4 / math.sqrt(math.factorial(order) * n)), (order, coefficient)


def test_a_skewed_distribution_has_its_known_third_coefficient():
    """A gamma distribution of shape 4 has a skew of 1, so its third coefficient is 1 / 6, within four standard errors
    of the sample skew (its influence function's spread over sqrt(n), over 6)."""
    n, shape = 60000, 4.0
    x = np.random.default_rng(5).gamma(shape, size=n)
    got = _named(_generic(x[None])[0])
    skew = 2 / math.sqrt(shape)
    z = (x - x.mean()) / x.std()
    error = (z ** 3 - 3 * z - 1.5 * skew * (z * z - 1)).std() / math.sqrt(n) / 6
    assert abs(got["hermite_3"] - skew / 6) <= 4 * error, (got["hermite_3"], skew / 6, error)


def test_a_reversible_signal_reads_zero_irreversibility_and_an_irreversible_one_does_not():
    """A Gaussian process is reversible: each lag within four standard errors of 0 (an increment's third moment over
    its variance to the 1.5 has the error sqrt(15 / n) for independent increments, and an increment overlaps its lag's
    neighbours, hence lag times that). A sawtooth that rises slowly and falls at once reads well below 0 at every lag."""
    n = 60000
    rng = np.random.default_rng(13)
    t = np.arange(n)
    sawtooth = (t % 50) / 50 + 0.05 * rng.standard_normal(n)
    got = _generic(np.stack([_ou(n, 0.9, rng), sawtooth]))
    for lag in INCREMENT_LAGS:
        col = NAMES.index(f"irreversibility_{lag}")
        assert abs(got[0, col]) <= 4 * math.sqrt(15 * lag / n), (lag, got[0, col])
        assert got[1, col] < -0.5, (lag, got[1, col])


def test_filtered_noise_has_low_bicoherence_and_a_quadratically_coupled_signal_high():
    """Gaussian noise through a resonator (a clear peak, no coupling) reads below 0.1 at its peak and over the fixed
    pairs; an oscillation with its phase-locked second harmonic reads above 0.5 at its peak; tones at the fixed pairs'
    frequencies and at their sums, every phase that of one shift in time (each pair coupled), read above 0.5 over the
    pairs."""
    n, f0 = 10000, 0.05
    rng = np.random.default_rng(17)
    r = 0.995
    noise = scipy.signal.lfilter([1.0], [1.0, -2 * r * math.cos(2 * math.pi * f0), r * r], rng.standard_normal(n))
    phase = _phase_walk(n, f0, 1e-6, rng)
    harmonic = np.cos(phase) + 0.5 * np.cos(2 * phase) + 0.05 * rng.standard_normal(n)
    t = np.arange(n) + rng.uniform(0, 100)
    frequencies = sorted(set(PAIR_FREQUENCIES) | {a + b for i, a in enumerate(PAIR_FREQUENCIES)
                                                  for b in PAIR_FREQUENCIES[i:]})
    tones = sum(np.cos(2 * np.pi * fr * t) for fr in frequencies) + 0.05 * rng.standard_normal(n)
    noise_row, harmonic_row, tones_row = (_named(row) for row in _generic(np.stack([noise, harmonic, tones])))
    assert noise_row["peak_clear"] == 1.0
    assert noise_row["bicoherence_peak"] < 0.1 and noise_row["bicoherence_mean"] < 0.1, noise_row
    assert harmonic_row["peak_clear"] == 1.0 and harmonic_row["bicoherence_peak"] > 0.5, harmonic_row
    assert tones_row["bicoherence_mean"] > 0.5, tones_row


# ── properties ──────────────────────────────────────────────────────────────────────────────────────────────────────
# Each number's tolerance in float32: the largest |float32 - float64| allowed, the module run on the same recordings in
# both. Each is about ten times the largest deviation measured over 40 recordings of each of the three kinds at 1,000,
# 10,000 and 60,000 frames, on the processor and on the card, rounded up; the errors are absolute rather than relative
# to the number, which is often near 0. Why each is the size it is stands in the module's own account of float32. The
# peak's bin, the smoothing its width is read at, the flags and the crossings are the same in both precisions unless a
# value lies within float32's rounding of a threshold, which none of those recordings did.
FLOAT32_TOLERANCE = {
    **{f"band_{i:02d}": 1e-5 for i in range(1, 13)},
    "peak_freq": 0.0, "peak_width": 1e-5, "peak_clear": 0.0, "rolloff": 5e-6,
    **{f"acf_{lag}": 5e-6 for lag in ACF_LAGS},
    **{f"hermite_{k}": 1e-6 for k in (3, 4, 5, 6)},
    **{f"quantile_{label}": 5e-6 for label in QUANTILES},
    "envelope_cv": 5e-7, "inst_freq_spread": 5e-7, "phase_diffusion": 1e-7, "envelope_freq_corr": 1e-5,
    **{f"irreversibility_{lag}": 2e-6 for lag in INCREMENT_LAGS},
    **{f"increment_kurtosis_{lag}": 5e-5 for lag in INCREMENT_LAGS},
    "bicoherence_peak": 5e-6, "bicoherence_mean": 5e-7,
    "crossing_cv": 5e-6, "crossings_enough": 0.0,
}


def _within_float32(got, want, where, more=0.0):
    for col, name in enumerate(NAMES):
        bound = FLOAT32_TOLERANCE[name] + (more if name not in FLAGS else 0.0)
        assert np.all(np.abs(got[:, col] - want[:, col]) <= bound), (where, name, got[:, col], want[:, col])


@pytest.mark.parametrize("device", ["cpu", ON_THE_CARD])
def test_float32_stays_within_its_tolerance_of_float64(device):
    for n in (1000, 10000, 60000):
        recordings = _mixed(n, seed=100 + n)
        want = _generic(recordings)
        got = _generic(recordings.astype(np.float32), device=device)
        _within_float32(got, want, f"{device} at {n} frames")


def test_the_generic_set_is_unchanged_by_an_offset_or_a_scale():
    """The recordings in float32 at scale * (x + offset), x of unit spread, offsets 0 and 1e3 and scales 1e-20, 1 and
    1e20 (whose squares leave float32's range), against offset 0 and scale 1: finite, the flags equal, every number
    within its float32 tolerance, and at the offset of 1e3 within 1e-4 more. A float32 of about 1e3 times the spread
    holds the recording only to within 1004 * 2^-24 = 6e-5 of the spread (half the spacing of float32 numbers there):
    a quantile moves by as much, and so does the log of a weak band's fraction (the rounding's power crossed with the
    band's). Measured, the largest such move takes about half of that 1e-4."""
    base = _mixed(10000, seed=23)
    base = (base - base.mean(axis=1, keepdims=True)) / base.std(axis=1, keepdims=True)
    want = _generic(base.astype(np.float32))
    for offset in (0.0, 1e3):
        for scale in (1e-20, 1.0, 1e20):
            got = _generic((scale * (base + offset)).astype(np.float32))
            assert np.all(np.isfinite(got)), (offset, scale)
            _within_float32(got, want, f"offset {offset}, scale {scale}", more=0.0 if offset == 0 else 1e-4)


def test_the_generic_set_is_unchanged_by_a_stationary_recordings_start():
    """Two windows of one long stationary recording, at different starts, agree within four times the spread of their
    difference, read off 32 other windows of the same recording; their flags are equal."""
    n = 10000
    rng = np.random.default_rng(29)
    long = _noisy_sinusoid(40 * n, 0.02, 1e-3, 0.3, rng)
    first, second = long[:n], long[n + 4321:2 * n + 4321]
    others = _generic(np.stack([long[(4 + i) * n:(5 + i) * n] for i in range(32)]))
    got = _generic(np.stack([first, second]))
    spread = others.std(axis=0)
    for col, name in enumerate(NAMES):
        if name in FLAGS:
            assert got[0, col] == got[1, col] == 1.0, name
        else:
            assert abs(got[0, col] - got[1, col]) <= 4 * math.sqrt(2) * spread[col] + 1e-6, (name, got[:, col])


@pytest.mark.parametrize("device", ["cpu", ON_THE_CARD])
def test_a_batch_gives_what_its_rows_give_one_at_a_time(device):
    """Bit for bit, against the whole batch: each row alone, each half of the batch, and the batch held time-major (a
    (frames, rows) block handed over transposed, as a simulator's frame-major output is), at each length, a constant
    and a non-finite recording among the rows; and a part of 1,024 rows at 1,000 frames against its halves of 512 and
    some of its rows alone, the cut a halved part makes."""
    chosen = [sets.choose("generic")]
    for n in (1000, 10000, 60000):
        rows = _mixed(n, seed=200 + n)
        rows = np.concatenate([rows, np.full((1, n), 3.0), rows[:1] * np.where(np.arange(n) == n // 2, np.nan, 1.0)])
        x = torch.as_tensor(rows.astype(np.float32)).to(device)
        whole = _bits(_computed(chosen, x, 1.0))
        for i in range(x.shape[0]):
            alone = _bits(_computed(chosen, x[i:i + 1], 1.0))
            assert torch.equal(alone[0], whole[i]), (n, i)
        half = x.shape[0] // 2
        halves = torch.cat([_bits(_computed(chosen, part, 1.0)) for part in (x[:half], x[half:])])
        assert torch.equal(halves, whole), n
        time_major = x.t().contiguous().t()
        assert not time_major.is_contiguous()
        assert torch.equal(_bits(_computed(chosen, time_major, 1.0)), whole), n
    x = torch.as_tensor(_many(1024, 1000, seed=211).astype(np.float32)).to(device)
    whole = _bits(_computed(chosen, x, 1.0))
    halves = torch.cat([_bits(_computed(chosen, part, 1.0)) for part in (x[:512], x[512:])])
    assert torch.equal(halves, whole)
    for i in (0, 1, 511, 512, 1023):
        assert torch.equal(_bits(_computed(chosen, x[i:i + 1], 1.0))[0], whole[i]), i


# ── edges ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_constant_recording_gives_finite_numbers_with_both_flags_0():
    """Finite numbers, both flags 0, and every band at its floor: a constant recording has no power, and its fractions'
    0/0 read 0."""
    for n in (1000, 10000):
        got = _generic(np.stack([np.zeros(n), np.full(n, -2.5), _mixed(n, seed=31)[1]]))
        assert np.all(np.isfinite(got))
        for row in got[:2]:
            assert _named(row)["peak_clear"] == 0.0 and _named(row)["crossings_enough"] == 0.0
            np.testing.assert_allclose(row[:12], math.log(1e-12), rtol=1e-6)
        assert _named(got[2])["peak_clear"] == 1.0 and _named(got[2])["crossings_enough"] == 1.0


@pytest.mark.parametrize("which", ["generic", "features"])
@pytest.mark.parametrize("device", ["cpu", ON_THE_CARD])
def test_a_non_finite_recording_gives_a_row_of_nan(which, device):
    """A NaN, an infinity or a negative infinity in one frame: that row all NaN, flags included; its neighbours the
    numbers they have beside a finite recording in its place, bit for bit. Today's features are not batch-invariant (a
    row's features depend on the rows computed beside it, and in their ill-conditioned numbers can move far past their
    last bits when those change), so that for them this holds because each neighbour keeps its place in a batch of the
    same size, the one row replaced; the generic set's rows are their own in any batch."""
    n = 2000
    good = _mixed(n, seed=37)
    chosen = [sets.choose(which)]
    for bad_value in (np.nan, np.inf, -np.inf):
        bad = good[0].copy()
        bad[n // 3] = bad_value
        x = torch.as_tensor(np.stack([good[1], bad, good[2]]).astype(np.float32)).to(device)
        swapped = torch.as_tensor(good[[1, 0, 2]].astype(np.float32)).to(device)
        got = _computed(chosen, x, 0.5)
        assert torch.isnan(got[1]).all(), bad_value
        assert torch.equal(_bits(got[[0, 2]]), _bits(_computed(chosen, swapped, 0.5)[[0, 2]])), bad_value


def test_no_spectral_peak_sets_the_flagged_numbers_to_0():
    """White noise and an Ornstein-Uhlenbeck process have no clear peak: the numbers the peak's flag marks read 0."""
    rng = np.random.default_rng(41)
    for n in (1000, 10000, 60000):
        for row in _generic(np.stack([rng.standard_normal(n), _ou(n, 0.95, rng)])):
            named = _named(row)
            assert named["peak_clear"] == 0.0, n
            assert all(named[name] == 0.0 for name in MARKED_BY_THE_PEAK), (n, named)


# ── today's features ────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("device", ["cpu", ON_THE_CARD])
def test_the_features_set_hands_over_what_gen_stats_computes(device):
    """The set's own part, on finite recordings: on the recordings' device and in float32, its 38 columns, groups A to
    F and their eight flags, are those summaries.gen_stats computes on the same recordings, the frame interval in the
    cell's time unit, unchanged. What the numbers are is pinned on its own, below."""
    x = torch.as_tensor(_mixed(3000, seed=43).astype(np.float32)).to(device)
    got = _computed([sets.choose("features")], x, 0.25)
    assert got.device == x.device and got.dtype == torch.float32 and got.shape == (3, 38)
    want = summaries.gen_stats(x, 0.25, device=x.device)
    assert want.shape == (3, 38) and torch.equal(got.cpu(), want.cpu())


def _pinned_batch():
    """Nine recordings of the three kinds at 3,000 frames, then two of white noise, each seeded 43, in float32: each of
    the eight flags is 0 in one row of it and 1 in another."""
    white = np.random.default_rng(43).standard_normal((2, 3000))
    return np.concatenate([_many(9, 3000, seed=43), white]).astype(np.float32)


def _digest(block):
    """A float32 block's shape and bytes, row by row, digested: equal means bit for bit."""
    block = np.ascontiguousarray(block, dtype=np.float32)
    return hashlib.sha256(repr(block.shape).encode("ascii") + block.tobytes()).hexdigest()


#: The pinned batch's flags, a row each, in the order of statistics.VALID_FLAG_LABELS.
PINNED_FLAGS = ("01111111", "01111111", "01111111", "01111111", "11111111", "00111111", "01001111", "01111111",
                "11111111", "01110011", "01110000")
#: The features' numbers on the pinned batch, version 1, at a frame interval of 0.25, on the processor in float32,
#: digested a group at a time (``_digest``): groups A to F, then the eight flags.
PINNED_DIGESTS = {
    "A": "65c597b520510fae7e07a0f6ee97dfeca19ef1796ac451b8222421cb76a681df",
    "B": "53808bdc3c83da804f7773ab5dd4684fc0c4f3f4d998a0c2bf696963333ca3d1",
    "C": "8c6ed5be9baaca2c1f1bdb0382aeede4bad34be3d055ed81fe5d8d987dad86c6",
    "D": "45e1296f6b153ab27452f22bb2f2ce5b8294b5796d24c7a161c79fa51663c79a",
    "E": "fc79d40b9d32feaaa7f49fc9120d0b518e59923772949978e3060a630d4bf91a",
    "F": "f086afb8dbf312b3dc8924aca61d1a8a7126c6c1c1f4e14ec70248a8c1650e74",
    "flags": "a85bf0d5770ac1739568f9a45db3f5649e9ae73dabb6ac95e18180be29d907bd",
}


def test_the_features_numbers_on_a_fixed_batch_are_pinned_bit_for_bit():
    """The features set's numbers, version 1, on the pinned batch at a frame interval of 0.25, on the processor in
    float32: each group's digest, A to F, and the flags' are those pinned, bit for bit, and the flags are those written
    out, each of them 0 in one row and 1 in another. A change to any of the numbers changes a digest; a definition
    changed on purpose is a new version (statistics.FEATURE_SET_VERSION), its numbers pinned anew."""
    assert statistics.FEATURE_SET_VERSION == 1, "the digests pinned are version 1's: pin the new version's numbers"
    got = _computed([sets.choose("features")], torch.as_tensor(_pinned_batch()), 0.25).numpy()
    names = list(sets.FEATURES.names)
    groups = {letter: [names.index(label) for label in sets.FEATURES.groups[letter]] for letter in "ABCDEF"}
    groups["flags"] = [names.index(label) for label in statistics.VALID_FLAG_LABELS]
    assert got.dtype == np.float32 and got.shape == (11, 38) == (11, sum(map(len, groups.values())))
    flags = tuple("".join(str(int(value)) for value in row[groups["flags"]]) for row in got)
    assert flags == PINNED_FLAGS, flags
    assert all({row[k] for row in PINNED_FLAGS} == {"0", "1"} for k in range(len(statistics.VALID_FLAG_LABELS)))
    moved = [name for name, columns in groups.items() if _digest(got[:, columns]) != PINNED_DIGESTS[name]]
    assert not moved, "\n".join(f"{name}: {names[j]} now {got[:, j].tolist()}" for name in moved for j in groups[name])


# ── choosing ────────────────────────────────────────────────────────────────────────────────────────────────────────
GENERIC_GROUPS = {
    "spectrum": NAMES[:12], "peak": ("peak_freq", "peak_width", "peak_clear"), "rolloff": ("rolloff",),
    "autocorrelation": tuple(f"acf_{lag}" for lag in ACF_LAGS),
    "amplitude": (*(f"hermite_{k}" for k in (3, 4, 5, 6)), *(f"quantile_{label}" for label in QUANTILES)),
    "around_peak": ("envelope_cv", "inst_freq_spread", "phase_diffusion", "envelope_freq_corr"),
    "shape": NAMES[37:],
}
FEATURE_FLAGS = {
    "V_B1_Q": ("B1_log_Q",), "V_B7_secondary": ("B7_log_sec_freq_ratio", "B7_sec_height_ratio"),
    "V_C6_slowenv_tau": ("C6_log_slowenv_corrtime",), "V_C7_slowenv": ("C7_log_slowenv_relvar",),
    "V_E1_tau_fast": ("E1_log_tau_fast",), "V_E1_tau_slow": ("E1_log_tau_slow",), "V_E2_h2": ("E2_log_h2",),
    "V_E2_h3": ("E2_log_h3",),
}


def test_the_two_sets_carry_their_names_versions_flags_and_groups():
    assert generic_set.GENERIC_NAMES == NAMES and len(NAMES) == 47
    assert sets.SETS == {"generic": sets.GENERIC, "features": sets.FEATURES, "between": between_set.BETWEEN}
    assert (sets.GENERIC.name, sets.GENERIC.version, sets.GENERIC.names) == ("generic", 3, NAMES + DRIVEN)
    assert sets.GENERIC.flags == {"peak_clear": MARKED_BY_THE_PEAK, "crossings_enough": ("crossing_cv",),
                                  **DRIVEN_FLAGS}
    assert sets.GENERIC.groups == {**GENERIC_GROUPS, "driven": DRIVEN}
    labels = tuple(statistics.FEATURE_LABELS)
    assert len(labels) == 30 and all(label[0] in "ABCDEF" for label in labels)
    assert sets.FEATURES.name == "features" and sets.FEATURES.version == statistics.FEATURE_SET_VERSION == 1
    assert sets.FEATURES.names == labels + tuple(statistics.VALID_FLAG_LABELS)
    assert sets.FEATURES.flags == FEATURE_FLAGS
    assert sets.FEATURES.groups == {letter: tuple(label for label in labels if label[0] == letter)
                                    for letter in "ABCDEF"}


def test_the_generic_set_is_version_3_with_73_numbers_and_a_driven_group():
    """Version 3: version 2's 47 numbers, then the 26 driven numbers, a tone's thirteen (at each of its three multiples
    the gain, the phase's cosine and sine and their flag; then the coherence), the lower tone's first; the group
    "driven" stands for the 26, each flag brings what it marks, and the set chosen without the group reads version 2's
    47 numbers alone."""
    assert generic_set.GENERIC_V3_NAMES == NAMES + DRIVEN and len(DRIVEN) == 26 and len(sets.GENERIC.names) == 73
    assert generic_set.DRIVEN_NAMES == DRIVEN
    assert sets.choose("generic", ["driven"]).names == DRIVEN
    assert sets.choose("generic", ["tone2_coherence"]).names == ("tone2_present_1f", "tone2_coherence")
    assert sets.choose("generic", ["tone1_phase_sin_3f"]).names == ("tone1_phase_sin_3f", "tone1_present_3f")
    assert sets.choose("generic", list(GENERIC_GROUPS)).names == NAMES
    x = torch.as_tensor(_mixed(2000, seed=49).astype(np.float32))
    whole = _computed([sets.choose("generic")], x, 1.0)
    assert whole.shape == (3, 73) and bool((whole[:, 47:] == 0).all())


@pytest.mark.parametrize("device", ["cpu", ON_THE_CARD])
def test_version_3_opens_with_version_2s_numbers_bit_for_bit(device):
    """Driven and spontaneous recordings, a constant and a non-finite one among them, through the registry: version 3's
    first 47 numbers are what version 2 computes, bit for bit, and so are the numbers of version 3 chosen without its
    driven group."""
    n, dt = 2000, 1e-3
    rows = _mixed(n, seed=51)
    rows = np.concatenate([rows, np.full((1, n), 3.0), rows[:1] * np.where(np.arange(n) == n // 2, np.nan, 1.0)])
    t = np.arange(n) * dt
    drive = np.zeros((rows.shape[0], 1, n))
    drive[:3, 0] = np.sin(2 * np.pi * 31.64 * t)
    tones = np.full((rows.shape[0], 2, 2), np.nan)
    tones[:3, 0] = (31.64, 0.0)
    x = torch.as_tensor((rows + drive[:, 0]).astype(np.float32)).to(device)
    drive_t = torch.as_tensor(drive.astype(np.float32)).to(device)
    tones_t = torch.as_tensor(tones).to(device)
    want = _bits(generic_set.version_2(x, dt))
    whole = _computed([sets.choose("generic")], x, dt, drive_t, tones_t)
    assert torch.equal(_bits(whole[:, :47]), want)
    v2_groups = [group for group in sets.GENERIC.groups if group != "driven"]
    assert torch.equal(_bits(_computed([sets.choose("generic", v2_groups)], x, dt, drive_t, tones_t)), want)
    assert torch.equal(_bits(_computed([sets.choose("generic", v2_groups)], x, dt)), want)
    assert bool((whole[:3, 47:] != 0).any()) and bool(torch.isnan(whole[4]).all())


def test_a_subset_brings_the_flags_of_what_it_names():
    assert sets.choose("features", ["B1_log_Q"]).names == ("B1_log_Q", "V_B1_Q")
    assert sets.choose("features", ["B7_sec_height_ratio"]).names == ("B7_sec_height_ratio", "V_B7_secondary")
    assert sets.choose("generic", ["envelope_cv"]).names == ("peak_clear", "envelope_cv")
    assert sets.choose("generic", ["crossing_cv", "acf_1"]).names == ("acf_1", "crossing_cv", "crossings_enough")
    assert sets.choose("generic", ["peak_clear"]).names == ("peak_clear",)
    chosen = sets.choose("generic", ["envelope_cv"])
    assert chosen.set is sets.GENERIC and chosen.columns == (NAMES.index("peak_clear"), NAMES.index("envelope_cv"))
    x = torch.as_tensor(_mixed(2000, seed=47).astype(np.float32))
    whole = _computed([sets.choose("generic")], x, 1.0)
    assert torch.equal(_computed([chosen], x, 1.0), whole[:, list(chosen.columns)])


def test_a_group_shortcut_stands_for_its_names():
    for group, names in GENERIC_GROUPS.items():
        flags = tuple(flag for flag, marked in sets.GENERIC.flags.items() if set(marked) & set(names))
        assert sets.choose("generic", [group]).names == tuple(n for n in NAMES if n in names or n in flags), group
    assert sets.choose("generic", list(GENERIC_GROUPS)).names == NAMES
    b_labels = tuple(label for label in statistics.FEATURE_LABELS[:30] if label[0] == "B")
    assert sets.choose("features", ["B"]).names == b_labels + ("V_B1_Q", "V_B7_secondary")
    assert sets.choose("features", ["A", "D"]).names == tuple(label for label in statistics.FEATURE_LABELS[:30]
                                                              if label[0] in "AD")
    assert sets.choose("features").names == sets.FEATURES.names


def test_the_chosen_sets_are_joined_in_the_order_chosen():
    x = torch.as_tensor(_mixed(2000, seed=53).astype(np.float32))
    features, generic = sets.choose("features", ["A"]), sets.choose("generic", ["acf_1", "acf_2"])
    whole_features = _computed([sets.choose("features")], x, 0.5)
    whole_generic = _computed([sets.choose("generic")], x, 0.5)
    want = torch.cat([whole_features[:, list(features.columns)], whole_generic[:, list(generic.columns)]], dim=1)
    assert torch.equal(_computed([features, generic], x, 0.5), want)
    assert torch.equal(_computed([generic, features], x, 0.5), want[:, [4, 5, 0, 1, 2, 3]])
    nothing = _computed([], x, 0.5)
    assert nothing.shape == (3, 0) and nothing.dtype == torch.float32


def _listed(message):
    return message.split("nearest first: ", 1)[1].split(", ")


def test_an_unknown_set_or_name_is_refused_naming_the_nearest():
    with pytest.raises(ValueError) as err:
        sets.choose("generic", ["peak_frq"])
    assert "'peak_frq'" in str(err.value)
    listed = _listed(str(err.value))
    assert listed[0] == "peak_freq" and set(listed) == set(NAMES) | set(DRIVEN) | set(GENERIC_GROUPS) | {"driven"}
    with pytest.raises(ValueError) as err:
        sets.choose("features", ["B1_log_q"])
    assert _listed(str(err.value))[0] == "B1_log_Q"
    with pytest.raises(ValueError) as err:
        sets.choose("genric")
    assert "'genric'" in str(err.value) and _listed(str(err.value)) == ["generic", "between", "features"]


def test_an_empty_choice_is_refused():
    for name in ("generic", "features"):
        with pytest.raises(ValueError, match="empty"):
            sets.choose(name, [])


def test_what_is_not_a_batch_of_recordings_is_refused():
    chosen = [sets.choose("generic")]
    with pytest.raises(ValueError, match="rows, frames"):
        sets.SetInput(torch.zeros(1000), 1.0)
    with pytest.raises(ValueError, match="float32 or float64"):
        sets.SetInput(torch.zeros(2, 1000, dtype=torch.int32), 1.0)
    with pytest.raises(ValueError, match="frame interval"):
        sets.SetInput(torch.zeros(2, 1000), 0.0)
    with pytest.raises(ValueError, match="frames"):
        _computed(chosen, torch.zeros(2, 3), 1.0)


def test_a_drive_or_tones_not_shaped_to_the_recordings_are_refused():
    """The drive is (rows, entry points, frames) in float32 or float64, the tones (rows, 2, 2) in float64, each on the
    recordings' device; tones without a drive are refused, a drive without tones holds no tone."""
    x, tones = torch.zeros(2, 1000), torch.full((2, 2, 2), math.nan, dtype=torch.float64)
    for drive in (torch.zeros(2, 1000), torch.zeros(3, 1, 1000), torch.zeros(2, 1, 999),
                  torch.zeros(2, 1, 1000, dtype=torch.int32)):
        with pytest.raises(ValueError, match="drive"):
            sets.SetInput(x, 1.0, drive=drive, tones=tones)
    for held in (tones[:, :1], tones.float(), tones[:1], torch.full((2, 2, 3), math.nan, dtype=torch.float64)):
        with pytest.raises(ValueError, match="tones"):
            sets.SetInput(x, 1.0, drive=torch.zeros(2, 1, 1000), tones=held)
    with pytest.raises(ValueError, match="tones"):
        sets.SetInput(x, 1.0, tones=tones)
    held = sets.SetInput(x, 1.0, drive=torch.zeros(2, 1, 1000))
    assert held.tones is None and held.drive.shape == (2, 1, 1000)
    assert sets.SetInput(x, 1).frame_interval == 1.0 and isinstance(sets.SetInput(x, 1).frame_interval, float)


# ── the columns of several variables ────────────────────────────────────────────────────────────────────────────────
# Choices each test reads: a set whole; some numbers of one, its flags among them; two sets; a set chosen twice.
_CHOICES = {
    "generic": (sets.choose("generic"),),
    "some": (sets.choose("generic", ["envelope_cv", "acf_1", "crossing_cv"]),),
    "two sets": (sets.choose("features", ["B"]), sets.choose("generic", ["peak", "acf_2"])),
    "twice": (sets.choose("generic"), sets.choose("generic", ["driven"])),
}


def _flags_by_hand(chosen) -> list:
    """Each chosen number's flag among the numbers ``chosen`` joins, read off each set's account by hand: a flag its own
    place, a number the place of the flag chosen beside it that marks it, any other -1."""
    flags, first = [], 0
    for one in chosen:
        own = {name: first + i for i, name in enumerate(one.names)}
        for name in one.names:
            marking = [flag for flag, marked in one.set.flags.items() if name in marked and flag in own]
            flags.append(own[name] if name in one.set.flags else own[marking[0]] if marking else -1)
        first += len(one.names)
    return flags


def _inputs(seed: int, n: int = 2000, device="cpu") -> list:
    """Two variables' recordings, each its own: three recordings of the three kinds a variable, float32 on
    ``device``."""
    return [sets.SetInput(torch.as_tensor(_mixed(n, seed=seed + k).astype(np.float32)).to(device), 0.5)
            for k in range(2)]


@pytest.mark.parametrize("which", list(_CHOICES))
def test_the_columns_of_one_variable_are_the_sets_own(which):
    """For one variable the columns are what the chosen sets give today: their numbers joined in the order chosen, each
    by its own name, each number's flag its set's (a flag its own place, a number the place of the flag chosen beside
    it that marks it, any other -1, the encoder's flags too), one part a choice named by its set and by its turn when a
    set is chosen again, and no presence flag; computed, the sets' own numbers, bit for bit."""
    from core.SBI.set_encoder import flags_of
    chosen = _CHOICES[which]
    columns = sets.columns_of(chosen, ["x"])
    joined = tuple(name for one in chosen for name in one.names)
    assert columns.variables == ("x",) and columns.chosen == chosen and columns.pairs == ()
    assert columns.names == joined and columns.width == len(joined)
    assert list(columns.flags) == _flags_by_hand(chosen) and flags_of(chosen) == columns.flags
    parts = {"generic": (("numbers:generic", 73),), "some": (("numbers:generic", 5),),
             "two sets": (("numbers:features", len(chosen[0].names)), ("numbers:generic", 4)),
             "twice": (("numbers:generic", 73), ("numbers:generic#2", 26))}[which]
    assert columns.parts == parts and sum(count for _name, count in parts) == columns.width
    if which == "generic":
        assert columns.flags[NAMES.index("envelope_cv")] == NAMES.index("peak_clear")
        assert columns.flags[NAMES.index("peak_clear")] == NAMES.index("peak_clear")
        assert columns.flags[NAMES.index("acf_1")] == -1
    inputs = _inputs(seed=61)[:1]
    got = sets.compute_columns(columns, inputs, torch.ones((3, 1), dtype=torch.bool))
    assert got.dtype == torch.float32 and torch.equal(_bits(got), _bits(sets.compute(chosen, inputs[0])))


def test_the_columns_of_two_variables_join_each_variables_numbers_then_a_presence_flag_a_variable():
    """For two variables the columns are each variable's chosen numbers, x's then p's, each named with its variable
    first, then one presence flag a variable, 1 where its variable is kept; a part for each choice on each variable,
    named by its set (and its turn) and its variable, then one for the presence flags."""
    chosen = _CHOICES["twice"]
    columns = sets.columns_of(chosen, ("x", "p"))
    own = tuple(name for one in chosen for name in one.names)
    assert columns.variables == ("x", "p") and columns.chosen == chosen and columns.pairs == ()
    assert columns.names == (tuple(f"x:{name}" for name in own) + tuple(f"p:{name}" for name in own)
                             + ("x:presence", "p:presence"))
    assert columns.width == 2 * 99 + 2 == len(columns.names) == len(columns.flags)
    assert columns.parts == (("numbers:generic@x", 73), ("numbers:generic#2@x", 26), ("numbers:generic@p", 73),
                             ("numbers:generic#2@p", 26), ("presence", 2))
    inputs = _inputs(seed=63)
    got = sets.compute_columns(columns, inputs, torch.ones((3, 2), dtype=torch.bool))
    assert got.shape == (3, 200) and got.dtype == torch.float32
    assert torch.equal(_bits(got[:, :99]), _bits(sets.compute(chosen, inputs[0])))
    assert torch.equal(_bits(got[:, 99:198]), _bits(sets.compute(chosen, inputs[1])))
    assert bool((got[:, 198:] == 1).all())
    assert not torch.equal(got[:, :99], got[:, 99:198])


@pytest.mark.parametrize("device", ["cpu", ON_THE_CARD])
def test_each_variables_numbers_are_the_set_computed_on_its_own_recordings_bit_for_bit(device):
    """Each variable's block is its chosen sets computed on its own recordings alone, bit for bit, whatever the other
    variable's recordings, through the sets directly and, on the card, through the generic set's graphs, called once
    a variable and replaying the one shape's graphs for both: the second variable captures no shape of its own."""
    from core.SBI.statistics_graphs import GraphedStatistics
    chosen = _CHOICES["two sets"]
    columns = sets.columns_of(chosen, ("x", "p"))
    width = sum(len(one.columns) for one in chosen)
    inputs = _inputs(seed=67, device=device)
    kept = torch.ones((3, 2), dtype=torch.bool, device=device)
    got = sets.compute_columns(columns, inputs, kept)
    assert got.device.type == torch.device(device).type and got.shape == (3, 2 * width + 2)
    for v, one in enumerate(inputs):
        assert torch.equal(_bits(got[:, v * width:(v + 1) * width]), _bits(sets.compute(chosen, one))), v
    other = _inputs(seed=91, device=device)
    moved = sets.compute_columns(columns, [inputs[0], other[1]], kept)
    assert torch.equal(_bits(moved[:, :width]), _bits(got[:, :width]))
    assert not torch.equal(moved[:, width:2 * width], got[:, width:2 * width])
    if device != "cpu":
        graphs = GraphedStatistics(chosen, device=device)
        try:
            graphed = sets.compute_columns(columns, inputs, kept, statistics=graphs)
            assert torch.equal(_bits(graphed), _bits(got))
            assert len(graphs.shapes) == 1, graphs.shapes
        finally:
            graphs.drop()


def test_a_number_no_flag_of_its_set_marks_is_marked_by_its_variables_presence():
    """For several variables each number keeps the flag its set gives it, and a number no flag of its set marks is
    marked by its variable's presence flag, so that a hidden variable's every number reads a flag of 0; a flag and a
    presence flag are their own. Computed with a variable hidden in some rows, that variable's numbers and its own
    flags are 0 there and its presence 0, whatever its recordings hold, a recording not finite among them; the kept
    variable's numbers are its own. For one variable a number no flag marks reads none."""
    chosen = _CHOICES["generic"]
    one = sets.columns_of(chosen, ("x",))
    columns = sets.columns_of(chosen, ("x", "p"))
    by_hand = _flags_by_hand(chosen)
    presence = {"x": 146, "p": 147}
    for v, name in enumerate(("x", "p")):
        start = 73 * v
        for i, flag in enumerate(by_hand):
            want = start + flag if flag >= 0 else presence[name]
            assert columns.flags[start + i] == want, (name, i)
        assert columns.flags[presence[name]] == presence[name]
    assert one.flags[NAMES.index("acf_1")] == -1 and -1 not in columns.flags
    marked = [i for i, flag in enumerate(columns.flags) if flag == presence["p"]]
    assert marked[0] == 73 + NAMES.index("band_01") and presence["p"] in marked
    inputs = _inputs(seed=73)
    spoiled = inputs[1].traces.clone()
    spoiled[2, 100] = math.nan
    inputs[1] = sets.SetInput(spoiled, inputs[1].frame_interval)
    kept = torch.tensor([[True, False], [True, True], [True, False]])
    got = sets.compute_columns(columns, inputs, kept)
    hidden = ~kept[:, 1]
    assert bool((got[hidden][:, 73:146] == 0).all()) and bool((got[hidden][:, 147] == 0).all())
    assert bool((got[:, 146] == 1).all()) and float(got[1, 147]) == 1.0 and bool(torch.isfinite(got).all())
    assert torch.equal(_bits(got[:, :73]), _bits(sets.compute(chosen, inputs[0])))
    assert torch.equal(_bits(got[1, 73:146]), _bits(sets.compute(chosen, inputs[1])[1]))
    read = got[:, list(columns.flags)]
    assert bool((read[hidden][:, 73:146] == 0).all()) and bool((read[~hidden][:, 73:146] != 0).any())


def test_columns_that_cannot_be_laid_out_are_refused():
    """No variable, a variable named twice, inputs that are not one a variable, and kept variables that are not one a
    variable for every row in bool on the recordings' device, are each a ValueError saying what was wrong."""
    chosen = _CHOICES["generic"]
    with pytest.raises(ValueError, match="one variable at least"):
        sets.columns_of(chosen, ())
    with pytest.raises(ValueError, match="named twice"):
        sets.columns_of(chosen, ("x", "x"))
    columns = sets.columns_of(chosen, ("x", "p"))
    inputs = _inputs(seed=79)
    with pytest.raises(ValueError, match="one SetInput for each of the 2 variables"):
        sets.compute_columns(columns, inputs[:1], torch.ones((3, 2), dtype=torch.bool))
    for kept in (torch.ones((3, 1), dtype=torch.bool), torch.ones((3, 2)), torch.ones((2, 2), dtype=torch.bool),
                 torch.ones((3, 2), dtype=torch.bool, device="meta")):
        with pytest.raises(ValueError, match="kept variables"):
            sets.compute_columns(columns, inputs, kept)


# ── on the card ─────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_the_generic_set_kernels_compile_and_load_on_the_card(caplog):
    """The generic set's two kernels compile and load on the card, compiled anew here, with no warning record; and the
    set's own, compiled once a process, are there. A source that stopped compiling would leave one warning record and
    torch's operations computing the same numbers within float32's rounding, so that every other test on the card would
    pass while the card ran other code than the code measured."""
    card = torch.cuda.current_device()
    with caplog.at_level(logging.WARNING, logger="core.SBI.generic_set"):
        built = generic_set._card_kernels.__wrapped__(card)
    assert built is not None and built.frames is not None and built.around is not None
    assert [record.getMessage() for record in caplog.records] == []
    assert generic_set._card_kernels(card) is not None


# The most either set holds on the card while it computes a batch of recordings of 60,000 frames, the recordings
# themselves among it (and the drive, when driven), in bytes a frame a recording. Measured on 2 December 2026 on the
# card (an RTX 5070 Ti), from torch's count of the memory allocated (torch.cuda.max_memory_allocated), at 1,024, 256,
# 64, 16, 4 and 1 rows: the generic set 73.75, 73.77, 74.41, 76.19, 75.92 and 82.48, and driven, with a drive of one
# entry point holding two tones, 77.84, 77.87, 78.78, 80.56, 80.02 and 86.59 (its driven numbers alone 49.30 to
# 57.69); today's features, computed 256 rows at a time, 24.58 at 1,024 rows and 86.04, 87.75, 86.41, 87.59 and 92.31
# at the others; making the recordings, 16.4 to 20.5. The largest, rounded up, so that the rows the card's budget
# gives fit at any count from 1 to 1,024. Measured again the same day once the driven numbers read the drive only at
# the tones' entry points: the same within 0.05. Measured again the same day once the peak's width was read last, the
# spectrum's power held through the band-pass and the transform let go before the width: the generic set 77.84, 77.85,
# 78.45, 80.30, 78.99 and 82.47, and driven 81.94, 81.95, 82.81, 84.40, 83.09 and 86.58; the driven numbers alone and
# today's features as they were. A drive of more entry points adds its own 4 bytes for each (with six, the generic set
# driven 101.87 to 106.51), and recordings whose peaks lie high in the spectrum hold more at a few rows (half of them
# white noise, up to 93.91 at 16 rows), past this figure: the test's drive has one entry point, and its recordings are
# oscillations at 0.02 cycles a frame.
_SET_PEAK_BYTES_A_FRAME = 93


@pytest.mark.gpu
def test_each_set_runs_on_the_card_at_1000_and_60000_frames():
    """A batch of recordings at the shortest and the longest length, through each set, and through the generic set
    driven too (a drive of one entry point holding two tones, which the recordings then follow): finite numbers (every
    recording is finite), each set's width, every driven flag up when driven, on the card, and no out-of-memory error.
    The shortest batch is 1,024 recordings; the longest is as many as the card's memory budget holds
    (``memory.sim_memory_budget_elements``, as the planner reads it) at the most either set holds a frame a
    recording, the drive among it, at most 1,024 and at least one, so that a card short of memory runs fewer
    recordings rather than failing."""
    generator = torch.Generator(device="cuda").manual_seed(59)
    card = torch.device("cuda", torch.cuda.current_device())
    flags = [47 + DRIVEN.index(flag) for flag in DRIVEN_FLAGS]
    for n in (1000, 60000):
        rows = 1024
        if n == 60000:
            budget = 4 * memory.sim_memory_budget_elements(card, torch.float32)
            rows = max(1, min(1024, budget // (_SET_PEAK_BYTES_A_FRAME * n)))
        steps = 2 * math.pi * 0.02 + 0.05 * torch.randn(rows, n, device="cuda", generator=generator)
        x = torch.cos(torch.cumsum(steps, dim=1)) + 0.3 * torch.randn(rows, n, device="cuda", generator=generator)
        del steps
        for which, width in (("generic", 73), ("features", 38)):
            got = _computed([sets.choose(which)], x, 1.0)
            assert got.device.type == "cuda" and got.shape == (rows, width), (which, n, rows)
            assert torch.isfinite(got).all(), (which, n)
            del got
        frames = torch.arange(n, device="cuda", dtype=torch.float32)
        drive = torch.sin(2 * math.pi * 0.0123 * frames) + 0.5 * torch.sin(2 * math.pi * 0.0517 * frames + 1.0)
        drive = drive.expand(rows, 1, n).contiguous()
        x.add_(drive[:, 0], alpha=0.5)
        tones = torch.tensor([[0.0123, 0.0], [0.0517, 0.0]], dtype=torch.float64, device="cuda").repeat(rows, 1, 1)
        got = _computed([sets.choose("generic")], x, 1.0, drive, tones)
        assert got.device.type == "cuda" and got.shape == (rows, 73), (n, rows)
        assert torch.isfinite(got).all() and bool((got[:, flags] == 1).all()), n
        del got, x, drive, frames
        torch.cuda.empty_cache()
