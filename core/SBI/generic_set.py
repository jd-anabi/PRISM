"""The generic set: numbers read off a batch of one channel's recordings the same way for any model, the set that the
statistic sets' registry (core/SBI/statistic_sets.py) names "generic".

THE GENERIC SET ("generic", version 3) gives a recording 73 numbers: version 2's 47, read off its response alone, then
26 driven numbers, read off its response at the tones of its drive. Version 2's come first and are what ``version_2``
computes, bit for bit, so that the set chosen without its group "driven" reads them alone; a spontaneous recording reads
its 26 driven numbers as 0. ``version_3`` computes the set from a ``SetInput`` (core/SBI/statistic_sets.py).

VERSION 2'S NUMBERS (``version_2``) are computed the same way for any model: 47 numbers from each recording
standardised by its own mean and standard deviation, so that an offset or a scale changes none of them, frequencies in
cycles a frame and lags in frames, so that every edge is fixed whatever the model. A recording of N frames (at least 4)
gives z, the recording less its mean over its population standard deviation; X, the real FFT of z zero-padded to 2N, bin
k at k / 2N cycles a frame (k from 0 to N); P = |X|^2, its power; logs are natural, and every ratio whose denominator is
0 (a constant recording's 0/0) reads 0. The numbers, each to be checked against its reference in the tests:
    * band_01 .. band_12: the log of the fraction of the power above DC that falls in each of 12 bands, their 13 edges
      log-spaced from 1e-3 to 0.5 cycles a frame (a bin at f falls in [lo, hi), the last band's top edge included),
      floored at 1e-12.
    * peak_freq: the log of the frequency of the largest value of P smoothed over 5 bins (each bin the mean of the bins
      within 2 of it that exist), DC and the bins below 2 / N cycles a frame left out; kp, that bin. peak_width: the log
      of the peak's half-power full width above its floor over its frequency, read at the widest smoothing that
      resolves it. P is smoothed at the half-widths h of 0 and each power of two with 2h + 1 at most N: every max(1,
      h // 2)-th bin from 0, the mean of the bins within h of it that exist. At each, the top is the largest smoothed
      value within max(2, 2h) bins of kp (the first of equals); the floor the lower decile of the c smoothed values
      from half to twice kp (the (c - 1) // 10-th from the lowest, from 0; 0 when c is 0), at most half the top; each
      side is found at the nearest smoothed bin at or below the mean of the top and the floor and placed by linear
      interpolation between it and the bin inside it (a side with no such bin taken at the spectrum's end: 0 or N);
      and of the width w found the smoothing's own share is taken out, sqrt(w^2 - K^2), K = 2h + 1 (0 at h = 0): a
      Lorentzian line of full width W smoothed over K bins reads sqrt(W^2 + K^2) at half power, exactly. The width
      read is that of the widest smoothing at which K is at most 0.8 w and both sides lie from half to twice kp; the
      unsmoothed P's when there is none. Over a smoothing too narrow for the line the largest value is a spike of noise
      inside it, whose own width a fixed smoothing reads, and over one too wide the smoothing's own width; above a
      floor of noise a line's half power lies halfway between its top and the floor, and the lower decile, of values
      that a wider smoothing holds closer to their mean, finds the floor without reaching into the line's wings, where
      the median would. Resonances whose lines are narrower than about their own frequency read their width within
      30 % at the median (lines 6 to 130 bins wide at 10,000 frames, 6 to 34 at 1,000 and 38 to 780 at 60,000, at 0.05
      cycles a frame, measured); two lines broader than their own frequency read 0.43 and 0.09 of their width.
      peak_clear: 1 when P smoothed over 21 bins is, at the peak, at least 4 times its lower median over the bins from
      half to twice the peak's frequency, and the recording is not constant; else 0. The wider smoothing is the
      clarity's alone: over 5 bins of the zero-padded spectrum the largest bin of white noise stands about 6 times above
      its neighbours' median at 60,000 frames (5 at 10,000), so the flag would read 1 for any noise.
    * rolloff: the least-squares slope of the log of the mean power in 8 sub-bands, their edges log-spaced from 0.05 to
      0.5 cycles a frame, against the log of their centres (each the mean of its edges' logs).
    * acf_1 .. acf_128 (lags 1, 2, 4, ..., 128): the inverse FFT of P at the lag over its value at lag 0, the
      autocorrelation without wrapping round, the recording being zero-padded to 2N (0 at a lag of N or more).
    * hermite_3 .. hermite_6: mean(He_k(z)) / k!, He_k the probabilists' Hermite polynomials (the Gram-Charlier
      coefficients), from the means of z^1 .. z^6. quantile_05 .. quantile_95: numpy's linear quantile of z at 0.05,
      0.25, 0.5, 0.75 and 0.95, from z sorted.
    * Around the peak, from the analytic signal of z band-passed about the peak: the one-sided transform X times a
      window flat within a quarter of the peak's frequency of it and tapered as a squared cosine to nothing at half of it
      (times 2 inside, 1 at DC and at N), one inverse FFT of 2N points, its first N samples, N // 20 dropped at each end.
      envelope_cv: the envelope's standard deviation over its mean. inst_freq_spread: the standard deviation of the
      instantaneous frequency, each frame's phase step in cycles (the step between two frames taken within half a
      cycle), over the peak's frequency. phase_diffusion: the variance of the unwrapped phase's change over tau frames,
      tau four periods of the peak rounded half up to whole frames, over 2 tau, over 2 pi times the peak's frequency (0
      with fewer than 2 such changes). envelope_freq_corr: the Pearson correlation of the envelope at each frame but the
      last with the instantaneous frequency from that frame on. All four read 0 when peak_clear is 0.
    * irreversibility_l and increment_kurtosis_l (l = 1, 4, 16): mean(d^3) / mean(d^2)^1.5 and mean(d^4) / mean(d^2)^2
      - 3, d the increments z[t + l] - z[t].
    * bicoherence_peak and bicoherence_mean: |sum X(k1) X(k2) conj(X(k1 + k2))|^2 / (sum |X(k1) X(k2)|^2 sum
      |X(k1 + k2)|^2), the sums over a band of neighbouring bins along the diagonal, (k1 + j, k2 + j, k1 + k2 + 2j), |j|
      at most a quarter of the lower of k1 and k2 and at most 50 (so that the band about a frequency's double never
      reaches down to the frequency itself, whose power would swamp the sum's), a term with a bin outside 1 .. N left
      out. bicoherence_peak is the peak with itself, 0 when
      peak_clear is 0; bicoherence_mean the mean over the 15 pairs of the frequencies 0.01, 0.02, 0.04, 0.08 and 0.16
      cycles a frame, each with itself and each other, each frequency at its nearest bin. A band along the diagonal,
      not a square of bins: with each bin of the square the sum of |X(k1 + k2)|^2 counts the third frequency's power
      many times over while the coupled terms lie on the axes alone, so a pure harmonic pair would read about 0.14.
    * crossing_cv: the standard deviation of the intervals between upward crossings of 0 (z[t] < 0 <= z[t + 1], each
      crossing placed by linear interpolation) over their mean, 0 unless crossings_enough; crossings_enough: 1 at three
      crossings or more.
Flags: peak_clear marks envelope_cv, inst_freq_spread, phase_diffusion, envelope_freq_corr and bicoherence_peak;
crossings_enough marks crossing_cv. Groups: spectrum, peak, rolloff, autocorrelation, amplitude, around_peak, shape.

THE DRIVEN NUMBERS (``driven_numbers``) read a recording's response at the tones of its drive: at most two of the
drive's sinusoidal components, each a frequency f and the entry point it drives, read in order of frequency, the lower
first (tone1, then tone2), two at one frequency in order of entry point, so that the order they are given in does not
matter; f in cycles per unit of the frame interval's time (Hz for a frame interval in seconds). A component of another
kind is no tone, and a slot without a tone (NaN), with a frequency that is not positive or an entry point the drive
does not have reads as absent. With N frames, T = N times the frame interval, t a frame's time
(its index times the frame interval) and the Nyquist limit 1 / (2 times the frame interval):
    * The drive at each tone: a least-squares fit of the drive at the tone's entry point on a constant and the cosine
      and the sine of the fundamental of each tone on that entry point; a cos + b sin is M sin(2 pi f t + phi), M =
      sqrt(a^2 + b^2) and phi = atan2(a, b), here M_d and phi_d. A tone is present when its fundamental is read in that
      fit and M_d is more than 1e-6 of the root mean square of the drive at its entry point: a component of no
      amplitude reads as absent, whatever the fit's rounding leaves of it.
    * The response: one least-squares fit on a constant and the cosine and the sine at each multiple k f (k = 1, 2, 3)
      of each present tone that is read (below), M_r and phi_r at each.
    * tone{c}_gain_{k}f = log(max(M_r, 1e-6 std(r))) - log(M_d), std(r) the response's population standard deviation
      (over N: numpy's ddof 0); tone{c}_phase_cos_{k}f and tone{c}_phase_sin_{k}f, the cosine and the sine of phi_r -
      k phi_d (phi_r read as 0 where M_r is 0); tone{c}_present_{k}f, 1 when the multiple is read, else 0 with its
      three numbers; and tone{c}_coherence = P / (P + B), P = M_r^2 / 2 at the fundamental and B the power of the
      fit's residual in the bins k, 1 <= k < N/2, within 2/T of the tone (|k/T - f| <= 2/T), a bin's power 2 |X_k|^2 /
      N^2, X the residual's DFT; 0 when present_1f is 0 or P + B is 0. A response locked to the tone reads 1; an
      unlocked neighbour on a bin of the band, of a times the tone's amplitude, 1 / (1 + a^2).
    * A multiple is read when its tone is present, the response is not constant, and it lies at least a bin (1/T) from
      0, from its own mirror at the Nyquist limit (one within half a bin of the limit, or past it, is not read) and from
      every multiple read before it and that one's mirror, in the order tone 1's fundamental, tone 2's, tone 1's second
      multiple, tone 2's, tone 1's third, tone 2's; the drive's fit keeps its fundamentals by the same rule. T frames
      cannot tell apart two sinusoids closer than a bin: the later is left out of the fit, its flag 0, so that every
      system stays solvable and every number finite. A tone of less than one cycle in T reads as absent, and so does
      every tone of a constant response.
    * A spontaneous recording (no drive, or a drive without tones) reads its 26 as 0; a recording whose response or
      drive has a frame that is not finite, as NaN, whether or not its drive holds a tone.
Flags: tone{c}_present_{k}f marks tone{c}_gain_{k}f, tone{c}_phase_cos_{k}f and tone{c}_phase_sin_{k}f, and at k = 1
tone{c}_coherence too. Group: driven, the 26.
The fits are solved in float64 by their normal equations, built without their design matrices: the matrices' entries are
closed forms in the Dirichlet kernel E(x) = sum over j < N of exp(2 pi i x j), the right-hand sides' are sums over the
frames (``row_sums``) of the response and the drive times each regressor, a tone's cosine and sine computed from its
phase 2 pi frac(f t) and its multiples' by the angle formulas, and each system is solved by Gauss-Jordan elimination,
elementwise, a regressor left out having its row and column zeroed and a unit diagonal. The residual's bins are the
response's DFT there (one FFT, in float64) less the fitted sinusoids', closed forms in E too: the residual is never
formed.

A BATCH IS ITS ROWS, bit for bit, on the processor and on the card, so that a batch cut into parts of any size gives the
same numbers. Every number of a row is computed from that row alone, by operations whose result for one element does not
depend on how many rows there are: elementwise arithmetic, sorting, the largest and the smallest, gathers, counts and
cumulative counts in integers, FFTs, and sums in an order fixed by the length alone (``row_sums``: windows of 64 summed
in turn, then their sums, by average pooling with a divisor of 1, one output at a time; the peak width's smoothings,
each from blocks whose sums are two of the last level's). torch's own reductions are not used
for a sum: on the card the order in which they add a row depends on how many rows there are. On the processor the FFTs
and the arc tangent are numpy's: torch's FFT there (MKL's) gives a row alone other bits than the same row in a batch, and
torch's arc tangent, like its power and its complex magnitude, computes the last elements of a buffer otherwise than the
rest.
The driven numbers keep it too: their sums over the frames are ``row_sums``, every other sum (over a fit's regressors,
over a band's bins) is taken a term at a time in a fixed order, their phases come from products of unit phasors rather
than an arc tangent, and the processor's FFT is numpy's.

ON THE CARD, for float32 recordings, two kernels compiled at run time (``core.Solvers.nvrtc``) take the sums over frames
that torch's operations would take in dozens of passes over the whole batch: the moments of z, the increments' and the
crossings' (``frame_sums``), and the envelope's, the instantaneous frequency's and the phase walk's (``analytic_sums``),
one block of 256 threads a row, in orders fixed by the row's length, so that they keep a row's numbers its own. They
compute each per-frame float32 quantity as torch's path does, without fused multiply-adds (but the frames' powers, which
they take in double), and sum in double precision. The
spectrum, the FFTs, the band-pass, the sort and the bicoherence stay torch's. The processor, float64 recordings, and a
card where NVRTC cannot compile the kernels (one warning record) take torch's path for everything; the two paths agree
within float32's rounding. At its peak version 2 holds about 78 bytes a frame a recording on the card, the recordings
among them (82 for one recording alone), while it band-passes the spectrum about the peak, P held for the width, which
is read last; a few recordings whose peaks lie high in the spectrum, the width's floor then sorting most of it, hold up
to about 94 (16 recordings of 60,000 frames, half of them white noise). That is at 10,000 and 60,000 frames; at 1,000
it is about 103 (1,024 recordings or 10,240), and at some lengths whose doubled length has a large prime factor,
cuFFT's workspace brings the peak to about 127 bytes (1,193 recordings of 8,577 frames, the doubled length
2 x 3 x 3 x 953): at 8 of 16 lengths log-spaced from 1,000 to 10,000 frames, the other 8 holding about 68 to 103
(1,585 frames, twice it 2 x 5 x 317, about 74).
The driven numbers take torch's operations, in float64, on the card as on the processor, and hold at their peak about
50 bytes a frame a recording, the recordings and a drive of one entry point among them (58 for one alone). They read
the drive only at the tones' entry points, gathered first, so that what they hold beside the recordings and the drive
does not grow with its entry points: about 41 bytes with one entry point, whose track is read where it lies, and 49
with two or more (77 in all with a drive of six, its 24 among them). So version 3 of a driven batch peaks in version
2's numbers, the drive held: at about 82 bytes with a drive of one entry point, about 4.7 GiB for 1,024 recordings of
60,000 frames, and 102 with a drive of six (measured at 60,000 frames).
Version 2 reads one value back to the processor, the batch's highest peak bin, which cuts the ladder of smoothings its
width is read at: every number but the width is read first (``before_the_width``), then the width at that bin
(``with_the_width``), any bin from it up giving the same bits, so that each part can be captured as a graph
(core/SBI/statistics_graphs.py). The two parts read nothing back, and neither do the driven numbers.

FLOAT32. The recordings are rounded to float32 (to 2^-24 of each value), and every per-frame and per-bin quantity is
float32; a row's sums (``row_sums``) are taken in float32 at every level, the windows of 64 and the sums of their sums,
and only each row's final total is widened to double (on the card's kernels, double throughout; the peak width's
smoothings, double throughout), and every number is formed from its sums in double. Measured against the same
recordings in float64 (40 of each of the tests' three kinds at 1,000, 10,000 and 60,000 frames, on the processor and
on the card), the largest deviations are about 1e-6 in the log of a band's fraction (each bin's power carries the
float32 FFT's rounding, about 1e-7 of it); 5e-7 in the log of the peak's width, its smoothings, floors and crossings
taken in double; 2e-7 in an autocorrelation (one float32 inverse FFT, in units of its value at lag 0); 4e-7 in a
quantile (an order statistic keeps the recording's own rounding, at |z| up to about 2); 8e-8 in a Hermite coefficient;
1e-7 in an irreversibility; 3e-6 in an increments' excess kurtosis (a ratio near 3 that loses its 3: its fourth
moment's sum carries about 1e-6 of it); 4e-7 in the bicoherence at the peak and 4e-8 in its mean over the pairs; 4e-7 in
the crossings' coefficient of variation; and 5e-7, 4e-8, 2e-8 and 7e-9 in the envelope-frequency correlation, the
envelope's coefficient of variation, the frequency's spread and the phase diffusion. The peak's bin, the smoothing its
width was read at, the flags and the crossings came out the same in both precisions: they move only for a value within
float32's rounding of a threshold.
An amplitude from about 1e-37 costs nothing, the deviations being scaled by a power of two before they are squared, up
to where the recording's sum over its frames, taken in float32 before anything is scaled, leaves float32's range (about
3.4e38): for a recording of one sign, about 3.4e38 over its number of frames (3.4e35 at 1,000 frames, 3.4e34 at 10,000,
5.7e33 at 60,000, measured), and more for one about 0, whose frames cancel in the sum (4e36 to 2e37). Beyond it the sum
overflows and a recording whose every frame is finite reads as not finite, though not as a row of NaN: its frames
being finite, its row is not masked, and z is NaN, so that 36 of its numbers are NaN while 11 stay finite (peak_freq,
peak_width, peak_clear, rolloff, crossings_enough and the numbers the two flags set to 0; measured on the processor
and on the card at 60,000 frames near 1e34). An offset far above the spread costs the recording's own resolution, a
float32 near 1e3 spreads holding it to 6e-5 of the spread.
The driven numbers compute in float64 from the recordings and the drive as they are handed over: float32 recordings and
drives read as the same in float64 within 1.7e-6 in a gain, 1.6e-6 in a phase's cosine or sine and 4e-7 in a
coherence, every flag the same (measured over 10 recordings of each of the tests' five kinds at 1,000, 10,000 and
60,000 frames, on the processor and on the card).
"""
from __future__ import annotations

import functools
import logging
import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from core.SBI.statistic_sets import SetInput

log = logging.getLogger(__name__)


# ── what a batch is given ───────────────────────────────────────────────────────────────────────────────────────────
def checked(recordings: torch.Tensor, frame_interval: float) -> tuple[torch.Tensor, float]:
    """The recordings, detached and contiguous, and the frame interval as a float; a ValueError for what is not a batch
    of float32 or float64 recordings and a positive frame interval. A batch in another layout (a frame-major block
    handed over transposed, as a simulator's output is) is copied into rows once here: the card's kernels read a row as
    one block, and every path then sees the same layout."""
    if not isinstance(recordings, torch.Tensor) or recordings.dim() != 2:
        shape = tuple(recordings.shape) if isinstance(recordings, torch.Tensor) else type(recordings).__name__
        raise ValueError(f"the recordings must be one tensor of (rows, frames); got {shape}")
    if recordings.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"the recordings must be float32 or float64; got {recordings.dtype}")
    interval = float(frame_interval)
    if not (math.isfinite(interval) and interval > 0):
        raise ValueError(f"the frame interval must be a positive number; got {frame_interval!r}")
    return recordings.detach().contiguous(), interval


# ── the same bits for a row alone as in any batch ───────────────────────────────────────────────────────────────────
_WINDOW = 64


def row_sums(t: torch.Tensor) -> torch.Tensor:
    """Each row's sum, ``(rows,)`` float64, in an order fixed by the row's length alone: windows of 64 summed in turn,
    their sums the same way, until one window holds what is left. Average pooling with a divisor of 1 computes each
    window's sum on its own, in order. Every level sums in t's own precision (float32 for a float32 t), and only the
    final total is widened to float64: a float32 row whose sum leaves float32's range reads as not finite."""
    rows, length = t.shape
    if length == 0:
        return torch.zeros(rows, dtype=torch.float64, device=t.device)
    t = t.reshape(rows, 1, 1, length)
    while t.shape[-1] > _WINDOW:
        t = F.avg_pool2d(t, (1, _WINDOW), (1, _WINDOW), ceil_mode=True, divisor_override=1)
    return F.avg_pool2d(t, (1, t.shape[-1]), divisor_override=1).reshape(rows).double()


def _mean(t: torch.Tensor) -> torch.Tensor:
    return row_sums(t) / t.shape[-1]


def _ratio(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a over b, and 0 where b is 0."""
    nonzero = b != 0
    return torch.where(nonzero, a / torch.where(nonzero, b, torch.ones_like(b)), torch.zeros_like(a))


def _rfft(x: torch.Tensor, n: int) -> torch.Tensor:
    if x.device.type == "cpu":
        return torch.from_numpy(np.fft.rfft(x.numpy(), n=n, axis=-1))
    return torch.fft.rfft(x, n=n, dim=-1)


def _irfft(x: torch.Tensor, n: int) -> torch.Tensor:
    if x.device.type == "cpu":
        return torch.from_numpy(np.fft.irfft(x.numpy(), n=n, axis=-1))
    return torch.fft.irfft(x, n=n, dim=-1)


def _ifft(x: torch.Tensor, n: int) -> torch.Tensor:
    if x.device.type == "cpu":
        return torch.from_numpy(np.fft.ifft(x.numpy(), n=n, axis=-1))
    return torch.fft.ifft(x, n=n, dim=-1)


def _atan2(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if y.device.type == "cpu":
        return torch.from_numpy(np.arctan2(y.numpy(), x.numpy()))
    return torch.atan2(y, x)


# ── the generic set ─────────────────────────────────────────────────────────────────────────────────────────────────
_ACF_LAGS = (1, 2, 4, 8, 16, 32, 64, 128)
_QUANTILES = (("05", 0.05), ("25", 0.25), ("50", 0.5), ("75", 0.75), ("95", 0.95))
_INCREMENT_LAGS = (1, 4, 16)

GENERIC_NAMES: tuple[str, ...] = (
    *(f"band_{i:02d}" for i in range(1, 13)),
    "peak_freq", "peak_width", "peak_clear",
    "rolloff",
    *(f"acf_{lag}" for lag in _ACF_LAGS),
    *(f"hermite_{order}" for order in (3, 4, 5, 6)),
    *(f"quantile_{label}" for label, _q in _QUANTILES),
    "envelope_cv", "inst_freq_spread", "phase_diffusion", "envelope_freq_corr",
    *(f"irreversibility_{lag}" for lag in _INCREMENT_LAGS),
    *(f"increment_kurtosis_{lag}" for lag in _INCREMENT_LAGS),
    "bicoherence_peak", "bicoherence_mean",
    "crossing_cv", "crossings_enough",
)
_AROUND_PEAK = ("envelope_cv", "inst_freq_spread", "phase_diffusion", "envelope_freq_corr")
_GENERIC_FLAGS = {"peak_clear": (*_AROUND_PEAK, "bicoherence_peak"), "crossings_enough": ("crossing_cv",)}
_GENERIC_GROUPS = {
    "spectrum": GENERIC_NAMES[:12],
    "peak": ("peak_freq", "peak_width", "peak_clear"),
    "rolloff": ("rolloff",),
    "autocorrelation": tuple(f"acf_{lag}" for lag in _ACF_LAGS),
    "amplitude": (*(f"hermite_{order}" for order in (3, 4, 5, 6)), *(f"quantile_{label}" for label, _q in _QUANTILES)),
    "around_peak": _AROUND_PEAK,
    "shape": (*(f"irreversibility_{lag}" for lag in _INCREMENT_LAGS),
              *(f"increment_kurtosis_{lag}" for lag in _INCREMENT_LAGS),
              "bicoherence_peak", "bicoherence_mean", "crossing_cv", "crossings_enough"),
}

_BAND_EDGES = np.geomspace(1e-3, 0.5, 13)          # cycles a frame; geomspace keeps both ends exact
_ROLLOFF_EDGES = np.geomspace(0.05, 0.5, 9)
_PEAK_SMOOTHING = 5                                 # bins of the zero-padded spectrum
_WIDTH_SHARE = 0.8                                  # the width is read at a smoothing at most this share of it
_CLARITY_SMOOTHING = 21
_CLARITY_FACTOR = 4.0
_FLOOR = 1e-12                                      # a band's least fraction
_LEVEL_FLOOR = 1e-30                                # a roll-off sub-band's least mean fraction, met with no power
_WIDEST_BAND = 50                                   # the bicoherence's band, in bins to each side, at most
_PAIR_FREQUENCIES = (0.01, 0.02, 0.04, 0.08, 0.16)  # cycles a frame
_TWO_PI = 2 * math.pi


def _bins(f: np.ndarray, lo: float, hi: float, last: bool) -> tuple[int, int]:
    """The bins [first, past) whose frequency lies in [lo, hi), or [lo, hi] for the last band, DC left out."""
    first = int(np.searchsorted(f, lo, side="left"))
    past = int(np.searchsorted(f, hi, side="right" if last else "left"))
    return max(first, 1), past


def _standardised(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(z, finite)``: each row less its mean over its population standard deviation, in x's precision; a row that is
    not finite, and a constant row, give zeros. The mean is taken twice (what the first, rounded to x's precision, left
    over, then taken off too), and the deviations are scaled by a power of two at least their largest before they are
    squared, so that neither an amplitude whose square leaves float32's range nor an offset far above the spread costs
    anything but the recording's own resolution."""
    rows, n = x.shape
    lo, hi = torch.aminmax(x, dim=-1)
    finite = torch.isfinite(lo) & torch.isfinite(hi)
    zero = torch.zeros(rows, dtype=torch.float64, device=x.device)
    mean = torch.where(finite, row_sums(x) / n, zero)
    y = x - mean.to(x.dtype)[:, None]
    y.masked_fill_(~finite[:, None], 0.0)
    rest = row_sums(y) / n
    reach = torch.where(finite, torch.maximum(hi.double() - mean, mean - lo.double()), zero)
    scale = torch.exp2(-torch.frexp(reach).exponent.double())     # reach < 2^exponent, so reach * scale < 1
    y.sub_(rest.to(x.dtype)[:, None]).mul_(scale.to(x.dtype)[:, None])
    spread = torch.sqrt(_mean(y * y))
    y.div_(torch.where(spread > 0, spread, torch.ones_like(spread)).to(x.dtype)[:, None])
    return y, finite


def _smoothed(power: torch.Tensor, width: int) -> torch.Tensor:
    """Each bin the mean of the bins within width // 2 of it that exist."""
    return F.avg_pool1d(power[:, None, :], width, stride=1, padding=width // 2, count_include_pad=False)[:, 0]


def _spectrum(P: torch.Tensor, total: torch.Tensor, n: int, out: dict) -> None:
    f = np.arange(n + 1) / (2 * n)
    for i in range(12):
        first, past = _bins(f, _BAND_EDGES[i], _BAND_EDGES[i + 1], last=i == 11)
        fraction = _ratio(row_sums(P[:, first:past]), total)
        out[f"band_{i + 1:02d}"] = torch.log(torch.clamp(fraction, min=_FLOOR))
    centres = np.array([(math.log(_ROLLOFF_EDGES[i]) + math.log(_ROLLOFF_EDGES[i + 1])) / 2 for i in range(8)])
    weights = (centres - centres.mean()) / np.sum((centres - centres.mean()) ** 2)
    slope = torch.zeros_like(total)
    for i in range(8):
        first, past = _bins(f, _ROLLOFF_EDGES[i], _ROLLOFF_EDGES[i + 1], last=i == 7)
        level = _ratio(row_sums(P[:, first:past]), total * (past - first)) if past > first else torch.zeros_like(total)
        slope = slope + float(weights[i]) * torch.log(torch.clamp(level, min=_LEVEL_FLOOR))
    out["rolloff"] = torch.where(total > 0, slope, torch.zeros_like(slope))


def _width_ladder(n: int) -> list[int]:
    """The half-widths of the smoothings the peak's width is read at: 0, and each power of two h with 2h + 1 at most
    n."""
    ladder, h = [0], 1
    while 2 * h + 1 <= n:
        ladder.append(h)
        h *= 2
    return ladder


def _smoothings(power: torch.Tensor, n: int):
    """P at each half-width h of the ladder, as ``(h, stride, S)``: S ``(rows, n // stride + 1)`` holds every stride-th
    bin from 0, stride max(1, h // 2), each the mean of the bins within h of it that exist. From h = 4 on, the bins
    within h of a sample are four blocks of stride bins and the bin past them, and each block's sum is two of the last
    level's: every sum is taken in an order fixed by the spectrum's length alone, at a cost a level of about its own
    samples, where a window summed whole would cost the window's width at each sample."""
    yield 0, 1, power
    blocks, width = power, 1                        # sums of `width` bins each, from bin 0
    for h in _width_ladder(n)[1:]:
        stride = max(1, h // 2)
        if h <= 2:
            yield h, stride, F.avg_pool1d(power[:, None, :], 2 * h + 1, stride=1, padding=h,
                                          count_include_pad=False)[:, 0]
            continue
        while width < stride:
            if blocks.shape[1] % 2:
                blocks = F.pad(blocks, (0, 1))
            blocks = blocks[:, 0::2] + blocks[:, 1::2]
            width *= 2
        samples = n // stride + 1
        padded = F.pad(blocks, (2, max(0, samples + 1 - blocks.shape[1])))   # padded[o + 2] is block o's sum
        past = power[:, 2 * stride::stride]                                   # the bin (o + 2) stride
        total = padded[:, 0:samples].clone()
        for shift in (1, 2, 3):
            total += padded[:, shift:shift + samples]
        total[:, :past.shape[1]] += past
        at = torch.arange(samples, device=power.device) * stride
        total /= (torch.clamp(at + h, max=n) - torch.clamp(at - h, min=0) + 1).to(total.dtype)
        yield h, stride, total


def _peak_width(P: torch.Tensor, kp: torch.Tensor, n: int, widest: int) -> torch.Tensor:
    """The peak's half-power full width above its floor, in bins, (rows,) float64, read at the widest smoothing of the
    ladder that resolves it (the module's account). Every smoothing, crossing and width is taken in double precision.
    The floor's samples are sorted within each row's own window, as many columns as the widest window ``widest``
    gives. A smoothing is read only where its width lies within half to twice the peak's frequency and it is at most
    0.8 of that width, so at most 1.2 times the peak's bin: the ladder stops past that, and a bin more, of ``widest``,
    where no row can read it. ``widest`` is at least the batch's highest peak bin, and any value from it up reads the
    same widths, bit for bit: a longer ladder adds smoothings that no row reads, each leaving a row's width as it was,
    and a wider window adds columns of infinity past a row's own, which sort after them."""
    power = P.double()
    kp = kp[:, None]
    chosen = None
    for h, stride, S in _smoothings(power, n):
        if 2 * h + 1 > 1.5 * _WIDTH_SHARE * widest + 1:
            break
        samples = S.shape[1]
        index = torch.arange(samples, device=P.device, dtype=torch.int32)
        # the top: the largest sample within max(2, 2h) bins of the peak's bin, the first of equals
        reach = max(2, 2 * h)
        first = torch.div(kp - reach + stride - 1, stride, rounding_mode="floor")
        near = first + torch.arange(2 * reach // stride + 1, device=P.device)
        within = (near >= 0) & (near < samples) & ((near * stride - kp).abs() <= reach)
        heights = torch.where(within, S.gather(1, near.clamp(0, samples - 1)), -math.inf)
        at = near.gather(1, heights.argmax(dim=-1, keepdim=True))
        top = heights.amax(dim=-1)
        # the floor: the lower decile of the samples from half to twice the peak's frequency, at most half the top
        lo = torch.div(kp + 2 * stride - 1, 2 * stride, rounding_mode="floor")      # the first at or above kp / 2
        hi = torch.clamp(torch.div(2 * kp, stride, rounding_mode="floor"), max=samples - 1)
        count = torch.clamp(hi - lo + 1, min=0)[:, 0]
        span = torch.arange(min(samples, (3 * widest) // (2 * stride) + 2), device=P.device)
        ordered = torch.sort(torch.where(span < count[:, None], S.gather(1, torch.clamp(lo + span, max=samples - 1)),
                                         math.inf), dim=-1).values
        decile = ordered.gather(1, ((count - 1).clamp(min=0) // 10)[:, None])[:, 0]
        del ordered
        floor = torch.minimum(torch.where(count > 0, decile, torch.zeros_like(decile)), top / 2)
        level = (top + floor) / 2
        below = S <= level[:, None]
        left = torch.where(below & (index < at), index, -1).amax(dim=-1).long()
        right = torch.where(below & (index > at), index, samples).amin(dim=-1).long()
        del below

        def value(where):
            return S.gather(1, where[:, None])[:, 0]

        j, j1 = left.clamp(min=0), (left + 1).clamp(max=samples - 1)
        x_left = torch.where(left >= 0, stride * (j.double() + _ratio(level - value(j), value(j1) - value(j))),
                             torch.zeros_like(level))
        m, m1 = right.clamp(max=samples - 1), (right - 1).clamp(min=0)
        x_right = torch.where(right < samples,
                              stride * (m1.double() + _ratio(value(m1) - level, value(m1) - value(m))),
                              torch.full_like(level, float(n)))
        width = x_right - x_left
        own = 2 * h + 1 if h else 0
        resolved = torch.sqrt(torch.clamp(width * width - own * own, min=0.0))
        if chosen is None:
            chosen = resolved
        else:
            read = (own <= _WIDTH_SHARE * width) & (2 * x_left >= kp[:, 0]) & (x_right <= 2 * kp[:, 0])
            chosen = torch.where(read, resolved, chosen)
    return chosen


def _peak(P: torch.Tensor, n: int, live: torch.Tensor, out: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """The peak's frequency and whether it is clear; returns its bin (rows,) int64 and whether it is clear (rows,) bool.
    Its width is read apart (``with_the_width``), once the batch's highest peak bin is known."""
    smooth = _smoothed(P, _PEAK_SMOOTHING)
    lowest = 4                                       # bins below 2 / N cycles a frame are k < 4
    kp = smooth[:, lowest:].argmax(dim=-1) + lowest
    del smooth
    out["peak_freq"] = torch.log(kp.double() / (2 * n))
    k = torch.arange(n + 1, device=P.device, dtype=torch.int32)
    at = kp[:, None]
    wide = _smoothed(P, _CLARITY_SMOOTHING)
    at_peak = wide.gather(1, at)
    window = (2 * k >= at) & (k <= 2 * at)
    size = window.sum(dim=-1)
    quiet = (window & (wide <= at_peak * (1 / _CLARITY_FACTOR))).sum(dim=-1)
    clear = live & (at_peak[:, 0] > 0) & (quiet >= (size - 1) // 2 + 1)
    out["peak_clear"] = clear.double()
    return kp, clear


def _autocorrelation(P: torch.Tensor, n: int, out: dict) -> None:
    lags = _irfft(P, 2 * n)
    at_zero = lags[:, 0].double()
    for lag in _ACF_LAGS:
        out[f"acf_{lag}"] = _ratio(lags[:, lag].double(), at_zero) if lag < n else torch.zeros_like(at_zero)


def _power_means(z: torch.Tensor) -> list[torch.Tensor]:
    """The means of z^1 .. z^6, each (rows,) float64."""
    t2 = z * z
    t3 = t2 * z
    means = [_mean(z), _mean(t2), _mean(t3)]
    means.append(_mean(t2.mul_(t2)))
    means.append(_mean(t2.mul_(z)))
    means.append(_mean(t3.mul_(t3)))
    return means


def _hermite(means: list[torch.Tensor], out: dict) -> None:
    """mean(He_k(z)) / k! from the means of z^1 .. z^6."""
    m1, m2, m3, m4, m5, m6 = means
    out["hermite_3"] = (m3 - 3 * m1) / 6
    out["hermite_4"] = (m4 - 6 * m2 + 3) / 24
    out["hermite_5"] = (m5 - 10 * m3 + 15 * m1) / 120
    out["hermite_6"] = (m6 - 15 * m4 + 45 * m2 - 15) / 720


def _quantiles(z: torch.Tensor, out: dict) -> None:
    n = z.shape[1]
    ordered = torch.sort(z, dim=-1).values
    for label, q in _QUANTILES:
        position = (n - 1) * q
        below = math.floor(position)
        g = position - below
        a = ordered[:, below].double()
        b = ordered[:, min(below + 1, n - 1)].double()
        # numpy's linear interpolation, taken from the nearer end
        out[f"quantile_{label}"] = b - (b - a) * (1 - g) if g >= 0.5 else a + (b - a) * g


def _four_periods(kp: torch.Tensor, n: int) -> torch.Tensor:
    """Four periods of the peak, in whole frames, rounded half up: 8n / kp."""
    return (16 * n + kp) // (2 * kp)


@functools.cache
def _doubling(n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """The one-sided transform's doubling at a length of n frames, (n + 1,) of ``dtype`` on ``device``: 2 inside, 1 at
    DC and at bin n. Made once a process for each length and precision and kept for its life (about 4 bytes a frame in
    float32), so that no batch writes its two ends again (a write of a number to the card waits on it, and a captured
    graph replays what it read)."""
    doubling = torch.full((n + 1,), 2.0, dtype=dtype, device=device)
    doubling[0] = doubling[n] = 1.0
    return doubling


def _analytic(X: torch.Tensor, kp: torch.Tensor, n: int) -> torch.Tensor:
    """The analytic signal of z band-passed about each row's peak, (rows, 2n) complex: the one-sided transform times a
    window flat within a quarter of the peak's frequency of it and tapered as a squared cosine to nothing at half of it,
    doubled inside, by one inverse FFT."""
    dtype = X.real.dtype
    k = torch.arange(n + 1, device=X.device, dtype=torch.int32)
    centre = kp.to(torch.int32)[:, None]
    r = (k[None, :] - centre).abs_().to(dtype).div_(centre.to(dtype))   # distance from the peak over its frequency
    gain = torch.cos((r - 0.25).mul_(_TWO_PI))
    gain.mul_(gain).masked_fill_(r <= 0.25, 1.0).masked_fill_(r >= 0.5, 0.0)
    del r
    gain.mul_(_doubling(n, dtype, X.device))
    return _ifft(X * gain, 2 * n)


def _around_moments(analytic: torch.Tensor, kp: torch.Tensor, n: int) -> dict[str, torch.Tensor]:
    """The moments the four numbers around the peak are formed from, each (rows,) float64, from the analytic signal's
    frames n // 20 to n - n // 20: the envelope's mean and variance; over every frame but the last, the envelope's
    variance, the instantaneous frequency's variance and their covariance; the unwrapped phase's change over four
    periods, its variance and its count."""
    dtype, trim = analytic.real.dtype, n // 20
    kept = analytic[:, trim:n - trim]
    re, im = kept.real, kept.imag
    envelope = torch.sqrt(re * re + im * im)
    theta = _atan2(im, re)
    del kept, re, im
    step = theta[:, 1:] - theta[:, :-1]
    wraps = torch.round(step / _TWO_PI)
    step.sub_(_TWO_PI * wraps)                       # each frame's step taken within half a cycle
    inst = step.div_(_TWO_PI)                        # cycles a frame

    env_mean = _mean(envelope)
    spread = envelope - env_mean.to(dtype)[:, None]
    env_var = _mean(spread * spread)
    inst_mean = _mean(inst)
    inst_dev = inst - inst_mean.to(dtype)[:, None]
    inst_var = _mean(inst_dev * inst_dev)
    head = envelope[:, :-1]
    head_dev = head - _mean(head).to(dtype)[:, None]
    covariance = _mean(head_dev * inst_dev)
    head_var = _mean(head_dev * head_dev)
    del spread, head, head_dev, inst_dev

    rows, frames = theta.shape
    turns = torch.zeros(rows, frames, dtype=torch.int32, device=theta.device)
    turns[:, 1:] = torch.cumsum(wraps.to(torch.int32), dim=-1, dtype=torch.int32)
    tau = _four_periods(kp, n)
    t = torch.arange(frames, device=theta.device)
    later = (t[None, :] + tau[:, None]).clamp(max=frames - 1)
    pairs = t[None, :] < (frames - tau)[:, None]
    walk = (theta.gather(1, later) - theta) - _TWO_PI * (turns.gather(1, later) - turns).to(dtype)
    del later, turns, theta
    count = (frames - tau).clamp(min=0).double()
    walk_mean = _ratio(row_sums(torch.where(pairs, walk, torch.zeros_like(walk))), count)
    walk.sub_(walk_mean.to(dtype)[:, None])
    walk_var = _ratio(row_sums(torch.where(pairs, walk * walk, torch.zeros_like(walk))), count)
    return {"env_mean": env_mean, "env_var": env_var, "head_var": head_var, "inst_var": inst_var,
            "covariance": covariance, "walk_var": walk_var, "count": count}


def _around_peak(moments: dict[str, torch.Tensor], kp: torch.Tensor, clear: torch.Tensor, n: int, out: dict) -> None:
    fp = kp.double() / (2 * n)
    zeros = torch.zeros_like(fp)
    m = moments
    values = {
        "envelope_cv": _ratio(torch.sqrt(m["env_var"]), m["env_mean"]),
        "inst_freq_spread": torch.sqrt(m["inst_var"]) / fp,
        "phase_diffusion": torch.where(m["count"] >= 2,
                                       m["walk_var"] / (2 * _four_periods(kp, n).double()) / (_TWO_PI * fp), zeros),
        "envelope_freq_corr": _ratio(m["covariance"], torch.sqrt(m["head_var"] * m["inst_var"])),
    }
    for name, value in values.items():
        out[name] = torch.where(clear, value, zeros)


def _increment_means(z: torch.Tensor) -> dict[int, tuple | None]:
    """For each lag, the means of d^2, d^3 and d^4 (each (rows,) float64), d the increments at that lag; None for a lag
    the recordings are too short for."""
    n = z.shape[1]
    means: dict[int, tuple | None] = {}
    for lag in _INCREMENT_LAGS:
        if lag >= n:
            means[lag] = None
            continue
        d = z[:, lag:] - z[:, :-lag]
        d2 = d * d
        means[lag] = (_mean(d2), _mean(d2 * d), _mean(d2.mul_(d2)))
    return means


def _increments(means: dict[int, tuple | None], rows: int, device: torch.device, out: dict) -> None:
    for lag, moments in means.items():
        if moments is None:
            zeros = torch.zeros(rows, dtype=torch.float64, device=device)
            out[f"irreversibility_{lag}"], out[f"increment_kurtosis_{lag}"] = zeros, zeros - 3.0
            continue
        m2, m3, m4 = moments
        out[f"irreversibility_{lag}"] = _ratio(m3, m2 * torch.sqrt(m2))
        out[f"increment_kurtosis_{lag}"] = _ratio(m4, m2 * m2) - 3.0


def _band_terms(k1: torch.Tensor, k2: torch.Tensor, reach: torch.Tensor, n: int):
    """The band's terms about the bins (k1, k2): the three bins of each term, clamped into the spectrum, and whether
    the term is used: |j| within the reach and every bin within 1 .. N."""
    j = torch.arange(-_WIDEST_BAND, _WIDEST_BAND + 1, device=k1.device)
    a, b = k1[..., None] + j, k2[..., None] + j
    c = a + b
    use = (j.abs() <= reach[..., None]) & (a >= 1) & (b >= 1) & (c <= n)
    return a.clamp(0, n), b.clamp(0, n), c.clamp(0, n), use


def _bicoherence(re: torch.Tensor, im: torch.Tensor, scale: torch.Tensor, a, b, c, use) -> torch.Tensor:
    """The squared bicoherence of each row's band: ``a``, ``b``, ``c`` and ``use`` are (rows, pairs, terms); the
    spectrum's parts ``re`` and ``im`` are (rows, bins), each bin taken times ``scale`` (rows,). Returns (rows, pairs)
    float64."""
    rows, pairs, terms = a.shape
    scale = scale[:, None, None]

    def take(part, index):
        return part.gather(1, index.reshape(rows, -1)).reshape(rows, pairs, terms) * scale

    weight = use.to(re.dtype)
    ar, ai = take(re, a) * weight, take(im, a) * weight
    br, bi = take(re, b), take(im, b)
    cr, ci = take(re, c) * weight, take(im, c) * weight
    pr = ar * br - ai * bi
    pi = ar * bi + ai * br
    tr = pr * cr + pi * ci                            # the pair's product times the third bin's conjugate
    ti = pi * cr - pr * ci

    def summed(t):
        return row_sums(t.reshape(rows * pairs, terms)).reshape(rows, pairs)

    numerator = summed(tr) ** 2 + summed(ti) ** 2
    return _ratio(numerator, summed(pr * pr + pi * pi) * summed(cr * cr + ci * ci))


@functools.cache
def _pair_bins(n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The bins of the 15 pairs of the bicoherence's mean at a length of n frames, (15,) int64 each on ``device``: the
    first of each pair and the second. Copied to the device once a process for each length and kept for its life, so
    that no batch copies them again (a copy to the card waits on it, and a captured graph replays what it read)."""
    bins = [int(math.floor(f * 2 * n + 0.5)) for f in _PAIR_FREQUENCIES]
    pairs = [(p, q) for i, p in enumerate(bins) for q in bins[i:]]
    return (torch.tensor([p for p, _q in pairs], device=device), torch.tensor([q for _p, q in pairs], device=device))


def _coupling(X: torch.Tensor, total: torch.Tensor, kp: torch.Tensor, clear: torch.Tensor, n: int, out: dict) -> None:
    rows, dtype = X.shape[0], X.real.dtype
    # each bin over the root of the mean power, so that a product of three stays inside float32's range
    scale = _ratio(torch.ones_like(total), torch.sqrt(total / n)).to(dtype)
    re, im = X.real, X.imag
    at = kp[:, None]
    peak = _bicoherence(re, im, scale, *_band_terms(at, at, torch.clamp(at // 4, max=_WIDEST_BAND), n))[:, 0]
    out["bicoherence_peak"] = torch.where(clear, peak, torch.zeros_like(peak))
    k1, k2 = _pair_bins(n, X.device)
    reach = torch.clamp(torch.minimum(k1, k2) // 4, max=_WIDEST_BAND)
    a, b, c, use = (t.expand(rows, *t.shape) for t in _band_terms(k1, k2, reach, n))
    out["bicoherence_mean"] = _mean(_bicoherence(re, im, scale, a, b, c, use))


def _crossing_moments(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The count of upward crossings of 0, and the mean and the variance of the intervals between consecutive ones,
    each (rows,) float64."""
    rows, n = z.shape
    dtype = z.dtype
    before, after = z[:, :-1], z[:, 1:]
    up = (before < 0) & (after >= 0)
    fraction = before / (before - after)             # where a crossing lies past its frame; read only at crossings
    t = torch.arange(n - 1, device=z.device, dtype=torch.int32)
    last = torch.cummax(torch.where(up, t, torch.full_like(t, -1)), dim=-1).values
    previous = torch.cat([torch.full((rows, 1), -1, dtype=torch.int32, device=z.device), last[:, :-1]], dim=1)
    gap = (t - previous).to(dtype) + (fraction - fraction.gather(1, previous.clamp(min=0).long()))
    counted = up & (previous >= 0)
    crossings = up.sum(dim=-1).double()
    intervals = (crossings - 1).clamp(min=0)
    gap = torch.where(counted, gap, torch.zeros_like(gap))
    gap_mean = _ratio(row_sums(gap), intervals)
    gap.sub_(gap_mean.to(dtype)[:, None])
    gap_var = _ratio(row_sums(torch.where(counted, gap * gap, torch.zeros_like(gap))), intervals)
    return crossings, gap_mean, gap_var


def _crossings(crossings: torch.Tensor, gap_mean: torch.Tensor, gap_var: torch.Tensor, out: dict) -> None:
    enough = crossings >= 3
    cv = _ratio(torch.sqrt(gap_var), gap_mean)
    out["crossing_cv"] = torch.where(enough, cv, torch.zeros_like(cv))
    out["crossings_enough"] = enough.double()


# ── on the card ─────────────────────────────────────────────────────────────────────────────────────────────────────
# Two kernels take, in one or two reads of a row, the sums that torch's operations take in dozens of passes over the
# whole batch: one block of 256 threads a row, each sum taken by each thread over its frames in a fixed order and then
# by the block in a fixed order, so that a row's sums depend on that row alone, however many rows the batch has. They
# are compiled without fused multiply-adds, so that each float32 operation rounds as torch's own kernels do, and sum in
# double precision. They are used for float32 recordings on the card; the processor, and float64, take torch's path.
_CARD_SOURCE = r"""
extern "C" {

// One value from each of the block's 256 threads, summed in a fixed order: the upper half onto the lower, in turn.
__device__ double block_sum(double value, double* shared) {
    const int tid = threadIdx.x;
    shared[tid] = value;
    __syncthreads();
    for (int half = 128; half > 0; half >>= 1) {
        if (tid < half) shared[tid] += shared[tid + half];
        __syncthreads();
    }
    const double total = shared[0];
    __syncthreads();
    return total;
}

// For each row of z (rows of n float32 frames), 19 doubles: the sums of z^1 .. z^6; for each lag 1, 4 and 16 the sums
// of d^2, d^3 and d^4, d = z[t + lag] - z[t]; and the upward crossings of 0 (z[t] < 0 <= z[t + 1], each at
// t + z[t] / (z[t] - z[t + 1])): their count, the first, the last, and the sum of the squared intervals between
// consecutive ones. The crossings are taken by each thread over a run of frames of its own, the runs then joined in
// order.
__global__ void frame_sums(const float* z, const int n, double* out) {
    __shared__ double shared[256];
    __shared__ int counts[256];
    __shared__ double firsts[256], lasts[256], squares[256];
    const int row = blockIdx.x, tid = threadIdx.x;
    const float* x = z + (size_t)row * n;
    double* o = out + (size_t)row * 19;
    double power[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int t = tid; t < n; t += 256) {
        const double v = (double)x[t];
        double p = v;
        for (int k = 0; k < 6; ++k) { power[k] += p; p *= v; }
    }
    for (int k = 0; k < 6; ++k) {
        const double total = block_sum(power[k], shared);
        if (tid == 0) o[k] = total;
    }
    const int lags[3] = {1, 4, 16};
    for (int i = 0; i < 3; ++i) {
        const int lag = lags[i];
        double s2 = 0.0, s3 = 0.0, s4 = 0.0;
        for (int t = tid; t + lag < n; t += 256) {
            const double d = (double)(x[t + lag] - x[t]);
            const double dd = d * d;
            s2 += dd;
            s3 += dd * d;
            s4 += dd * dd;
        }
        const double a = block_sum(s2, shared);
        const double b = block_sum(s3, shared);
        const double c = block_sum(s4, shared);
        if (tid == 0) { o[6 + 3 * i] = a; o[7 + 3 * i] = b; o[8 + 3 * i] = c; }
    }
    const int steps = n - 1;
    const int run = (steps + 255) / 256;
    const int begin = tid * run;
    const int end = min(begin + run, steps);
    int count = 0;
    double first = 0.0, last = 0.0, square = 0.0;
    for (int t = begin; t < end; ++t) {
        const float a = x[t], b = x[t + 1];
        if (a < 0.0f && b >= 0.0f) {
            const double when = (double)t + (double)(a / (a - b));
            if (count > 0) { const double gap = when - last; square += gap * gap; } else first = when;
            last = when;
            ++count;
        }
    }
    counts[tid] = count;
    firsts[tid] = first;
    lasts[tid] = last;
    squares[tid] = square;
    __syncthreads();
    if (tid == 0) {
        int total = 0;
        double first_all = 0.0, last_all = 0.0, square_all = 0.0;
        for (int i = 0; i < 256; ++i) {
            if (counts[i] == 0) continue;
            if (total > 0) { const double gap = firsts[i] - last_all; square_all += gap * gap; } else first_all = firsts[i];
            square_all += squares[i];
            last_all = lasts[i];
            total += counts[i];
        }
        o[15] = (double)total;
        o[16] = first_all;
        o[17] = last_all;
        o[18] = square_all;
    }
}

// For each row of the analytic signal (rows of `stride` complex samples, frames trim .. trim + kept - 1 read), 9
// doubles: the envelope's sum and sum of squares over every frame; over every frame but the last, the envelope's sum
// and sum of squares, the instantaneous frequency's (each frame's phase step taken within half a cycle, in cycles) sum
// and sum of squares, and the sum of their products; and over the frames t < kept - lag, lag the row's four periods,
// the unwrapped phase's change over lag frames less 2 pi lag times the peak's bin over 2n: its sum and its sum of
// squares. Each frame's phase and the whole turns taken before it are written to `phase` and `turns` (rows of kept)
// on the way, each thread over a run of frames of its own, the runs' turns then counted in order.
__global__ void analytic_sums(const float2* signal, const int stride, const int trim, const int kept, const int n,
                              const int* peak, const int* lag_of, float* phase, int* turns, double* out) {
    __shared__ double shared[256];
    __shared__ int wraps[256];
    const int row = blockIdx.x, tid = threadIdx.x;
    const float2* s = signal + (size_t)row * stride + trim;
    float* th = phase + (size_t)row * kept;
    int* tu = turns + (size_t)row * kept;
    double* o = out + (size_t)row * 9;
    const float two_pi = 6.28318530717958647692f;
    const int run = (kept + 255) / 256;
    const int begin = tid * run;
    const int end = min(begin + run, kept);
    double env = 0.0, env2 = 0.0, head = 0.0, head2 = 0.0, inst = 0.0, inst2 = 0.0, both = 0.0;
    int mine = 0;
    if (begin < end) {
        float re = s[begin].x, im = s[begin].y;
        float here = atan2f(im, re);
        for (int t = begin; t < end; ++t) {
            const float amp = sqrtf(re * re + im * im);
            th[t] = here;
            env += amp;
            env2 += (double)amp * amp;
            if (t + 1 < kept) {
                const float re1 = s[t + 1].x, im1 = s[t + 1].y;
                const float next = atan2f(im1, re1);
                const float step = next - here;
                const float w = rintf(step / two_pi);
                const float f = (step - two_pi * w) / two_pi;
                head += amp;
                head2 += (double)amp * amp;
                inst += f;
                inst2 += (double)f * f;
                both += (double)amp * f;
                mine += (int)w;
                re = re1;
                im = im1;
                here = next;
            }
        }
    }
    wraps[tid] = mine;
    __syncthreads();
    if (tid == 0) {
        int total = 0;
        for (int i = 0; i < 256; ++i) { const int w = wraps[i]; wraps[i] = total; total += w; }
    }
    __syncthreads();
    int before = wraps[tid];
    for (int t = begin; t < end; ++t) {
        tu[t] = before;
        if (t + 1 < kept) before += (int)rintf((th[t + 1] - th[t]) / two_pi);
    }
    __syncthreads();
    const int lag = lag_of[row];
    const double shift = 6.283185307179586 * (double)peak[row] * (double)lag / (2.0 * (double)n);
    double walk = 0.0, walk2 = 0.0;
    for (int t = tid; t + lag < kept; t += 256) {
        const float change = (th[t + lag] - th[t]) - two_pi * (float)(tu[t + lag] - tu[t]);
        const double v = (double)change - shift;
        walk += v;
        walk2 += v * v;
    }
    const double values[9] = {env, env2, head, head2, inst, inst2, both, walk, walk2};
    for (int k = 0; k < 9; ++k) {
        const double total = block_sum(values[k], shared);
        if (tid == 0) o[k] = total;
    }
}

}
"""


class _CardKernels(NamedTuple):
    frames: object
    around: object


@functools.cache
def _card_kernels(device: int) -> _CardKernels | None:
    """The two kernels, compiled and loaded on a card once a process; None, with one warning record, where NVRTC cannot
    compile them, and torch's operations then compute the same numbers on the card."""
    from core.Solvers import nvrtc
    with torch.cuda.device(device):
        try:
            ptx = nvrtc.compile_ptx(_CARD_SOURCE, "generic_set", fmad=False)
        except nvrtc.CompileError as err:
            log.warning("the generic set's kernels could not be compiled on the card, so torch's operations compute "
                        "its numbers there: %s", err)
            return None
        return _CardKernels(nvrtc.load(ptx, "frame_sums"), nvrtc.load(ptx, "analytic_sums"))


def _frame_sums_on_card(z: torch.Tensor, kernel) -> tuple[list, dict, tuple]:
    """What ``_power_means``, ``_increment_means`` and ``_crossing_moments`` give, from one kernel."""
    rows, n = z.shape
    sums = torch.empty((rows, 19), dtype=torch.float64, device=z.device)
    kernel((rows, 1, 1), (256, 1, 1), [z, n, sums])
    powers = [sums[:, k] / n for k in range(6)]
    increments: dict[int, tuple | None] = {}
    for i, lag in enumerate(_INCREMENT_LAGS):
        increments[lag] = None if lag >= n else tuple(sums[:, 6 + 3 * i + j] / (n - lag) for j in range(3))
    crossings, first, last, square = sums[:, 15], sums[:, 16], sums[:, 17], sums[:, 18]
    intervals = (crossings - 1).clamp(min=0)
    gap_mean = _ratio(last - first, intervals)
    gap_var = torch.clamp(_ratio(square, intervals) - gap_mean * gap_mean, min=0.0)
    return powers, increments, (crossings, gap_mean, gap_var)


def _around_sums_on_card(analytic: torch.Tensor, kp: torch.Tensor, n: int, kernel) -> dict[str, torch.Tensor]:
    """What ``_around_moments`` gives, from one kernel."""
    rows, trim = analytic.shape[0], n // 20
    kept = n - 2 * trim
    tau = _four_periods(kp, n)
    phase = torch.empty((rows, kept), dtype=torch.float32, device=analytic.device)
    turns = torch.empty((rows, kept), dtype=torch.int32, device=analytic.device)
    sums = torch.empty((rows, 9), dtype=torch.float64, device=analytic.device)
    kernel((rows, 1, 1), (256, 1, 1), [analytic, 2 * n, trim, kept, n, kp.to(torch.int32), tau.to(torch.int32),
                                       phase, turns, sums])
    del phase, turns
    env_mean = sums[:, 0] / kept
    head_mean, inst_mean = sums[:, 2] / (kept - 1), sums[:, 4] / (kept - 1)
    count = (kept - tau).clamp(min=0).double()
    walk_mean = _ratio(sums[:, 7], count)

    def variance(value):
        return torch.clamp(value, min=0.0)

    return {"env_mean": env_mean, "env_var": variance(sums[:, 1] / kept - env_mean * env_mean),
            "head_var": variance(sums[:, 3] / (kept - 1) - head_mean * head_mean),
            "inst_var": variance(sums[:, 5] / (kept - 1) - inst_mean * inst_mean),
            "covariance": sums[:, 6] / (kept - 1) - head_mean * inst_mean,
            "walk_var": variance(_ratio(sums[:, 8], count) - walk_mean * walk_mean), "count": count}


_WIDTH = GENERIC_NAMES.index("peak_width")


class AtThePeak(NamedTuple):
    """What version 2's numbers hold once all but the peak's width are read (``before_the_width``): ``numbers`` (rows,
    47) float64, the width's column 0 and a recording that is not finite not yet masked; ``power``, P (rows, n + 1) in
    the recordings' precision; ``peak``, the peak's bin (rows,) int64; ``finite`` (rows,) bool, whether each recording
    is."""
    numbers: torch.Tensor
    power: torch.Tensor
    peak: torch.Tensor
    finite: torch.Tensor


@torch.no_grad()
def before_the_width(recordings: torch.Tensor) -> AtThePeak:
    """Every number of version 2's but the peak's width, of a batch of at least one recording of at least 4 frames as
    ``checked`` returns it, and what the width is read from (``AtThePeak``), on the recordings' device. Nothing is read
    back to the processor: the width's ladder depends on the batch's highest peak bin, which only a read of the card
    gives (``with_the_width``)."""
    x = recordings
    rows, n = x.shape
    if rows == 0 or n < 4:
        raise ValueError(f"version 2's numbers need at least one recording of at least 4 frames; got {(rows, n)}")
    z, finite = _standardised(x)
    kernels = _card_kernels(x.device.index) if x.is_cuda and x.dtype == torch.float32 else None
    out: dict[str, torch.Tensor] = {}
    if kernels is None:
        powers, increments, crossings = _power_means(z), _increment_means(z), _crossing_moments(z)
    else:
        powers, increments, crossings = _frame_sums_on_card(z, kernels.frames)
    _hermite(powers, out)
    _increments(increments, rows, x.device, out)
    _crossings(*crossings, out)
    _quantiles(z, out)
    X = _rfft(z, 2 * n)
    del z
    P = X.real * X.real + X.imag * X.imag
    total = row_sums(P[:, 1:])
    _spectrum(P, total, n, out)
    _autocorrelation(P, n, out)
    kp, clear = _peak(P, n, finite, out)
    _coupling(X, total, kp, clear, n, out)
    analytic = _analytic(X, kp, n)
    del X
    if kernels is None:
        moments = _around_moments(analytic, kp, n)
    else:
        moments = _around_sums_on_card(analytic, kp, n, kernels.around)
    del analytic
    _around_peak(moments, kp, clear, n, out)
    out["peak_width"] = torch.zeros_like(total)
    return AtThePeak(torch.stack([out[name] for name in GENERIC_NAMES], dim=1), P, kp, finite)


@torch.no_grad()
def with_the_width(at: AtThePeak, widest: int) -> torch.Tensor:
    """Version 2's 47 numbers, ``(rows, 47)`` float32, from what ``before_the_width`` gave: the peak's width read at
    the ladder ``widest`` gives (``_peak_width``), any whole number at or above the batch's highest peak bin, each
    giving the same bits; a recording that is not finite, a row of NaN. Nothing is read back to the processor."""
    n = at.power.shape[1] - 1
    width = torch.log(_peak_width(at.power, at.peak, n, widest) / at.peak.double())
    numbers = torch.cat([at.numbers[:, :_WIDTH], width[:, None], at.numbers[:, _WIDTH + 1:]], dim=1)
    numbers = torch.where(at.finite[:, None], numbers, torch.full_like(numbers, math.nan))
    return numbers.to(torch.float32)


@torch.no_grad()
def version_2(recordings: torch.Tensor, frame_interval: float) -> torch.Tensor:
    """Version 2's 47 numbers of a batch of recordings (the module's account), ``(rows, 47)`` float32 on the
    recordings' device: frequencies are in cycles a frame, so the frame interval is not read. In two parts, all but the
    peak's width (``before_the_width``), then the width at the batch's highest peak bin (``with_the_width``), which is
    the one value version 2 reads back to the processor."""
    x, _interval = checked(recordings, frame_interval)
    rows, n = x.shape
    if n < 4:
        raise ValueError(f"the generic set needs recordings of at least 4 frames; these have {n} frames")
    if rows == 0:
        return torch.empty((0, len(GENERIC_NAMES)), dtype=torch.float32, device=x.device)
    at = before_the_width(x)
    return with_the_width(at, int(at.peak.max()))


# ── version 3: the driven numbers ───────────────────────────────────────────────────────────────────────────────────
_MULTIPLES = (1, 2, 3)
# The response's fit, in the order its regressors are kept: each tone's fundamental, the lower tone's first, then each
# tone's second multiple, then its third.
_ORDER = tuple((tone, k) for k in _MULTIPLES for tone in (0, 1))
_AMPLITUDE_FLOOR = 1e-6   # the response's least amplitude, and the drive's, each a share of a spread
_BAND = 2                 # the coherence's band, in bins of 1/T to each side of the tone
_SLACK = 1e-9             # a bin's share within which a tie at one bin, or at the band's edge, is taken as met
_SPARE = 0.25             # cycles a frame: where a tone that is not read is computed, its numbers then masked


def _driven_names() -> tuple[str, ...]:
    names = []
    for tone in (1, 2):
        for k in _MULTIPLES:
            names += [f"tone{tone}_gain_{k}f", f"tone{tone}_phase_cos_{k}f", f"tone{tone}_phase_sin_{k}f",
                      f"tone{tone}_present_{k}f"]
        names.append(f"tone{tone}_coherence")
    return tuple(names)


DRIVEN_NAMES = _driven_names()
GENERIC_V3_NAMES = GENERIC_NAMES + DRIVEN_NAMES
GENERIC_V3_FLAGS = {**_GENERIC_FLAGS, **{
    f"tone{tone}_present_{k}f": (f"tone{tone}_gain_{k}f", f"tone{tone}_phase_cos_{k}f", f"tone{tone}_phase_sin_{k}f",
                                 *((f"tone{tone}_coherence",) if k == 1 else ()))
    for tone in (1, 2) for k in _MULTIPLES}}
GENERIC_V3_GROUPS = {**_GENERIC_GROUPS, "driven": DRIVEN_NAMES}


def _dirichlet(x: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """E(x), the sum over the frames j < n of exp(2 pi i x j), real and imaginary parts, x in cycles a frame (float64):
    exp(i pi x (n - 1)) sin(pi x n) / sin(pi x), x taken less its nearest integer (E has a period of 1), n at 0."""
    x = x - torch.round(x)
    s = torch.sin(math.pi * x)
    at_zero = s == 0
    ratio = torch.sin((math.pi * n) * x) / torch.where(at_zero, torch.ones_like(s), s)
    ratio = torch.where(at_zero, torch.full_like(x, float(n)), ratio)
    turn = (math.pi * (n - 1)) * x
    return ratio * torch.cos(turn), ratio * torch.sin(turn)


def _alone(nu: torch.Tensor, n: int) -> torch.Tensor:
    """Whether a sinusoid of nu cycles a frame lies a bin or more from 0 and from its mirror at the Nyquist limit."""
    gap = 1 - _SLACK
    return (nu * n >= gap) & ((1 - 2 * nu) * n >= gap)


def _apart(nu: torch.Tensor, mu: torch.Tensor, n: int) -> torch.Tensor:
    """Whether two sinusoids lie at least a bin apart, and each at least a bin from the other's mirror."""
    gap = 1 - _SLACK
    return ((nu - mu).abs() * n >= gap) & ((1 - nu - mu) * n >= gap)


def _gram(nu: torch.Tensor, n: int) -> torch.Tensor:
    """The matrix of the normal equations of a fit on a constant and the cosine and the sine at each frequency of ``nu``
    (rows, m) in cycles a frame, in that order, over n frames, (rows, 1 + 2m) square: closed forms in E (the sums
    of cos a cos b, sin a sin b and cos a sin b over the frames from E at a - b and a + b)."""
    rows, m = nu.shape
    one_re, one_im = _dirichlet(nu, n)
    less_re, less_im = _dirichlet(nu[:, :, None] - nu[:, None, :], n)
    more_re, more_im = _dirichlet(nu[:, :, None] + nu[:, None, :], n)
    gram = nu.new_empty((rows, 1 + 2 * m, 1 + 2 * m))
    gram[:, 0, 0] = n
    gram[:, 0, 1::2], gram[:, 0, 2::2] = one_re, one_im
    gram[:, 1::2, 0], gram[:, 2::2, 0] = one_re, one_im
    gram[:, 1::2, 1::2] = (less_re + more_re) / 2
    gram[:, 2::2, 2::2] = (less_re - more_re) / 2
    cos_sin = (more_im - less_im) / 2
    gram[:, 1::2, 2::2] = cos_sin
    gram[:, 2::2, 1::2] = cos_sin.transpose(1, 2)
    return gram


def _kept_only(gram: torch.Tensor, rhs: torch.Tensor, kept: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A fit's matrix and right-hand side with every regressor not ``kept`` (..., m) left out: its row and column
    zeroed, a unit diagonal and a right-hand side of 0, so that its coefficient solves to 0."""
    on = torch.cat([torch.ones_like(kept[..., :1]), kept.repeat_interleave(2, dim=-1)], dim=-1)
    unit = torch.eye(gram.shape[-1], dtype=gram.dtype, device=gram.device).expand_as(gram)
    return (torch.where(on[..., :, None] & on[..., None, :], gram, unit),
            torch.where(on, rhs, torch.zeros_like(rhs)))


def _solve(gram: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Each row's system solved by Gauss-Jordan elimination, without pivoting (the matrices are symmetric and positive
    definite), elementwise, so that a row's solution is its own whatever the batch."""
    size = gram.shape[-1]
    augmented = torch.cat([gram, rhs[:, :, None]], dim=2)
    for i in range(size):
        pivot = augmented[:, i, :] / augmented[:, i, i:i + 1]
        augmented = augmented - augmented[:, :, i:i + 1] * pivot[:, None, :]
        augmented[:, i, :] = pivot
    return augmented[:, :, size]


def _tones(held: torch.Tensor, frame_interval: float, entries: int, n: int):
    """The tones in order of frequency, the lower first, and two at one frequency in order of entry point, the lower
    first, so that the order they are given in does not matter: each one's frequency in cycles a frame (the spare
    frequency where there is none), its entry point, and whether it can be read (a finite, positive frequency on an
    entry point the drive has, with at least a bin between it and 0 and between it and its mirror at the Nyquist
    limit)."""
    frequency, entry = held[:, :, 0], held[:, :, 1]
    there = (torch.isfinite(frequency) & (frequency > 0) & torch.isfinite(entry) & (entry == torch.floor(entry))
             & (entry >= 0) & (entry < entries))
    key = torch.where(there, frequency, torch.full_like(frequency, math.inf))
    lower_second = (key[:, 1] < key[:, 0]) | ((key[:, 1] == key[:, 0]) & (entry[:, 1] < entry[:, 0]))
    order = torch.stack([lower_second.long(), (~lower_second).long()], dim=1)
    frequency, entry, there = frequency.gather(1, order), entry.gather(1, order), there.gather(1, order)
    nu = frequency * frame_interval
    readable = there & _alone(torch.where(there, nu, torch.full_like(nu, _SPARE)), n)
    nu = torch.where(readable, nu, torch.full_like(nu, _SPARE))
    return nu, torch.where(there, entry, torch.zeros_like(entry)).long(), readable


def _frame_sums(r: torch.Tensor, tracks: torch.Tensor, nu: torch.Tensor) -> tuple[list, list]:
    """The right-hand sides' sums over the frames, float64: the response times the cosine and the sine of each
    regressor in the order of _ORDER, (rows,) each, the cosine's first; and each of ``tracks`` (rows, tracks, frames),
    the drive at the tones' entry points, times the cosine and the sine of each tone's fundamental, (rows, tracks) each,
    tone by tone, a track at a time. A tone's phase at frame j is 2 pi frac(nu j), and its multiples' cosines and sines
    come from its own by the angle formulas."""
    frames = r.shape[1]
    frame = torch.arange(frames, dtype=torch.float64, device=r.device)
    response: dict = {}
    on_drive: list = []

    def both(cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return row_sums(r * cos), row_sums(r * sin)

    def driven(cos: torch.Tensor) -> torch.Tensor:
        return torch.stack([row_sums(track * cos) for track in tracks.unbind(1)], dim=1)

    for tone in (0, 1):
        phase = torch.frac(nu[:, tone, None] * frame).mul_(_TWO_PI)
        cos1 = torch.cos(phase)
        sin1 = phase.sin_()
        response[tone, 1] = both(cos1, sin1)
        on_drive += [driven(cos1), driven(sin1)]
        cos2 = (cos1 * cos1).mul_(2).sub_(1)
        sin2 = (sin1 * cos1).mul_(2)
        response[tone, 2] = both(cos2, sin2)
        del sin2
        cos3 = (cos2 * 2).sub_(1).mul_(cos1)
        sin3 = cos2.mul_(2).add_(1).mul_(sin1)
        response[tone, 3] = both(cos3, sin3)
        del cos1, sin1, cos2, cos3, sin3
    return [one for key in _ORDER for one in response[key]], on_drive


def _sum_and_squares(track: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A track's sum over the frames and its sum of squares, (rows,) each, float64."""
    values = track.double()
    return row_sums(values), row_sums(values * values)


def _band(spectrum: torch.Tensor, nu: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each tone's band: the bins k within 2 of nu n (at most five, from the first at or above nu n - 2), (rows, 2, 5);
    whether each lies in the band and in 1 <= k < n/2; and the response's DFT there, real and imaginary parts."""
    rows = nu.shape[0]
    first = torch.ceil(nu * n - (_BAND + _SLACK))
    last = torch.floor(nu * n + (_BAND + _SLACK))
    bins = first[:, :, None] + torch.arange(2 * _BAND + 1, dtype=torch.float64, device=nu.device)
    inside = (bins <= last[:, :, None]) & (bins >= 1) & (bins <= (n - 1) // 2)
    places = bins.clamp(0, n // 2).long().reshape(rows, -1)
    real = spectrum.real.gather(1, places).reshape(bins.shape)
    imag = spectrum.imag.gather(1, places).reshape(bins.shape)
    return bins, inside, (real, imag)


def _by_regressor(per_tone: torch.Tensor) -> torch.Tensor:
    """A tone's value (rows, 2) at each regressor of _ORDER, (rows, 6)."""
    return torch.stack([per_tone[:, tone] for tone, _ in _ORDER], dim=1)


@torch.no_grad()
def driven_numbers(inputs: SetInput) -> torch.Tensor:
    """The 26 driven numbers of a batch (the module's account), ``(rows, 26)`` float32 on the recordings' device: 0 for
    a spontaneous recording (no drive, or a drive without tones), NaN for one whose response or drive has a frame that
    is not finite, whether or not the drive holds a tone. Every step is computed on the recordings' device, in float64,
    with no value read back to the processor, and what it holds beside the recordings does not grow with the drive's
    entry points: the drive is read an entry point at a time for its finiteness, then only at the tones' own."""
    r, drive, held = inputs.traces, inputs.drive, inputs.tones
    rows, n = r.shape
    finite = torch.isfinite(r).all(dim=1)
    if drive is not None:
        for one in drive.unbind(1):
            finite = finite & torch.isfinite(one).all(dim=1)
    if drive is None or held is None or rows == 0 or n == 0:
        nothing = torch.zeros((rows, len(DRIVEN_NAMES)), dtype=torch.float32, device=r.device)
        return torch.where(finite[:, None], nothing, torch.full_like(nothing, math.nan))
    entries = drive.shape[1]
    nu, entry, readable = _tones(held, inputs.frame_interval, entries, n)
    # the response's spread and its spectrum at each tone's band, while nothing else is held (a recording that is not
    # finite as zeros, its row then NaN)
    wide = torch.where(finite[:, None], r, torch.zeros((), dtype=r.dtype, device=r.device)).double()
    whole = row_sums(wide)
    centred = wide - (whole / n)[:, None]
    spread = torch.sqrt(row_sums(centred * centred) / n)   # over n: the population standard deviation, numpy's ddof 0
    del centred
    bins, inside, (x_real, x_imag) = _band(_rfft(wide, n), nu, n)
    del wide
    # the drive at each tone's entry point (rows, tracks, frames), gathered: with one entry point, its one track; each
    # track's sum and sum of squares, then its sums against the fundamentals
    tracks = drive if entries == 1 else drive.gather(1, entry[:, :, None].expand(rows, 2, n))
    per_track = [_sum_and_squares(track) for track in tracks.unbind(1)]
    totals = torch.stack([total for total, _ in per_track], dim=1).expand(rows, 2)
    powers = torch.stack([power for _, power in per_track], dim=1).expand(rows, 2)
    on_response, on_drive = _frame_sums(r, tracks, nu)
    del tracks
    # every regressor's frequency in the order of _ORDER, the fundamentals first: the drive's fits are on a constant
    # and the fundamentals, the first five columns of the response's
    nus = torch.stack([nu[:, tone] * k for tone, k in _ORDER], dim=1)
    gram = _gram(nus, n)
    # the drive's fit at each tone (rows, 2 fits): its entry point's drive on a constant and the fundamentals of the
    # tones on that entry point, the lower tone's kept first
    lower = readable[:, :1] & (entry[:, :1] == entry)
    upper = readable[:, 1:] & (entry[:, 1:] == entry) & (~lower | _apart(nu[:, :1], nu[:, 1:], n))
    rhs = torch.stack([totals] + [sums.expand(rows, 2) for sums in on_drive], dim=2)
    matrix, rhs = _kept_only(gram[:, None, :5, :5].expand(rows, 2, 5, 5), rhs, torch.stack([lower, upper], dim=2))
    solved = _solve(matrix.reshape(2 * rows, 5, 5), rhs.reshape(2 * rows, 5)).reshape(rows, 2, 5)
    a = torch.stack([solved[:, 0, 1], solved[:, 1, 3]], dim=1)
    b = torch.stack([solved[:, 0, 2], solved[:, 1, 4]], dim=1)
    size = torch.sqrt(a * a + b * b)
    present = size > _AMPLITUDE_FLOOR * torch.sqrt(powers / n)
    safe = torch.where(present, size, torch.ones_like(size))
    amplitude = _by_regressor(torch.where(present, size, torch.zeros_like(size)))
    unit_real = _by_regressor(torch.where(present, b / safe, torch.ones_like(b)))
    unit_imag = _by_regressor(torch.where(present, a / safe, torch.zeros_like(a)))
    # the response's fit: a constant and every multiple read, kept in the order of _ORDER
    base = (spread > 0)[:, None] & (amplitude > 0) & _alone(nus, n)
    apart = _apart(nus[:, :, None], nus[:, None, :], n)
    kept = []
    for j in range(len(_ORDER)):
        keep = base[:, j]
        for i in range(j):
            keep = keep & (~kept[i] | apart[:, i, j])
        kept.append(keep)
    kept = torch.stack(kept, dim=1)
    matrix, rhs = _kept_only(gram, torch.stack([whole, *on_response], dim=1), kept)
    solved = _solve(matrix, rhs)
    a, b = solved[:, 1::2], solved[:, 2::2]
    size = torch.sqrt(a * a + b * b)
    # M_r floored at 1e-6 of the response's population standard deviation (over n, numpy's ddof 0), over M_d
    gain = (torch.log(torch.maximum(size, _AMPLITUDE_FLOOR * spread[:, None]))
            - torch.log(torch.where(kept, amplitude, torch.ones_like(amplitude))))
    has = size > 0
    safe = torch.where(has, size, torch.ones_like(size))
    real = torch.where(has, b / safe, torch.ones_like(safe))
    imag = torch.where(has, a / safe, torch.zeros_like(safe))
    for first in (0, 2, 4):   # times the conjugate of the drive's unit phasor, k times: all, then k >= 2, then k = 3
        here_real, here_imag = real[:, first:], imag[:, first:]
        by_real, by_imag = unit_real[:, first:], unit_imag[:, first:]
        real = torch.cat([real[:, :first], here_real * by_real + here_imag * by_imag], dim=1)
        imag = torch.cat([imag[:, :first], here_imag * by_real - here_real * by_imag], dim=1)
    zero = torch.zeros_like(gain)
    gain, real, imag = torch.where(kept, gain, zero), torch.where(kept, real, zero), torch.where(kept, imag, zero)
    # the coherence: the residual's DFT in each tone's band (rows, 2, 5), the response's less every fitted sinusoid's
    at = (bins / n)[..., None]
    plus_re, plus_im = _dirichlet(nus[:, None, None, :] - at, n)
    minus_re, minus_im = _dirichlet(-nus[:, None, None, :] - at, n)
    a_j, b_j = a[:, None, None, :], b[:, None, None, :]
    fit_real = (a_j * (plus_re + minus_re) + b_j * (plus_im - minus_im)) / 2
    fit_imag = (a_j * (plus_im + minus_im) - b_j * (plus_re - minus_re)) / 2
    for j in range(len(_ORDER)):
        x_real, x_imag = x_real - fit_real[..., j], x_imag - fit_imag[..., j]
    power = 2 * (x_real * x_real + x_imag * x_imag) / (n * n)
    power = torch.where(inside, power, torch.zeros_like(power))
    rest = power[..., 0]
    for i in range(1, 2 * _BAND + 1):
        rest = rest + power[..., i]
    line = size[:, :2] * size[:, :2] / 2
    total = line + rest
    read = kept[:, :2] & (total > 0)
    coherence = torch.where(read, line / torch.where(read, total, torch.ones_like(total)), torch.zeros_like(total))
    out = {}
    for j, (tone, k) in enumerate(_ORDER):
        name = f"tone{tone + 1}"
        out[f"{name}_gain_{k}f"], out[f"{name}_present_{k}f"] = gain[:, j], kept[:, j].double()
        out[f"{name}_phase_cos_{k}f"], out[f"{name}_phase_sin_{k}f"] = real[:, j], imag[:, j]
    for tone in (0, 1):
        out[f"tone{tone + 1}_coherence"] = coherence[:, tone]
    numbers = torch.stack([out[name] for name in DRIVEN_NAMES], dim=1)
    numbers = torch.where(finite[:, None], numbers, torch.full_like(numbers, math.nan))
    return numbers.to(torch.float32)


@torch.no_grad()
def version_3(inputs: SetInput) -> torch.Tensor:
    """The generic set, version 3, of a batch (the module's account): version 2's 47 numbers, then the 26 driven
    numbers, ``(rows, 73)`` float32 on the recordings' device."""
    return torch.cat([version_2(inputs.traces, inputs.frame_interval), driven_numbers(inputs)], dim=1)
