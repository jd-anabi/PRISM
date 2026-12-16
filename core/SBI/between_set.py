"""The between set: numbers read off a pair of one recording's variables, how the two move together, the set that the
statistic sets' registry (core/SBI/statistic_sets.py) names "between".

THE BETWEEN SET ("between", version 1) is a set of pairs: it reads two recordings of the same frames, a recording's
first and second variables, the first the earlier in the experiment's order, and gives them 19 numbers. Each recording,
of N frames (at least 4), is standardised as the generic set standardises it (z, less its mean over its population
standard deviation), so that an offset or a scale of either changes none of them; frequencies are in cycles a frame and
lags in frames, so that every edge is fixed whatever the model. The numbers, each to be checked against its reference in
the tests (tests/test_between_set.py, which writes the references out with scipy and numpy):
    * coherence_01 .. coherence_09 (group "coherence"): the magnitude-squared coherence of the pair in each of 9 bands,
      the generic set's own band edges (13 log-spaced from 1e-3 to 0.5 cycles a frame, restated here: the generic set
      keeps them to itself) from its fourth band on: 4.73e-3, 7.94e-3, 0.0133, 0.0224, 0.0376, 0.0631, 0.106, 0.178,
      0.299 and 0.5 cycles a frame. The spectra are Welch's: the recording cut into ``SEGMENT`` (256) frames long
      segments, ``STEP`` (128) frames apart, so that each overlaps the next by half, K = (N - 256) // 128 + 1 of them;
      each segment less its own mean and multiplied by a periodic Hann window w; X_s,k the real FFT of the first's s-th
      segment at bin k (k / 256 cycles a frame), Y_s,k the second's. Each bin's spectra are the one-sided densities
      Sxx(k) = c sum_s |X_s,k|^2, Syy(k) = c sum_s |Y_s,k|^2 and Sxy(k) = c sum_s conj(X_s,k) Y_s,k, with
      c = 2 / (K sum w^2), what ``scipy.signal.welch`` and ``scipy.signal.csd`` give at a sampling frequency of 1 with
      these segments, window and detrending (``spectra``). A band holds the bins whose frequency lies in [lo, hi):
      bins 2; 3; 4-5; 6-9; 10-16; 17-27; 28-45; 46-76; and 77-127 (``BINS``), every band at least one; the DC bin and
      the Nyquist bin (128) lie in none.
      Each band's three spectra are summed over its bins, and then its coherence is |Sxy|^2 / (Sxx Syy), from 0 to 1 (a
      ratio whose denominator is 0 reads 0; a value rounding carries past 1 reads 1): summed before the ratio, so that a
      band's coherence is the band's, and a pair related by a filter whose response is about constant over the band
      reads 1 there. A delay between the two lowers it: the cross-spectrum's phase turns across a band's bins by 2 pi
      times the delay times the band's width, and summed it cancels in part (a delay of 5 frames turns it once across
      band 9, 0.2 cycles a frame wide), so that a delayed coupling shows in the cross-correlation, at the lags about its
      delay, more than in the coherences. The generic set's first three bands are left out: below 2 / 256 cycles a frame
      lie only the DC bin and bin 1, which the Hann window's main lobe about DC reaches, where each segment's slow trend
      leaks. A recording shorter than a segment (N < 256) holds none, and reads its 9 coherences 0.
    * xcorr_m64, xcorr_m16, xcorr_m4, xcorr_m1, xcorr_0, xcorr_1, xcorr_4, xcorr_16, xcorr_64 (group
      "cross_correlation"): the cross-correlation at each of ``LAGS``, r(l) = sum_t z1(t) z2(t + l) / sqrt(sum z1^2 sum
      z2^2), the sums over the t at which both frames exist: a positive lag reads the second variable l frames after the
      first, so that a second that follows the first by d frames peaks at l = d. It is ``numpy.correlate(z2, z1,
      "full")`` at N - 1 + l, normalised, and 0 at a lag of N or more. The lags are 0 and every other one of the generic
      set's autocorrelation lags up to 64, 1, 4, 16 and 64, each way: lags spread by factors of four over the time
      scales the autocorrelation reads, each way because a pair's coupling has a direction the autocorrelation does
      not. Each is taken as one sum over the frames, nine sums in all, not by a transform of the whole recording.
    * both_kept: 1. It marks every number of the pair: laid out among several variables' columns
      (``statistic_sets.columns_of``), a pair's numbers, this flag among them, are 0 in a recording whose design hides
      either variable (``statistic_sets.compute_columns``), so that the pair reads as one nothing was measured of.
Group "coherence" holds the 9 coherences, group "cross_correlation" the 9 cross-correlations; either chosen alone brings
the flag.

A pair whose first or second recording is constant, or holds a frame that is not finite, reads a row of NaN, the flag
among it, and its neighbours the numbers they have without it: a coherence and a correlation of a recording that does
not move are 0/0, and a row that is not finite leaves the recording out of what the trainer reads, as a recording with a
frame that is not finite is left out (the generic set reads a constant recording's ratios as 0: they are each one
variable's own, where a pair read as 0 would claim the two independent). A variable a design hides never reaches here
as such: its pair's numbers are put to 0 beside it, whatever its recording holds.

THE SEGMENT LENGTH, AND THE BIAS. Two independent noises do not read a coherence of 0: averaged over n independent
complex samples a coherence is Beta(1, n - 1), of mean 1/n. A band holds K segments times its B bins of samples, not all
independent: segments overlapping by half under a Hann window correlate by 1/6 (their power by 1/36), and every other
one is independent; the window's neighbouring bins correlate by -2/3 (by 4/9 in power) and bins two apart by 1/6 (by
1/36). So the samples a band holds that are independent of one another lie between ceil(K/2) ceil(B/2) and K B, and
two independent noises read a mean coherence between 1/(K B) and 1/(ceil(K/2) ceil(B/2)). 256 frames is the longest
power of two at which the shortest recording of the development family's grid, 1,000 frames (1 s at frames of 1 ms),
holds the five segments that bring a band of one bin's mean to a third at most: it holds 6 (512 would hold 2, and a
band of one bin would read 1/2 to 1 for any pair). The segments held: 6 at 1,000 frames, 77 at 10,000 and 467 at 60,000.
So two independent noises read, in the bands of one bin, a mean between 1/6 and 1/3 at 1,000 frames and between 1/77
and 1/39 at 10,000, and in the widest band (51 bins) between 2.5e-4 and 9.9e-4 at 10,000; measured (400 pairs of 1,000
frames and 200 of 10,000), 0.16 and 0.17 in the bands of one bin at 1,000, 0.014 and 0.016 at 10,000, and 4.3e-4 in
the widest band at 10,000. A pair related by a smooth filter reads above 0.99 in every band at 1,000 frames already.

A BATCH IS ITS ROWS, bit for bit, on the processor and on the card, so that a batch cut into parts of any size gives the
same numbers, as the generic set's are: every number of a row is computed from that row alone, by elementwise
arithmetic (no fused multiply-add, no power, no complex magnitude: each product and sum its own operation), FFTs of
the segments (numpy's on the processor, whose transforms of a row are that row's alone), and sums in an order fixed by
the length alone (``generic_set.row_sums``, the sums over the frames, over each bin's segments and over each band's
bins). torch's own reductions are not used for a sum.

ON THE CARD the set is torch's operations, in float32 for float32 recordings. It shares no transform with the generic
set: the generic set transforms each recording whole, zero-padded to twice its length, inside the graphs it is captured
in (core/SBI/statistics_graphs.py), which hand back its numbers alone, and the coherence reads the transforms of the
segments, other frames; so each recording's segments are transformed here, once for each pair it is in. At its peak the
set holds about 45 bytes a frame of a recording on the card (41 at 1,000 frames), both of the pair's recordings among
them, while it holds both variables' transforms and a product of them (measured at 1, 16, 256 and 1,024 recordings of
1,000, 10,000 and 60,000 frames). Nothing but the reduction's count a frame of each variable
(core/SBI/set_simulation.py, beside_bytes) counts it, and it is held to two variables' count, 48 bytes; the generic
set's own figure lives in its graphs' pool, which this set never touches.

FLOAT32. The recordings are rounded to float32 (to 2^-24 of each value), and every per-frame and per-bin quantity is
float32; each sum is taken in float32 in windows of 64 and only its total widened to double, and every number is formed
from its sums in double. Measured against the same pairs in float64 (the tests' four kinds at 1,000, 10,000 and 60,000
frames, on the processor and on the card), the largest deviations are 5e-7 in a coherence (each bin of a segment's
transform carries about 1e-7 of the segment's power in rounding, a band holding little of it reading the more) and 1e-7
in a cross-correlation. These hold where each variable carries a fair share of its power in each band: in a band holding
less than about 1e-6 of a variable's power a coherence's deviation grows past them (to about 1e-4 at 7e-10 of it,
measured at 1,000 frames), a band that carries no information either way, the training's rows and an observation passing
through the same float32 alike. An amplitude from about 1e-37 costs nothing, the deviations scaled by a power of two
before they are squared (3e-7 at most, measured at scales of 1e-20 and 1e20), and an offset far above the spread costs
the recording's own resolution, as the generic set's do (an offset of 1e3 spreads, 7e-6 in a coherence).

Nothing here writes a file.
"""
from __future__ import annotations

import functools
import math
from typing import NamedTuple

import numpy as np
import torch

from core.SBI import generic_set, statistic_sets

VERSION = 1
#: Each segment's length and the step from one to the next, in frames: each segment overlaps the next by half.
SEGMENT = 256
STEP = SEGMENT // 2
# The generic set's band edges, in cycles a frame, from its fourth band's lower edge (the module's account).
_EDGES = np.geomspace(1e-3, 0.5, 13)[3:]
BANDS: tuple[tuple[float, float], ...] = tuple((float(lo), float(hi)) for lo, hi in zip(_EDGES[:-1], _EDGES[1:]))
_FREQUENCIES = np.arange(SEGMENT // 2 + 1) / SEGMENT


def _band_bins(lo: float, hi: float) -> tuple[int, int]:
    held = np.flatnonzero((_FREQUENCIES >= lo) & (_FREQUENCIES < hi))
    if held.size == 0:
        raise ValueError(f"the between set's band [{lo}, {hi}) holds no bin of a segment of {SEGMENT} frames")
    return int(held[0]), int(held[-1]) + 1


#: Each band's bins of a segment's transform, [first, past), in the bands' order.
BINS: tuple[tuple[int, int], ...] = tuple(_band_bins(lo, hi) for lo, hi in BANDS)
_FIRST, _PAST = BINS[0][0], BINS[-1][1]
#: The cross-correlation's lags, in frames: a positive lag reads the second variable after the first.
LAGS = (-64, -16, -4, -1, 0, 1, 4, 16, 64)

COHERENCE = tuple(f"coherence_{band:02d}" for band in range(1, len(BANDS) + 1))
CROSS_CORRELATION = tuple(f"xcorr_{'m' if lag < 0 else ''}{abs(lag)}" for lag in LAGS)
FLAG = "both_kept"
NAMES = COHERENCE + CROSS_CORRELATION + (FLAG,)
FLAGS = {FLAG: COHERENCE + CROSS_CORRELATION}
GROUPS = {"coherence": COHERENCE, "cross_correlation": CROSS_CORRELATION}

# The periodic Hann window (scipy's "hann" for spectra), and its power, sum w^2.
_HANN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(SEGMENT) / SEGMENT)
_HANN_POWER = float(np.sum(_HANN * _HANN))


@functools.cache
def _window(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """The window on ``device`` in ``dtype``, made once a process for each and kept, so that no batch copies it."""
    return torch.tensor(_HANN, dtype=dtype, device=device)


# ── the pair, standardised ──────────────────────────────────────────────────────────────────────────────────────────
def _standardised(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(z, usable)``: each row less its mean over its population standard deviation, in x's precision, as the generic
    set standardises a recording (the mean taken twice, the deviations scaled by a power of two at least their largest
    before they are squared); ``usable`` marks the rows that are finite and not constant, the others' z being 0."""
    rows, n = x.shape
    lo, hi = torch.aminmax(x, dim=-1)
    usable = torch.isfinite(lo) & torch.isfinite(hi) & (lo < hi)
    zero = torch.zeros(rows, dtype=torch.float64, device=x.device)
    mean = torch.where(usable, generic_set.row_sums(x) / n, zero)
    z = x - mean.to(x.dtype)[:, None]
    z.masked_fill_(~usable[:, None], 0.0)
    rest = generic_set.row_sums(z) / n
    reach = torch.where(usable, torch.maximum(hi.double() - mean, mean - lo.double()), zero)
    scale = torch.exp2(-torch.frexp(reach).exponent.double())     # reach < 2^exponent, so reach * scale < 1
    z.sub_(rest.to(x.dtype)[:, None]).mul_(scale.to(x.dtype)[:, None])
    spread = torch.sqrt(generic_set.row_sums(z * z) / n)
    usable = usable & (spread > 0)
    z.div_(torch.where(spread > 0, spread, torch.ones_like(spread)).to(x.dtype)[:, None])
    z.masked_fill_(~usable[:, None], 0.0)
    return z, usable


def _pair(first, second) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The pair's recordings standardised, ``(z1, z2, usable)``, ``usable`` marking the rows whose two recordings are
    each finite and not constant. A TypeError for what is not two ``SetInput``s; a ValueError for recordings that are
    not of the same rows and frames on one device in one precision, or are shorter than 4 frames."""
    for one in (first, second):
        if not isinstance(one, statistic_sets.SetInput):
            raise TypeError(f"the between set reads a pair of SetInputs, one a variable; got {type(one).__name__}")
    x, y = first.traces, second.traces
    if x.shape != y.shape or x.device != y.device or x.dtype != y.dtype:
        raise ValueError(f"the between set reads a pair of recordings of the same rows and frames on one device in one "
                         f"precision; got {tuple(x.shape)} {x.dtype} on {x.device} and {tuple(y.shape)} {y.dtype} on "
                         f"{y.device}")
    if x.shape[1] < 4:
        raise ValueError(f"the between set needs recordings of at least 4 frames; these have {x.shape[1]} frames")
    z1, usable1 = _standardised(x)
    z2, usable2 = _standardised(y)
    return z1, z2, usable1 & usable2


# ── the coherence ───────────────────────────────────────────────────────────────────────────────────────────────────
class Spectra(NamedTuple):
    """A batch of pairs' spectra summed over each band's bins, each ``(rows, len(BANDS))`` float64: the first's and the
    second's auto-spectra and the cross-spectrum's real and imaginary parts, one-sided densities at a sampling frequency
    of 1 (the module's account)."""
    xx: torch.Tensor
    yy: torch.Tensor
    xy_real: torch.Tensor
    xy_imag: torch.Tensor


def _rfft(x: torch.Tensor) -> torch.Tensor:
    if x.device.type == "cpu":
        return torch.from_numpy(np.fft.rfft(x.numpy(), axis=-1))
    return torch.fft.rfft(x, dim=-1)


def _segments(z: torch.Tensor) -> int:
    return (z.shape[1] - SEGMENT) // STEP + 1 if z.shape[1] >= SEGMENT else 0


def _transformed(z: torch.Tensor) -> torch.Tensor:
    """Each row's segments, each less its own mean and windowed, transformed: ``(rows, segments, bins)`` complex, the
    bins the bands hold, ``_FIRST`` to ``_PAST``."""
    rows, count = z.shape[0], _segments(z)
    held = z.unfold(1, SEGMENT, STEP).contiguous()
    mean = generic_set.row_sums(held.view(rows * count, SEGMENT)) / SEGMENT
    held.sub_(mean.to(z.dtype).view(rows, count, 1)).mul_(_window(z.device, z.dtype))
    return _rfft(held)[..., _FIRST:_PAST]


def _over_segments(t: torch.Tensor) -> torch.Tensor:
    """``(rows, segments, bins)`` summed over the segments: ``(rows, bins)`` float64."""
    rows, count, bins = t.shape
    return generic_set.row_sums(t.transpose(1, 2).reshape(rows * bins, count)).view(rows, bins)


def _banded(per_bin: torch.Tensor, scale: float) -> torch.Tensor:
    """``(rows, bins)`` float64 summed over each band's bins and scaled: ``(rows, len(BANDS))``."""
    return torch.stack([generic_set.row_sums(per_bin[:, first - _FIRST:past - _FIRST]) for first, past in BINS],
                       dim=1) * scale


def _spectra(z1: torch.Tensor, z2: torch.Tensor) -> Spectra:
    rows, count = z1.shape[0], _segments(z1)
    if count == 0:
        zeros = torch.zeros((rows, len(BANDS)), dtype=torch.float64, device=z1.device)
        return Spectra(zeros, zeros.clone(), zeros.clone(), zeros.clone())
    first = _transformed(z1)
    second = _transformed(z2)
    xr, xi, yr, yi = first.real, first.imag, second.real, second.imag
    scale = 2.0 / (_HANN_POWER * count)
    xx = _banded(_over_segments(xr * xr + xi * xi), scale)
    yy = _banded(_over_segments(yr * yr + yi * yi), scale)
    xy_real = _banded(_over_segments(xr * yr + xi * yi), scale)
    xy_imag = _banded(_over_segments(xr * yi - xi * yr), scale)
    return Spectra(xx, yy, xy_real, xy_imag)


def _coherence(spectra: Spectra) -> torch.Tensor:
    across = spectra.xy_real * spectra.xy_real + spectra.xy_imag * spectra.xy_imag
    within = spectra.xx * spectra.yy
    nonzero = within > 0
    ratio = across / torch.where(nonzero, within, torch.ones_like(within))
    return torch.clamp(torch.where(nonzero, ratio, torch.zeros_like(within)), max=1.0)


@torch.no_grad()
def spectra(first, second) -> Spectra:
    """The pair's spectra summed over each band's bins (``Spectra``), of two ``SetInput``s of the same recordings'
    shape, device and precision: what each band's coherence is formed from, in double from sums taken in the
    recordings' precision; 0 for a recording shorter than a segment, and for a row that is constant or not finite."""
    z1, z2, _usable = _pair(first, second)
    return _spectra(z1, z2)


# ── the cross-correlation ───────────────────────────────────────────────────────────────────────────────────────────
def _cross_correlation(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    rows, n = z1.shape
    norm = torch.sqrt(generic_set.row_sums(z1 * z1) * generic_set.row_sums(z2 * z2))
    nonzero = norm > 0
    below = torch.where(nonzero, norm, torch.ones_like(norm))
    zero = torch.zeros(rows, dtype=torch.float64, device=z1.device)
    out = []
    for lag in LAGS:
        if abs(lag) >= n:
            out.append(zero)
            continue
        product = z1[:, :n - lag] * z2[:, lag:] if lag >= 0 else z1[:, -lag:] * z2[:, :n + lag]
        out.append(torch.where(nonzero, generic_set.row_sums(product) / below, zero))
        del product
    return torch.stack(out, dim=1)


@torch.no_grad()
def cross_correlation(first, second) -> torch.Tensor:
    """The pair's cross-correlation at each of ``LAGS``, ``(rows, len(LAGS))`` float64, of two ``SetInput``s of the
    same recordings' shape, device and precision, from sums taken in the recordings' precision; 0 for a row that is
    constant or not finite."""
    z1, z2, _usable = _pair(first, second)
    return _cross_correlation(z1, z2)


# ── the set ─────────────────────────────────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def compute(first, second) -> torch.Tensor:
    """The between set's numbers of a batch of pairs (the module's account), ``(rows, 19)`` float32 on the recordings'
    device: ``first`` and ``second``, a ``SetInput`` each, the pair's first and second variables' recordings of the
    same rows and frames on one device in one precision. A row whose first or second recording is constant or has a
    frame that is not finite is NaN. A TypeError for what is not two ``SetInput``s; a ValueError for recordings that
    are not such a pair, or are shorter than 4 frames."""
    z1, z2, usable = _pair(first, second)
    rows = z1.shape[0]
    if rows == 0:
        return torch.empty((0, len(NAMES)), dtype=torch.float32, device=z1.device)
    correlations = _cross_correlation(z1, z2)
    coherences = _coherence(_spectra(z1, z2))
    flag = torch.ones((rows, 1), dtype=torch.float64, device=z1.device)
    numbers = torch.cat([coherences, correlations, flag], dim=1).to(torch.float32)
    return numbers.masked_fill_(~usable[:, None], math.nan)


BETWEEN = statistic_sets.StatisticSet(name="between", version=VERSION, names=NAMES, flags=FLAGS, groups=GROUPS,
                                      compute=compute, pairs=True)
# The registry takes the set here, whichever of the two modules is imported first: the statistic sets import this
# module last of all, and this module reads them whole.
statistic_sets.SETS[BETWEEN.name] = BETWEEN
