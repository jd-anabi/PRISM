"""What the set encoder keeps of the hybrid representation of a recording: the flat input of a recording's reduced
rows, the scaling's type, the convolutions the encoder's learned branches are built of, and the check of whether a
recording is like the rows a network was trained on.

WHAT IT READS. Recordings reduced as the trainer's simulation call reduces them: a ``Reduced``, which lives in a module
of its own (core/SBI/reduced.py) so that this module reads it without importing that call (through it
the drives of an experiment are reached, and they are reached from the recordings' path alone). Each row holds its
trace, the recording less its mean over its standard deviation; its offset, the mean; its log scale, the log of the
deviation; the chosen sets' numbers, in the order chosen; and whether all of these are finite. ``pack`` lays the rows a
caller names out as one flat input, which the element spread's reader reads, on the device asked for: each row's trace,
then its numbers, then its offset and its log scale, so that its last columns are in the scaling's order. Rows whose
traces are in pinned memory, as a pass leaves them, are gathered into pinned memory and copied to a card without
waiting; others are copied as they are.

THE SCALING (``Scaling``): each number's, the offset's and the log scale's bounds, at which it is clipped, and the
clipped values' mean and standard deviation, by which it is standardised. The set encoder fits it
(core/SBI/set_encoder.py, ``fit_set_scaling``) and holds it in its buffers; the in-distribution check measures a
recording's excursions against its range.

THE CONVOLUTIONS (``convolutions``): one-dimensional convolutions of the widths asked for, each padded by half its
kernel and followed by a GELU, of which the set encoder builds its learned branches.

THE IN-DISTRIBUTION CHECK, in two parts. The representation's: its mean and covariance over a training's finite rows
(``fit_spread``) and a recording's squared Mahalanobis distance from them (``distances``). Its inputs': how far each of
a recording's numbers, offset and log scale lies beyond the scaling's range, in units of the range's width, the largest
of them (``excursions``); a range of no width (a number that never moved over the training rows, such as a flag whose
other value is rarer there than the clipping's percentile) is taken as one unit wide, as the scaling takes a standard
deviation of 0 as 1. The clipping hides such a recording from the representation, so the second part catches what the
first cannot: an amplitude outside the box, which the log scale alone carries, or a flag's value the training rows did
not hold. Each part's threshold is the 99.9th percentile of its score over a validation's finite rows; a threshold that
is not finite, past which no recording lies, is said in a warning record. A row that is not finite lies infinitely far
by both, and so does a finite row whose score is not finite (a network that returns NaN for it, or a bound that is
not a number): a NaN score would lie past no threshold, and NaN among a validation's scores would make the threshold
NaN.

A network's representations are computed 1,024 rows at a time, in float32 on its device, and its distances and
excursions in double precision on the processor. Nothing here writes a
file. Both front ends reach this module through the set encoder, the set records and the inference from sets of
recordings: the command line's ``sets`` family (core/tool/sets.py), and the window's steps on sets of recordings.
"""
from __future__ import annotations

import itertools
import logging
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from core.SBI.reduced import Reduced

log = logging.getLogger(__name__)

# The percentile each check's threshold is set at.
_THRESHOLD_AT = 99.9
# The rows whose representations are computed at once outside a training.
_CHUNK = 1024


@dataclass(frozen=True, eq=False)
class Scaling:
    """How the network clips and standardises a row's inputs (the module's account): each of ``lo``, ``hi``, ``mean``
    and ``std`` is ``(width + 2,)`` float32 on the processor, in the order the inputs are packed, the chosen numbers
    first, then the offset and the log scale. An input is clipped at ``lo`` and ``hi``, less ``mean``, over ``std``."""
    lo: torch.Tensor
    hi: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor


@dataclass(frozen=True, eq=False)
class Spread:
    """The in-distribution check fitted on a training (the module's account): ``mean`` (width,) and ``precision``
    (width, width), the representation's mean and the inverse of its covariance over the training's finite rows, float64
    on the processor; ``distance_threshold``, the 99.9th percentile of the squared distance over the validation's finite
    rows; ``scaling``, the network's, whose range an excursion is measured against; and ``excursion_threshold``, the
    99.9th percentile of the excursion over the validation's finite rows. A score past its threshold flags a
    recording."""
    mean: torch.Tensor
    precision: torch.Tensor
    distance_threshold: float
    scaling: Scaling
    excursion_threshold: float


# ── the scaling ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _inputs(reduced: Reduced) -> torch.Tensor:
    """Each row's numbers, then its offset and its log scale: ``(rows, width + 2)``, in the scaling's order."""
    return torch.cat([reduced.statistics, reduced.offset[:, None], reduced.log_scale[:, None]], dim=1)


def _finite_rows(reduced: Reduced, reader: str) -> torch.Tensor:
    """The places of ``reduced``'s finite rows, ``reader`` (what reads them) refused with a ValueError when none is."""
    finite = torch.nonzero(reduced.finite.to("cpu")).squeeze(1)
    if finite.numel() == 0:
        raise ValueError(f"{reader} reads finite rows alone, and no row is finite among the {reduced.finite.numel():,} "
                         f"handed in.")
    return finite


# ── the input ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def pack(reduced: Reduced, index, device) -> torch.Tensor:
    """The rows ``index`` of ``reduced`` (a ``Reduced``), in that order, as the flat input the network reads: ``(rows,
    frames + width + 2)`` float32 on ``device``, each row's trace, then its numbers, then its offset and its log scale.
    Gathered into pinned memory and copied without waiting when the traces are pinned and ``device`` is a card;
    gathered and copied as they are otherwise."""
    device = torch.device(device)
    index = torch.as_tensor(index).to(device="cpu", dtype=torch.long)
    frames, width = reduced.traces.shape[1], reduced.statistics.shape[1]
    staged = device.type == "cuda" and reduced.traces.is_pinned()
    packed = torch.empty((index.numel(), frames + width + 2), dtype=torch.float32, pin_memory=staged)
    torch.index_select(reduced.traces, 0, index, out=packed[:, :frames])
    packed[:, frames:frames + width] = reduced.statistics[index]
    packed[:, frames + width] = reduced.offset[index]
    packed[:, frames + width + 1] = reduced.log_scale[index]
    return packed.to(device, non_blocking=staged)


# ── the convolutions ──────────────────────────────────────────────────────────────────────────────────────────────────
def convolutions(channels: int, widths: tuple[int, ...], kernel: int, stride: int) -> nn.Sequential:
    """One-dimensional convolutions of ``widths`` from ``channels``, each of ``kernel`` and ``stride``, padded by half
    its kernel, and each followed by a GELU."""
    layers: list[nn.Module] = []
    for width in widths:
        layers += [nn.Conv1d(channels, width, kernel, stride=stride, padding=kernel // 2), nn.GELU()]
        channels = width
    return nn.Sequential(*layers)


# ── the in-distribution check ─────────────────────────────────────────────────────────────────────────────────────────
def device_of(module: nn.Module) -> torch.device:
    """The device of a module's parameters, or of its buffers; the processor for a module that holds neither."""
    for tensor in itertools.chain(module.parameters(), module.buffers()):
        return tensor.device
    return torch.device("cpu")


@torch.no_grad()
def representations(embedding: nn.Module, reduced: Reduced, index: torch.Tensor) -> torch.Tensor:
    """The representations of ``reduced``'s rows ``index``: ``(rows, width)`` float64 on the processor, computed on the
    network's device ``_CHUNK`` rows at a time, the network in evaluation mode for them and put back as it was."""
    device = device_of(embedding)
    was_training = embedding.training
    embedding.eval()
    try:
        parts = [embedding(pack(reduced, index[first:first + _CHUNK], device)).to("cpu", torch.float64)
                 for first in range(0, index.numel(), _CHUNK)]
    finally:
        embedding.train(was_training)
    return torch.cat(parts)


def _scored(scores: torch.Tensor) -> torch.Tensor:
    """``scores`` with each that is not finite read as infinite."""
    return torch.where(torch.isfinite(scores), scores, torch.full_like(scores, math.inf))


def _squared_distances(seen: torch.Tensor, mean: torch.Tensor, precision: torch.Tensor) -> torch.Tensor:
    """Each representation's squared Mahalanobis distance from ``mean`` under ``precision``, infinite where it is not
    finite."""
    centred = seen - mean
    return _scored(((centred @ precision) * centred).sum(dim=1))


def _threshold(scores: torch.Tensor, score: str) -> float:
    """The 99.9th percentile of ``scores``, each row's ``score``, numpy's linear percentile in double precision. When the
    scores at it are not finite (a network whose representation of some of the validation's finite rows is not), it is
    infinite, no recording lies past it, and a warning record says so."""
    with np.errstate(invalid="ignore"):         # an infinity less an infinity, between two scores that are not finite
        value = float(np.percentile(scores.to("cpu", torch.float64).numpy(), _THRESHOLD_AT))
    if math.isfinite(value):
        return value
    log.warning(f"The in-distribution check's threshold on the {score} is not finite, since the validation's finite rows "
                f"score {score}s that are not: no recording lies past it, so none is flagged by its {score}.")
    return math.inf


def fit_spread(embedding: nn.Module, training: Reduced, validation: Reduced) -> Spread:
    """The in-distribution check of ``embedding`` (a network holding its ``scaling``), from a training's rows and a
    validation's (each a ``Reduced``), each read over its finite rows alone: the representation's mean and the inverse
    of its covariance over the training's, and each score's 99.9th percentile over the validation's. A ValueError when
    no row of either is finite, when the training's finite rows are too few for a covariance of the representation's
    width, or when their covariance cannot be inverted (a representation whose coordinates do not vary independently
    over them: one that never moves, or two that move together, as two equal ones do). A threshold that is not finite
    is said in a warning record."""
    seen = representations(embedding, training, _finite_rows(training, "The spread's mean and covariance"))
    rows, width = seen.shape
    if rows <= width:
        raise ValueError(f"The spread's covariance needs more finite training rows than the representation is wide "
                         f"({width}); {rows} are finite.")
    mean = seen.mean(dim=0)
    centred = seen - mean
    try:
        precision = torch.linalg.inv(centred.T @ centred / (rows - 1))
    except torch.linalg.LinAlgError as err:
        raise ValueError(f"The spread's covariance over the {rows:,} finite training rows cannot be inverted: the "
                         f"representation's {width} coordinates do not vary independently over them (one never moves, "
                         f"or two move together). {err}") from err
    read = _finite_rows(validation, "The spread's thresholds")
    distance = _squared_distances(representations(embedding, validation, read), mean, precision)
    scaling = embedding.scaling
    return Spread(mean=mean, precision=precision, distance_threshold=_threshold(distance, "distance"),
                  scaling=scaling, excursion_threshold=_threshold(excursions(validation, scaling)[read], "excursion"))


def distances(embedding: nn.Module, reduced: Reduced, spread: Spread) -> torch.Tensor:
    """Each row's squared Mahalanobis distance from the spread's mean, its representation by ``embedding``: ``(rows,)``
    float64 on the processor, infinite for a row that is not finite and for a distance that is not."""
    finite = reduced.finite.to("cpu")
    out = torch.full((finite.numel(),), math.inf, dtype=torch.float64)
    read = torch.nonzero(finite).squeeze(1)
    if read.numel():
        out[read] = _squared_distances(representations(embedding, reduced, read), spread.mean, spread.precision)
    return out


def excursions(reduced: Reduced, scaling: Scaling) -> torch.Tensor:
    """Each row's excursion: how far each of its numbers, its offset and its log scale lies beyond the scaling's range,
    from ``lo`` to ``hi``, in units of the range's width (a range of no width taken as one unit wide, as the scaling
    takes a standard deviation of 0 as 1), the largest of them; 0 for a row inside the range. ``(rows,)`` float64 on
    the processor, infinite for a row that is not finite and for an excursion that is not (a bound that is not a
    number)."""
    inputs = _inputs(reduced).to("cpu", torch.float64)
    lo, hi = scaling.lo.to("cpu", torch.float64), scaling.hi.to("cpu", torch.float64)
    beyond = torch.clamp(lo - inputs, min=0.0) + torch.clamp(inputs - hi, min=0.0)
    width = hi - lo
    largest = _scored((beyond / torch.where(width > 0, width, torch.ones_like(width))).amax(dim=1))
    return torch.where(reduced.finite.to("cpu"), largest, torch.full_like(largest, math.inf))
