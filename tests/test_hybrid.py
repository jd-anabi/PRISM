"""The hybrid representation (core/SBI/hybrid.py): the network that reads a recording's standardised trace, its offset
and log scale and the chosen statistic sets' numbers; the scaling it holds; and the in-distribution check.

WHAT THESE LOCK DOWN, on synthetic rows, on the processor:
    * The flat input holds each row's trace, then its numbers, then its offset and its log scale; the network reads every
      part of it, at 1,000 frames and at 60,000, into a representation 32 wide; without its learned part it reads the
      numbers, the offset and the log scale alone; a choice with nothing to read, and a scaling of another width, are
      refused.
    * The scaling clips each input at its 0.1 and 99.9 percentiles over the finite rows, as numpy computes them, and
      standardises it by the clipped values' mean and standard deviation (one of 0 read as 1); the network holds it in
      buffers alone, which no training step moves and a loaded state replaces; with no finite row it is refused.
    * The in-distribution check: held-out Gaussian representations' squared distances average their width and an
      outlier is flagged; an input beyond the training range is flagged by its excursion, which the clipping hides from
      the representation; a number constant over the training rows is measured one unit wide, so a flag's rare value
      neither lies infinitely far nor blinds the threshold; a threshold that cannot be finite is said in a warning; the
      spread reads finite rows only; a finite row whose score is not finite lies infinitely far; and a covariance that
      cannot be inverted is refused.
    * What the network reads of a recording is a module of its own: the network imports and annotates with it, and
      neither it nor the flow's builder brings in the row maker.

Nothing here writes a file.
"""
import dataclasses
import logging
import math
import subprocess
import sys
import typing
from pathlib import Path

import numpy as np
import pytest
import torch

from core import rng
from core.SBI.hybrid import HybridEmbedding, Scaling, distances, excursions, fit_scaling, fit_spread, pack
from core.SBI.reduced import Reduced

_REPO = Path(__file__).resolve().parents[1]
_CPU = torch.device("cpu")
_FRAMES = 1_000
# The coefficients' box.
_LOW, _HIGH = 0.1, 0.9


# ── the rows ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def _ar1(phi: torch.Tensor, frames: int, seed: int) -> torch.Tensor:
    """One recording a row, each the AR(1) process x[t] = phi x[t - 1] + e[t] of the row's coefficient, e standard
    normal, started from its stationary law: (rows, frames) float64."""
    noise = torch.randn((phi.numel(), frames), generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    phi = phi.double()
    x = torch.empty_like(noise)
    x[:, 0] = noise[:, 0] / torch.sqrt(1 - phi * phi)
    for t in range(1, frames):
        x[:, t] = phi * x[:, t - 1] + noise[:, t]
    return x


def _reduced(recorded: torch.Tensor, numbers: torch.Tensor | None = None) -> Reduced:
    """Recordings reduced by hand as the trainer's simulation call reduces them: each trace less its mean over its
    population standard deviation, the mean as the offset, the deviation's log as the log scale, the numbers handed in
    (none by default), and whether all of these are finite; no final state."""
    x = recorded.double()
    rows = x.shape[0]
    mean = x.mean(dim=1)
    deviation = x.std(dim=1, correction=0)
    traces = ((x - mean[:, None]) / deviation[:, None]).float()
    numbers = torch.empty((rows, 0)) if numbers is None else numbers.float()
    offset, log_scale = mean.float(), torch.log(deviation).float()
    finite = (torch.isfinite(traces).all(dim=1) & torch.isfinite(offset) & torch.isfinite(log_scale)
              & torch.isfinite(numbers).all(dim=1))
    return Reduced(traces=traces, offset=offset, log_scale=log_scale, statistics=numbers, finite=finite,
                   final=torch.empty((rows, 0)))


def _by_hand(traces, offset, log_scale, numbers, finite=None) -> Reduced:
    """A ``Reduced`` of the parts handed in, every row finite unless ``finite`` says otherwise."""
    rows = traces.shape[0]
    finite = torch.ones(rows, dtype=torch.bool) if finite is None else finite
    return Reduced(traces=traces.float(), offset=offset.float(), log_scale=log_scale.float(),
                   statistics=numbers.float(), finite=finite, final=torch.empty((rows, 0)))


def _rows_of(reduced: Reduced, keep: torch.Tensor) -> Reduced:
    """The rows ``keep`` of ``reduced``."""
    return Reduced(**{field.name: getattr(reduced, field.name)[keep] for field in dataclasses.fields(Reduced)})


def _embedding(reduced: Reduced, *, learned: bool = True, seed: int = 0) -> HybridEmbedding:
    """A network for ``reduced``'s rows, its scaling fitted on them, its weights drawn from a seed of its own."""
    with rng.seeded(seed, _CPU):
        return HybridEmbedding(reduced.traces.shape[1], reduced.statistics.shape[1], fit_scaling(reduced),
                               learned=learned)


def _wide(width: int) -> Scaling:
    """A scaling of ``width`` numbers whose bounds no input here reaches, standardising by nothing."""
    columns = width + 2
    return Scaling(lo=torch.full((columns,), -50.0), hi=torch.full((columns,), 50.0), mean=torch.zeros(columns),
                   std=torch.ones(columns))


class _Leading(torch.nn.Module):
    """A stand-in for a trained network whose representation is its input's first ``width`` columns, a row's trace's
    first frames: Gaussian when the traces are."""

    def __init__(self, width: int, scaling: Scaling | None = None):
        super().__init__()
        self.width, self.scaling = width, scaling

    def forward(self, x):
        return x[:, :self.width]


# ── the network ───────────────────────────────────────────────────────────────────────────────────────────────────────
def test_the_network_reads_trace_offset_scale_and_numbers():
    """The flat input holds each row's trace, then its numbers, then its offset and its log scale, on the processor
    from rows that are not in pinned memory; the network reads every part of it, at the shortest recording and at the
    longest, into a representation 32 wide."""
    width = 5
    for frames in (1_000, 60_000):
        generator = torch.Generator().manual_seed(frames)
        reduced = _reduced(torch.randn((3, frames), generator=generator, dtype=torch.float64),
                           torch.randn((3, width), generator=generator))
        index = torch.tensor([2, 0])
        x = pack(reduced, index, "cpu")
        assert x.shape == (2, frames + width + 2) and x.dtype == torch.float32 and x.device == _CPU
        assert torch.equal(x[:, :frames], reduced.traces[index])
        assert torch.equal(x[:, frames:frames + width], reduced.statistics[index])
        assert torch.equal(x[:, -2], reduced.offset[index]) and torch.equal(x[:, -1], reduced.log_scale[index])
        with rng.seeded(0, _CPU):
            network = HybridEmbedding(frames, width, _wide(width))
        out = network(x)
        assert out.shape == (2, 32) and bool(torch.isfinite(out).all())
        for part in (slice(0, frames), slice(frames, frames + 1), slice(-2, -1), slice(-1, None)):
            moved = x.clone()
            moved[:, part] += 0.5
            assert not torch.allclose(network(moved), out), (frames, part)


def test_the_learned_part_can_be_switched_off():
    """Without its learned part the network holds no convolution and reads the numbers, the offset and the log scale
    alone: a trace changes nothing, a number does, and its join reads the scaled inputs alone; with it, the join reads
    each branch's mean and maximum over time beside them."""
    width = 4
    generator = torch.Generator().manual_seed(4)
    reduced = _reduced(torch.randn((3, _FRAMES), generator=generator, dtype=torch.float64),
                       torch.randn((3, width), generator=generator))
    x = pack(reduced, torch.arange(3), "cpu")
    with rng.seeded(0, _CPU):
        numbers_only = HybridEmbedding(_FRAMES, width, _wide(width), learned=False)
        whole = HybridEmbedding(_FRAMES, width, _wide(width))

    def joins(network):
        return [(m.in_features, m.out_features) for m in network.modules() if isinstance(m, torch.nn.Linear)]

    assert not any(isinstance(m, torch.nn.Conv1d) for m in numbers_only.modules())
    assert sum(isinstance(m, torch.nn.Conv1d) for m in whole.modules()) == 6 + 3
    assert joins(numbers_only) == [(width + 2, 128), (128, 32)]
    assert joins(whole) == [(2 * 64 + 2 * 64 + width + 2, 128), (128, 32)]
    out = numbers_only(x)
    moved = x.clone()
    moved[:, :_FRAMES] = torch.randn((3, _FRAMES), generator=generator)
    assert torch.equal(numbers_only(moved), out)
    moved = x.clone()
    moved[:, _FRAMES] += 1.0
    assert not torch.allclose(numbers_only(moved), out)


def test_a_choice_with_nothing_to_read_is_refused():
    """A choice holds at least one part: no learned part and no numbers is refused, saying so; the learned part alone,
    and numbers alone, are each a choice."""
    with pytest.raises(ValueError, match="nothing to read"):
        HybridEmbedding(_FRAMES, 0, _wide(0), learned=False)
    HybridEmbedding(_FRAMES, 0, _wide(0))
    HybridEmbedding(_FRAMES, 3, _wide(3), learned=False)


def test_a_scaling_of_another_width_is_refused():
    """The scaling holds the numbers' columns, then the offset's and the log scale's: one of another width is refused,
    naming what it holds and what the network reads."""
    with pytest.raises(ValueError, match=r"holds 4 columns.*reads 6"):
        HybridEmbedding(_FRAMES, 4, _wide(2))


# ── the scaling ───────────────────────────────────────────────────────────────────────────────────────────────────────
def test_the_scaling_clips_at_the_percentiles_and_is_frozen():
    """The scaling's bounds are each input's 0.1 and 99.9 percentiles over the rows, as numpy computes them, its mean
    and standard deviation the clipped values' (a constant number's deviation of 0 read as 1). The network clips each
    input at the bounds and standardises it by them, from buffers that are no parameters and that a training step
    leaves as they were."""
    rows, frames = 2_000, 64
    generator = torch.Generator().manual_seed(5)
    recorded = (torch.randn((rows, frames), generator=generator, dtype=torch.float64)
                * torch.exp(torch.randn((rows, 1), generator=generator, dtype=torch.float64))
                + 3 * torch.randn((rows, 1), generator=generator, dtype=torch.float64))
    heavy = torch.tan(math.pi * (torch.rand((rows, 2), generator=generator) - 0.5))      # Cauchy: long tails to clip
    reduced = _reduced(recorded, torch.cat([heavy, torch.ones((rows, 1))], dim=1))
    scaling = fit_scaling(reduced)
    columns = torch.cat([reduced.statistics, reduced.offset[:, None], reduced.log_scale[:, None]], dim=1).double()
    columns = columns.numpy()
    lo, hi = np.percentile(columns, 0.1, axis=0), np.percentile(columns, 99.9, axis=0)
    clipped = np.clip(columns, lo, hi)
    std = clipped.std(axis=0)
    assert std[2] == 0.0
    std[2] = 1.0
    for got, want in ((scaling.lo, lo), (scaling.hi, hi), (scaling.mean, clipped.mean(axis=0)), (scaling.std, std)):
        assert got.shape == (3 + 2,) and got.dtype == torch.float32
        np.testing.assert_allclose(got.numpy(), want, rtol=1e-6, atol=1e-7)
    assert lo[0] > float(heavy[:, 0].min()) and hi[0] < float(heavy[:, 0].max())

    with rng.seeded(0, _CPU):
        network = HybridEmbedding(frames, 3, scaling, learned=False)
    buffers = dict(network.named_buffers())
    assert {"lo", "hi", "mean", "std"} <= set(buffers)
    assert not {name.rsplit(".", 1)[-1] for name, _p in network.named_parameters()} & {"lo", "hi", "mean", "std"}
    x = pack(reduced, torch.arange(8), "cpu")
    seen = []
    handle = network.join[0].register_forward_hook(lambda _module, args, _out: seen.append(args[0].detach()))
    network(x)
    handle.remove()
    inputs = x[:, frames:]
    want = (torch.minimum(torch.maximum(inputs, scaling.lo), scaling.hi) - scaling.mean) / scaling.std
    assert torch.allclose(seen[0], want)
    beyond, at = x.clone(), x.clone()
    beyond[:, frames] = float(scaling.hi[0]) + 1e6
    at[:, frames] = float(scaling.hi[0])
    assert torch.equal(network(beyond), network(at))

    kept = {name: value.clone() for name, value in network.named_buffers()}
    before = [p.detach().clone() for p in network.parameters()]
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-2)
    network(x).pow(2).sum().backward()
    optimizer.step()
    assert all(torch.equal(value, kept[name]) for name, value in network.named_buffers())
    assert any(not torch.equal(p, b) for p, b in zip(network.parameters(), before))


def test_the_scaling_ignores_non_finite_rows_and_refuses_when_none_are_left():
    """Rows that are not finite (a frame, a number or the offset not finite, or a row marked so whose numbers are finite
    but far out) are left out: the scaling is the one fitted on the finite rows alone, bit for bit. With no finite row
    it is refused."""
    rows = 400
    generator = torch.Generator().manual_seed(6)
    reduced = _reduced(torch.randn((rows, 50), generator=generator, dtype=torch.float64),
                       torch.randn((rows, 3), generator=generator))
    traces, offset, numbers = reduced.traces.clone(), reduced.offset.clone(), reduced.statistics.clone()
    traces[3, 7], numbers[50, 1], offset[51], numbers[399, 0] = math.nan, math.nan, math.inf, 1e30
    finite = reduced.finite.clone()
    bad = torch.tensor([3, 50, 51, 399])
    finite[bad] = False
    spoiled = Reduced(traces=traces, offset=offset, log_scale=reduced.log_scale, statistics=numbers, finite=finite,
                      final=reduced.final)
    keep = torch.ones(rows, dtype=torch.bool)
    keep[bad] = False
    scaling, alone = fit_scaling(spoiled), fit_scaling(_rows_of(reduced, keep))
    for field in ("lo", "hi", "mean", "std"):
        assert torch.equal(getattr(scaling, field), getattr(alone, field)), field
        assert bool(torch.isfinite(getattr(scaling, field)).all()), field
    none_left = dataclasses.replace(spoiled, finite=torch.zeros(rows, dtype=torch.bool))
    with pytest.raises(ValueError, match="no row is finite"):
        fit_scaling(none_left)


def test_the_embedding_reads_its_scaling_from_its_buffers_alone():
    """The network's scaling lives in its buffers alone: a state loaded with other bounds, means and deviations changes
    what the network gives, and the scaling it reports is the loaded one; no attribute of it holds a second copy of the
    one it was built with, which a loaded state would leave behind."""
    phi = torch.linspace(_LOW, _HIGH, 64)
    reduced = _reduced(_ar1(phi, 256, 7), torch.stack([phi, phi * phi], dim=1))
    network = _embedding(reduced, learned=False)
    x = pack(reduced, torch.arange(16), "cpu")
    before = network(x).detach()
    state = network.state_dict()
    other = dict(state, lo=state["lo"] - 1.0, hi=state["hi"] + 1.0, mean=state["mean"] + 0.5, std=state["std"] * 2.0)
    network.load_state_dict(other)
    assert not torch.equal(network(x).detach(), before)
    scaling = network.scaling
    assert all(torch.equal(getattr(scaling, name), other[name]) for name in ("lo", "hi", "mean", "std"))
    copies = [name for module in network.modules() for name, value in vars(module).items()
              if isinstance(value, Scaling)]
    assert copies == [], copies


# ── the in-distribution check ─────────────────────────────────────────────────────────────────────────────────────────
def _gaussian(rows: int, seed: int, frames: int = 40) -> Reduced:
    generator = torch.Generator().manual_seed(seed)
    return _by_hand(torch.randn((rows, frames), generator=generator), torch.randn(rows, generator=generator),
                    torch.randn(rows, generator=generator), torch.randn((rows, 2), generator=generator))


def test_held_out_gaussian_representations_pass_and_an_outlier_is_flagged():
    """Representations that are Gaussian, 32 wide: the spread's mean and precision are the training rows', the held-out
    rows' squared distances average about their width, about 0.1 % of them lie past the threshold (within three
    binomial errors), and an outlier lies far past it."""
    width, rows = 32, 4_000
    training, validation, held_out = _gaussian(rows, 1), _gaussian(rows, 2), _gaussian(rows, 3)
    embedding = _Leading(width, fit_scaling(training))
    spread = fit_spread(embedding, training, validation)
    assert spread.mean.shape == (width,) and spread.precision.shape == (width, width)
    assert spread.scaling is embedding.scaling
    scores = distances(embedding, held_out, spread)
    assert scores.shape == (rows,) and abs(float(scores.mean()) - width) < 1.5, float(scores.mean())
    share = float((scores > spread.distance_threshold).double().mean())
    assert share <= 0.001 + 3 * math.sqrt(0.001 * 0.999 / rows), share
    traces = held_out.traces.clone()
    traces[0, :width] += 10.0
    outlier = dataclasses.replace(held_out, traces=traces)
    assert float(distances(embedding, outlier, spread)[0]) > 10 * spread.distance_threshold


def test_an_input_beyond_the_training_range_is_flagged_by_its_excursion():
    """An input's excursion is its distance beyond the training rows' 0.1 to 99.9 percentile range in units of the
    range's width, the largest of a row's; a row that is not finite lies infinitely far. A recording whose amplitude lies
    beyond the range, which only its log scale carries, reads in the representation as the range's edge, the clipping
    hiding it, and its excursion flags it."""
    rows = 2_000
    training, validation = _gaussian(rows, 4), _gaussian(rows, 5)
    scaling = fit_scaling(training)
    span = scaling.hi - scaling.lo
    numbers = scaling.mean[:2].repeat(4, 1)                      # every input at the training rows' mean, then moved
    offset, log_scale = scaling.mean[2].repeat(4), scaling.mean[3].repeat(4)
    numbers[1, 0] = scaling.lo[0] - 0.5 * span[0]
    log_scale[2] = scaling.hi[3] + 2.0 * span[3]
    numbers[2, 1] = scaling.lo[1] - 0.25 * span[1]
    finite = torch.tensor([True, True, True, False])
    probe = _by_hand(training.traces[:4], offset, log_scale, numbers, finite)
    got = excursions(probe, scaling)
    assert got.shape == (4,)
    assert torch.allclose(got[:3], torch.tensor([0.0, 0.5, 2.0], dtype=got.dtype), atol=1e-5) and got[3] == math.inf

    with rng.seeded(0, _CPU):
        embedding = HybridEmbedding(training.traces.shape[1], 2, scaling, learned=False)
    spread = fit_spread(embedding, training, validation)
    loud = _by_hand(training.traces[:1], offset[:1], scaling.hi[3:] + 10.0 * span[3:], numbers[:1])
    edge = _by_hand(training.traces[:1], offset[:1], scaling.hi[3:], numbers[:1])
    with torch.no_grad():
        assert torch.equal(embedding(pack(loud, torch.arange(1), "cpu")), embedding(pack(edge, torch.arange(1), "cpu")))
    assert float(excursions(loud, spread.scaling)[0]) > spread.excursion_threshold
    assert float(excursions(edge, spread.scaling)[0]) == 0.0


def test_a_number_constant_over_the_training_rows_is_measured_one_unit_wide(caplog):
    """A number constant over the training rows (a flag whose other value is rarer than the clipping's percentile) has a
    range of no width, taken as one unit wide, as the scaling takes a standard deviation of 0 as 1: a held-out row
    differing there lies as many units beyond the range as it differs, a finite excursion. With about 1 % of the
    validation's rows differing there the excursion's threshold is finite, so that a recording whose amplitude lies far
    beyond the range is still flagged; and nothing is said in a warning."""
    rows, width = 2_000, 32
    generator = torch.Generator().manual_seed(11)

    def made(flag: torch.Tensor) -> Reduced:
        return _by_hand(torch.randn((rows, 40), generator=generator), torch.randn(rows, generator=generator),
                        torch.randn(rows, generator=generator),
                        torch.stack([torch.randn(rows, generator=generator), flag], dim=1))

    flipped = torch.ones(rows)
    flipped[::100] = 0.0                                          # 20 of the 2,000 validation rows: 1 %
    training, validation = made(torch.ones(rows)), made(flipped)
    scaling = fit_scaling(training)
    assert float(scaling.lo[1]) == float(scaling.hi[1]) == 1.0
    probe = _by_hand(training.traces[:3], scaling.mean[2].repeat(3), scaling.mean[3].repeat(3),
                     torch.stack([scaling.mean[0].repeat(3), torch.tensor([1.0, 0.0, 3.5])], dim=1))
    assert torch.allclose(excursions(probe, scaling), torch.tensor([0.0, 1.0, 2.5], dtype=torch.float64))
    embedding = _Leading(width, scaling)
    with caplog.at_level(logging.WARNING, logger="core.SBI.hybrid"):
        spread = fit_spread(embedding, training, validation)
    assert spread.excursion_threshold == pytest.approx(1.0) and math.isfinite(spread.distance_threshold)
    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == []
    span = scaling.hi[3:] - scaling.lo[3:]
    loud = _by_hand(training.traces[:1], scaling.mean[2:3], scaling.hi[3:] + 10.0 * span,
                    torch.stack([scaling.mean[0:1], torch.ones(1)], dim=1))
    assert float(excursions(loud, spread.scaling)[0]) > spread.excursion_threshold


class _Overflowing(_Leading):
    """A stand-in for a network gone wrong: its representation is the trace's first frames, but `value` (infinite, or
    not a number) for a row whose first frame is above 40, though every input of the row is finite."""

    def __init__(self, width: int, scaling: Scaling | None = None, value: float = math.inf):
        super().__init__(width, scaling)
        self.value = value

    def forward(self, x):
        out = x[:, :self.width].clone()
        out[x[:, 0] > 40.0] = self.value
        return out


def test_a_finite_row_whose_score_is_not_finite_lies_infinitely_far(caplog):
    """A network whose representation of a finite row is not a number: the row's squared distance reads infinite, as a
    row that is not finite does, and lies past the threshold, where a NaN distance would lie past none (NaN > threshold
    is false); one such row among the validation's 2,000 leaves the distance's threshold finite, the 99.9th percentile
    of the rest, where a NaN among them would make it NaN, and nothing is said in a warning. An excursion that cannot be
    measured, against a bound that is not a number, reads infinite too."""
    rows, width = 2_000, 8
    training, validation = _gaussian(rows, 12), _gaussian(rows, 13)
    traces = validation.traces.clone()
    traces[7, 0] = 50.0
    odd = dataclasses.replace(validation, traces=traces)
    embedding = _Overflowing(width, fit_scaling(training), value=math.nan)
    with caplog.at_level(logging.WARNING, logger="core.SBI.hybrid"):
        spread = fit_spread(embedding, training, odd)
    assert math.isfinite(spread.distance_threshold), spread.distance_threshold
    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == []
    scores = distances(embedding, odd, spread)
    assert scores[7] == math.inf and scores[7] > spread.distance_threshold
    assert bool(torch.isfinite(torch.cat([scores[:7], scores[8:]])).all())
    lo = spread.scaling.lo.clone()
    lo[0] = math.nan
    assert bool((excursions(validation, dataclasses.replace(spread.scaling, lo=lo)) == math.inf).all())


def test_a_covariance_that_cannot_be_inverted_is_refused():
    """A representation that never moves along one of its directions over the training's finite rows (a column held
    at 1) has a covariance that cannot be inverted: the spread is refused with a ValueError saying so, the linear
    algebra's own error its cause."""
    class _Flat(_Leading):
        def forward(self, x):
            out = x[:, :self.width].clone()
            out[:, 1] = 1.0
            return out

    rows, width = 600, 4
    training, validation = _gaussian(rows, 6), _gaussian(rows, 7)
    with pytest.raises(ValueError, match="cannot be inverted") as refused:
        fit_spread(_Flat(width, fit_scaling(training)), training, validation)
    assert isinstance(refused.value.__cause__, torch.linalg.LinAlgError)


def test_a_threshold_that_is_not_finite_is_said_in_a_warning(caplog):
    """A network whose representation of about 1 % of the validation's finite rows is not finite: the distance's
    threshold cannot be finite, so no recording would lie past it; fitting it says so in a warning record, naming the
    distance, and the excursion's threshold, finite, is said nothing of."""
    rows, width = 2_000, 8
    training, validation = _gaussian(rows, 12), _gaussian(rows, 13)
    traces = validation.traces.clone()
    traces[::100, 0] = 50.0
    embedding = _Overflowing(width, fit_scaling(training))
    with caplog.at_level(logging.WARNING, logger="core.SBI.hybrid"):
        spread = fit_spread(embedding, training, dataclasses.replace(validation, traces=traces))
    assert spread.distance_threshold == math.inf and math.isfinite(spread.excursion_threshold)
    warned = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warned) == 1 and "distance" in warned[0] and "not finite" in warned[0], warned


def test_the_spread_reads_finite_rows_only_and_refuses_when_none_are_left():
    """The spread's mean and precision are the finite training rows' alone and its thresholds the finite validation
    rows'; a row that is not finite scores an infinite distance; with no finite row in either set it is refused."""
    width, rows = 4, 600
    training, validation = _gaussian(rows, 6), _gaussian(rows, 7)
    traces = training.traces.clone()
    traces[:5, :width] = 1e6                                     # far out, and marked not finite below
    finite = torch.ones(rows, dtype=torch.bool)
    finite[:5] = False
    spoiled = dataclasses.replace(training, traces=traces, finite=finite)
    embedding = _Leading(width, fit_scaling(training))
    spread, alone = fit_spread(embedding, spoiled, validation), fit_spread(embedding, _rows_of(training, finite),
                                                                           validation)
    assert torch.equal(spread.mean, alone.mean) and torch.equal(spread.precision, alone.precision)
    marked = dataclasses.replace(validation, finite=finite)
    thresholds = fit_spread(embedding, training, marked)
    kept = fit_spread(embedding, training, _rows_of(validation, finite))
    assert (thresholds.distance_threshold, thresholds.excursion_threshold) == (kept.distance_threshold,
                                                                               kept.excursion_threshold)
    assert bool(torch.isinf(distances(embedding, spoiled, spread)[:5]).all())
    nothing = dataclasses.replace(training, finite=torch.zeros(rows, dtype=torch.bool))
    with pytest.raises(ValueError, match="no row is finite"):
        fit_spread(embedding, nothing, validation)
    with pytest.raises(ValueError, match="no row is finite"):
        fit_spread(embedding, training, nothing)


# ── what the network reads ────────────────────────────────────────────────────────────────────────────────────────────
def test_reduced_imports_without_the_row_maker():
    """What the network reads of a recording (``Reduced``) is a module of its own, which the row maker hands back and
    the network imports and annotates with: a fresh interpreter that imports it, the network and the flow's builder
    holds neither the row maker nor the recordings call, through which the drives of an experiment are reached; and
    the annotations of the network's readers of a recording name it."""
    probe = ("import sys\n"
             "import core.SBI.reduced, core.SBI.hybrid, core.SBI.hybrid_training\n"
             "print(sorted(name for name in ('core.SBI.training_rows', 'core.SBI.recordings', 'core.drives')\n"
             "             if name in sys.modules))\n")
    done = subprocess.run([sys.executable, "-c", probe], cwd=str(_REPO), capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]", done.stdout
    from core.SBI import hybrid, reduced, training_rows
    assert training_rows.Reduced is reduced.Reduced
    for reader in (hybrid.fit_scaling, hybrid.pack, hybrid.distances, hybrid.excursions):
        assert typing.get_type_hints(reader)["reduced"] is reduced.Reduced, reader.__name__
