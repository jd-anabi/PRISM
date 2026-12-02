"""The hybrid representation (core/SBI/hybrid.py) and its trainer (core/SBI/hybrid_training.py): the network that reads
a recording's standardised trace, its offset and log scale and the chosen statistic sets' numbers; the scaling it holds;
the trainer and its evaluation; and the two checks.

WHAT THESE LOCK DOWN, on synthetic rows (an AR(1) recording whose coefficient is the parameter, 1,000 frames, a few
hundred rows), on the processor unless marked:
    * The flat input holds each row's trace, then its numbers, then its offset and its log scale; the network reads every
      part of it, at 1,000 frames and at 60,000, into a representation 32 wide; without its learned part it reads the
      numbers, the offset and the log scale alone; a choice with nothing to read, and a scaling of another width, are
      refused.
    * The scaling clips each input at its 0.1 and 99.9 percentiles over the finite rows, as numpy computes them, and
      standardises it by the clipped values' mean and standard deviation (one of 0 read as 1); the network holds it in
      buffers alone, which no training step moves and a loaded state replaces; with no finite row it is refused.
    * A tiny training learns the parameter: the held-out log density stands above the prior's, and the network handed
      back is the one inside the flow, every weight of it moved. A training repeats itself from its seed, bit for bit on
      the processor, and leaves the caller's generators as they were.
    * The recipe: the learning rate halves after its epochs without an improvement, a halving counted once a pass has
      run at its rate, the training stops on its patience and its best state is restored, the wall-clock cap stops it
      and says so, counting from the call's start, the making of fresh rows included; fresh rows are asked for once a
      pass, the last pass's let go first, their rows that are not finite dropped and counted every pass, and a fixed
      set's counted once.
    * The evaluation: a row's log density is the flow's, less the z-scoring's log spread; coverage and narrowing as
      defined, on draws whose coverage is known.
    * The step check passes at chance and fails on a shift. The in-distribution check: held-out Gaussian
      representations' squared distances average their width and an outlier is flagged; an input beyond the training
      range is flagged by its excursion, which the clipping hides from the representation; a number constant over the
      training rows is measured one unit wide, so a flag's rare value neither lies infinitely far nor blinds the
      threshold; a threshold that cannot be finite is said in a warning; the spread reads finite rows only; a finite
      row whose score is not finite lies infinitely far; and a covariance that cannot be inverted is refused.
    * What the trainer reads of a recording is a module of its own: the network and the trainer import and annotate
      with it, and neither brings in the row maker.

Nothing here writes a file.
"""
import dataclasses
import gc
import logging
import math
import subprocess
import sys
import typing
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import rng
from core.SBI import hybrid_training
from core.SBI.hybrid import HybridEmbedding, Scaling, distances, excursions, fit_scaling, fit_spread, pack
from core.SBI.hybrid_training import FLOW, Recipe, Rows, Trained, evaluate, log_densities, step_check, train
from core.SBI.reduced import Reduced

_REPO = Path(__file__).resolve().parents[1]
_CPU = torch.device("cpu")
_FRAMES = 1_000
# The coefficient's box: the prior is uniform on it.
_LOW, _HIGH = 0.1, 0.9
# A small flow for the trainings on the processor: the trainer runs the same code at any size.
_SMALL_FLOW = dict(model="nsf", hidden_features=32, num_transforms=2, num_bins=8)
_TINY = Recipe(batch=64, max_epochs=3, wall_s=600.0)
_INFO = {"epochs", "best_val", "minutes", "stop", "trainable_params", "lr_halvings", "dropped", "passes"}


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


def _lag_one(recorded: torch.Tensor) -> torch.Tensor:
    """Each recording's autocorrelation at a lag of one frame, as one number a row: (rows, 1)."""
    x = recorded.double() - recorded.double().mean(dim=1, keepdim=True)
    return ((x[:, 1:] * x[:, :-1]).sum(dim=1) / (x * x).sum(dim=1))[:, None]


def _coefficients(count: int, seed: int) -> tuple[torch.Tensor, Reduced]:
    """``count`` coefficients drawn uniformly in the box, and their recordings reduced, each with its autocorrelation at
    a lag of one frame as its one number."""
    phi = _LOW + (_HIGH - _LOW) * torch.rand(count, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    recorded = _ar1(phi, _FRAMES, seed + 1)
    return phi, _reduced(recorded, _lag_one(recorded))


@pytest.fixture(scope="module")
def ar1():
    """Training, validation and held-out rows of the AR(1) model, the coefficient z-scored by the training rows' mean
    and standard deviation, and that z-scoring's log spread."""
    (phi, training), (phi_v, validation), (phi_t, test) = (_coefficients(count, seed)
                                                           for count, seed in ((384, 0), (128, 100), (256, 200)))
    mean, sd = phi.mean(), phi.std()

    def theta(values):
        return ((values - mean) / sd).float()[:, None]

    return SimpleNamespace(training=Rows(theta(phi), training), validation=Rows(theta(phi_v), validation),
                           test=Rows(theta(phi_t), test), log_sd_sum=float(torch.log(sd)))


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


def _without_minutes(info: dict) -> dict:
    """How a training went, but for how long it took."""
    return {key: value for key, value in info.items() if key != "minutes"}


class _Leading(torch.nn.Module):
    """A stand-in for a trained network whose representation is its input's first ``width`` columns, a row's trace's
    first frames: Gaussian when the traces are."""

    def __init__(self, width: int, scaling: Scaling | None = None):
        super().__init__()
        self.width, self.scaling = width, scaling

    def forward(self, x):
        return x[:, :self.width]


class _KnownFlow(torch.nn.Module):
    """A stand-in for a trained estimator whose density and draws are known: the log density of the coordinates given
    a row is minus half their sum of squares plus the row's log scale (its last input), and each row's draws are
    ``draws`` (samples, coordinates), the same for every row."""

    def __init__(self, draws: torch.Tensor | None = None):
        super().__init__()
        self.draws = draws

    def log_prob(self, input, condition):
        return -0.5 * (input ** 2).sum(dim=-1) + condition[:, -1]

    def sample(self, sample_shape, condition):
        (samples,) = sample_shape
        assert samples == self.draws.shape[0], (samples, self.draws.shape)
        return self.draws[:, None, :].expand(samples, condition.shape[0], -1).clone()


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


# ── the trainer ───────────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_tiny_training_learns_the_parameter(ar1):
    """A tiny training on a few hundred rows: the held-out log density of the coefficient stands well above the prior's
    (uniform on its box); the network the training hands back is the one inside its flow, and its every weight moved in
    training, its scaling the one it was built with (an sbi that copied the network into the flow would leave the one
    handed back untrained, and the checks that read it, the step check and the spread, reading an untrained network);
    the training says how it went."""
    embedding = _embedding(ar1.training.reduced)
    lo = embedding.lo.clone()
    first = [p.detach().clone() for p in embedding.parameters()]
    recipe = Recipe(batch=64, max_epochs=40, halve_after=3, stop_after=6, wall_s=600.0)
    trained = train(embedding, ar1.training, ar1.validation, recipe=recipe, seed=1, flow=_SMALL_FLOW, device="cpu")
    density = log_densities(trained, ar1.test, ar1.log_sd_sum)
    prior = -math.log(_HIGH - _LOW)
    assert density.shape == (256,) and bool(torch.isfinite(density).all())
    assert float(density.mean()) > prior + 1.0, (float(density.mean()), prior)
    assert any(module is trained.embedding for module in trained.estimator.modules())
    assert all(not torch.equal(p, q) for p, q in zip(trained.embedding.parameters(), first))
    assert torch.equal(trained.embedding.lo, lo)
    info = trained.info
    assert set(info) == _INFO
    assert info["stop"] in ("patience", "max_epochs") and 1 <= info["epochs"] <= 40
    assert info["passes"] == 0 and info["dropped"] == 0 and math.isfinite(info["best_val"])
    assert info["trainable_params"] == sum(p.numel() for p in trained.estimator.parameters() if p.requires_grad)
    assert info["trainable_params"] > sum(p.numel() for p in embedding.parameters())


def test_a_training_repeats_itself_from_its_seed(ar1):
    """Two trainings from one seed, their networks built alike, end in the same state, bit for bit on the processor,
    after the same epochs; a training from another seed ends elsewhere; and a training leaves the caller's torch and
    numpy generators as it found them."""
    def trained(seed):
        return train(_embedding(ar1.training.reduced), ar1.training, ar1.validation, recipe=_TINY, seed=seed,
                     flow=_SMALL_FLOW, device="cpu")

    torch_state, numpy_state = torch.get_rng_state(), np.random.get_state()
    first, second, other = trained(3), trained(3), trained(4)
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert np.array_equal(np.random.get_state()[1], numpy_state[1])
    a, b, c = (t.estimator.state_dict() for t in (first, second, other))
    assert a.keys() == b.keys() and all(torch.equal(a[key], b[key]) for key in a)
    assert not all(torch.equal(a[key], c[key]) for key in a)
    assert _without_minutes(first.info) == _without_minutes(second.info)


def test_the_learning_rate_halves_and_the_training_stops_on_its_patience(ar1, monkeypatch):
    """A validation loss scripted to improve twice and then never again (the third epoch's gain short of the least
    improvement): the learning rate halves after each five epochs without an improvement, and the training stops after
    twenty, its best loss the second epoch's."""
    scripted = iter([1.0, 0.9, 0.9 - 0.5e-4] + [0.95] * 40)
    rates = []
    real = hybrid_training._one_pass

    def recorded(estimator, optimizer, *rest):
        rates.append(optimizer.param_groups[0]["lr"])
        return real(estimator, optimizer, *rest)

    monkeypatch.setattr(hybrid_training, "_one_pass", recorded)
    monkeypatch.setattr(hybrid_training, "_validation_loss", lambda *_args: next(scripted))
    trained = train(_embedding(ar1.training.reduced, learned=False), ar1.training, ar1.validation,
                    recipe=Recipe(batch=64, max_epochs=100, wall_s=600.0), seed=2, flow=_SMALL_FLOW, device="cpu")
    info = trained.info
    assert (info["stop"], info["epochs"], info["lr_halvings"], info["best_val"]) == ("patience", 22, 3, 0.9)
    assert rates == [1e-3] * 7 + [5e-4] * 5 + [2.5e-4] * 5 + [1.25e-4] * 5


@pytest.mark.parametrize("stopped", ["max_epochs", "wall_clock"])
def test_lr_halvings_count_only_halvings_a_pass_used(ar1, monkeypatch, stopped):
    """A halving of the learning rate counts once a pass has run at the rate it set. A validation loss scripted to
    improve once and never again halves the rate after the sixth pass: a training stopped there, by its count of passes
    or by its wall-clock cap (a clock that moves a hundred seconds a pass), reports no halving, the halved rate never
    used; one stopped a pass later, that pass run at the halved rate, reports one."""
    now, rates = [1000.0], []
    real = hybrid_training._one_pass

    def recorded(estimator, optimizer, *rest):
        rates.append(optimizer.param_groups[0]["lr"])
        now[0] += 100.0
        return real(estimator, optimizer, *rest)

    monkeypatch.setattr(hybrid_training, "_one_pass", recorded)
    monkeypatch.setattr(hybrid_training, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    for passes, halvings in ((6, 0), (7, 1)):
        rates.clear()
        scripted = iter([1.0] * passes)
        monkeypatch.setattr(hybrid_training, "_validation_loss", lambda *_args: next(scripted))
        cap = (dict(max_epochs=passes, wall_s=1e9) if stopped == "max_epochs"
               else dict(max_epochs=100, wall_s=100.0 * passes - 50.0))
        trained = train(_embedding(ar1.training.reduced, learned=False), ar1.training, ar1.validation,
                        recipe=Recipe(batch=64, halve_after=5, stop_after=100, **cap), seed=2, flow=_SMALL_FLOW,
                        device="cpu")
        info = trained.info
        assert (info["stop"], info["epochs"], info["lr_halvings"]) == (stopped, passes, halvings), info
        assert rates == [1e-3] * 6 + [5e-4] * (passes - 6), rates


def test_the_best_state_is_restored(ar1, monkeypatch):
    """A validation loss scripted to be best at the second epoch and worse after it: the training stops on its
    patience, three epochs later, and hands back the state it had after the second epoch, not the last."""
    scripted = iter([3.0, 1.0, 2.0, 2.0, 2.0])
    states = []

    def scripted_loss(estimator, *_rest):
        states.append({key: value.detach().clone() for key, value in estimator.state_dict().items()})
        return next(scripted)

    monkeypatch.setattr(hybrid_training, "_validation_loss", scripted_loss)
    trained = train(_embedding(ar1.training.reduced, learned=False), ar1.training, ar1.validation,
                    recipe=Recipe(batch=64, stop_after=3, halve_after=100, max_epochs=50, wall_s=600.0), seed=2,
                    flow=_SMALL_FLOW, device="cpu")
    assert (trained.info["stop"], trained.info["epochs"], trained.info["best_val"]) == ("patience", 5, 1.0)
    final = trained.estimator.state_dict()
    assert all(torch.equal(final[key], states[1][key]) for key in final)
    assert not all(torch.equal(states[4][key], states[1][key]) for key in final)


def test_the_wall_clock_cap_stops_and_says_so(ar1, monkeypatch, caplog):
    """A clock that moves a hundred seconds a pass, and a cap of 250 s: the training stops after its third epoch, says
    that the cap stopped it in its record and its information, and counts its time from the call's start."""
    now = [1000.0]
    real = hybrid_training._one_pass

    def slow(*args):
        now[0] += 100.0
        return real(*args)

    monkeypatch.setattr(hybrid_training, "_one_pass", slow)
    monkeypatch.setattr(hybrid_training, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    with caplog.at_level(logging.INFO, logger="core.SBI.hybrid_training"):
        trained = train(_embedding(ar1.training.reduced, learned=False), ar1.training, ar1.validation,
                        recipe=Recipe(batch=64, halve_after=100, stop_after=100, max_epochs=100, wall_s=250.0),
                        seed=2, flow=_SMALL_FLOW, device="cpu")
    assert (trained.info["stop"], trained.info["epochs"], trained.info["minutes"]) == ("wall_clock", 3, 5.0)
    warned = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warned) == 1 and "wall-clock cap of 250 s" in warned[0], warned


def test_the_wall_clock_cap_counts_the_making_of_fresh_rows(ar1, monkeypatch):
    """The cap counts from the call's start, the making of fresh rows included: a call for a pass's rows that takes
    200 s and a pass that takes 100 s, against a cap of 250 s, stop the training after its first epoch, 300 s in. A cap
    counted from after the first pass's rows were made would stop it after its second epoch, and one blind to the rows'
    making after its third."""
    now = [1000.0]
    real = hybrid_training._one_pass

    def slow(*args):
        now[0] += 100.0
        return real(*args)

    def fresh(k):
        now[0] += 200.0
        return ar1.training

    monkeypatch.setattr(hybrid_training, "_one_pass", slow)
    monkeypatch.setattr(hybrid_training, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    trained = train(_embedding(ar1.training.reduced, learned=False), fresh, ar1.validation,
                    recipe=Recipe(batch=64, halve_after=100, stop_after=100, max_epochs=100, wall_s=250.0),
                    seed=2, flow=_SMALL_FLOW, device="cpu")
    info = trained.info
    assert (info["stop"], info["epochs"], info["passes"], info["minutes"]) == ("wall_clock", 1, 1, 5.0)


def test_fresh_rows_are_asked_for_once_a_pass(ar1, monkeypatch):
    """A training handed a call for its rows asks it once a pass, with the pass's place from 0, and trains each pass on
    that pass's rows, read without those that are not finite; it counts the passes made and every row it dropped,
    the validation's among them."""
    def spoiled(rows: Rows, count: int) -> Rows:
        finite = rows.reduced.finite.clone()
        finite[:count] = False
        return Rows(rows.theta, dataclasses.replace(rows.reduced, finite=finite))

    passes = [spoiled(ar1.training, k) for k in range(4)]
    asked, handed = [], []

    def fresh(k):
        asked.append(k)
        return passes[k]

    real = hybrid_training._one_pass

    def recorded(estimator, optimizer, rows, read, *rest):
        handed.append((rows, read.clone()))
        return real(estimator, optimizer, rows, read, *rest)

    monkeypatch.setattr(hybrid_training, "_one_pass", recorded)
    trained = train(_embedding(ar1.training.reduced, learned=False), fresh, spoiled(ar1.validation, 2),
                    recipe=Recipe(batch=64, max_epochs=4, wall_s=600.0), seed=2, flow=_SMALL_FLOW, device="cpu")
    assert asked == [0, 1, 2, 3]
    assert [rows for rows, _read in handed] == passes
    for k, (_rows, read) in enumerate(handed):
        assert torch.equal(read, torch.arange(k, 384)), k
    assert (trained.info["passes"], trained.info["epochs"], trained.info["dropped"]) == (4, 4, 0 + 1 + 2 + 3 + 2)


def test_fresh_rows_of_the_last_pass_are_let_go_before_the_next_are_made(ar1):
    """A training on fresh rows holds no pass's rows when it asks for the next pass's: the two would sit in pinned
    memory together, each in a block torch rounds up to a power of two. Each pass's rows are new here, and gone
    (collected) when the next pass's are asked for."""
    made = []

    def fresh(k):
        if made:
            gc.collect()
            assert made[-1]() is None, f"pass {k - 1}'s rows were still held when pass {k}'s were asked for"
        reduced = ar1.training.reduced
        rows = Rows(ar1.training.theta.clone(), dataclasses.replace(reduced, traces=reduced.traces.clone()))
        made.append(weakref.ref(rows))
        return rows

    train(_embedding(ar1.training.reduced, learned=False), fresh, ar1.validation,
          recipe=Recipe(batch=64, max_epochs=3, wall_s=600.0), seed=2, flow=_SMALL_FLOW, device="cpu")
    assert len(made) == 3


def test_the_rows_of_a_fixed_set_that_are_not_finite_are_counted_once(ar1):
    """A fixed set's rows that are not finite are dropped from every pass and counted once, beside the validation's;
    fresh rows are counted every pass (``test_fresh_rows_are_asked_for_once_a_pass``)."""
    def spoiled(rows: Rows, count: int) -> Rows:
        finite = rows.reduced.finite.clone()
        finite[:count] = False
        return Rows(rows.theta, dataclasses.replace(rows.reduced, finite=finite))

    trained = train(_embedding(ar1.training.reduced, learned=False), spoiled(ar1.training, 5),
                    spoiled(ar1.validation, 2), recipe=Recipe(batch=64, max_epochs=3, wall_s=600.0), seed=2,
                    flow=_SMALL_FLOW, device="cpu")
    assert (trained.info["epochs"], trained.info["passes"], trained.info["dropped"]) == (3, 0, 5 + 2)


# ── the evaluation ────────────────────────────────────────────────────────────────────────────────────────────────────
def test_the_log_density_is_shifted_by_the_log_spread():
    """A row's held-out log density is the flow's log density of its coordinates given its own input, less the
    z-scoring's log spread, in the rows' order; a row that is not finite is not read, and has none (NaN)."""
    rows = 6
    generator = torch.Generator().manual_seed(7)
    reduced = _reduced(torch.randn((rows, 40), generator=generator, dtype=torch.float64) * torch.arange(1.0, 7.0)[:, None])
    finite = reduced.finite.clone()
    finite[2] = False
    test = Rows(torch.randn((rows, 2), generator=generator), dataclasses.replace(reduced, finite=finite))
    trained = Trained(estimator=_KnownFlow(), embedding=None, info={})
    at_zero, shifted = log_densities(trained, test, 0.0), log_densities(trained, test, 1.75)
    want = -0.5 * (test.theta.double() ** 2).sum(dim=1) + reduced.log_scale.double()
    assert at_zero.shape == (rows,) and at_zero.dtype == torch.float64
    assert torch.allclose(at_zero[finite], want[finite], atol=1e-5)
    assert torch.allclose(at_zero[finite] - shifted[finite], torch.full((rows - 1,), 1.75, dtype=torch.float64))
    assert bool(torch.isnan(at_zero[~finite]).all()) and bool(torch.isnan(shifted[~finite]).all())


def test_coverage_and_narrowing_as_defined():
    """Draws whose coverage is known, every fifth finite test row calibrated: the first parameter's truths lie at the
    fractions (k + 0.25) / 100 of its draws, so each central interval covers exactly its level; the second's lie beyond
    every draw, so none covers it. Each parameter's narrowing is its draws' mean spread; the log density's mean, median
    and error over the test's batches are the finite rows'."""
    samples, rows = 400, 500
    grid = (torch.arange(samples, dtype=torch.float32) + 0.5) / samples
    draws = torch.stack([grid, 2.0 * grid], dim=1)
    theta = torch.full((rows, 2), 10.0)                          # rows not calibrated: beyond every draw
    k = torch.arange(100, dtype=torch.float32)
    theta[::5, 0] = (4 * k + 1) / samples
    theta[::5, 1] = 5.0
    generator = torch.Generator().manual_seed(8)
    reduced = _reduced(torch.randn((rows, 40), generator=generator, dtype=torch.float64))
    finite = reduced.finite.clone()
    finite[rows - 1] = False                                     # the last row: not a calibrated one
    test = Rows(theta, dataclasses.replace(reduced, finite=finite))
    batch_ids = torch.arange(rows) // 100
    trained = Trained(estimator=_KnownFlow(draws), embedding=None, info={})
    result = evaluate(trained, test, batch_ids=batch_ids, log_sd_sum=0.5, names=["a", "b"], n_samples=samples, seed=0)

    levels = ("0.5", "0.8", "0.9", "0.95")
    assert {level: result["coverage"][level]["a"] for level in levels} == pytest.approx(
        {"0.5": 0.5, "0.8": 0.8, "0.9": 0.9, "0.95": 0.95})
    assert {level: result["coverage"][level]["b"] for level in levels} == {level: 0.0 for level in levels}
    assert result["coverage_abs_error_mean"] == pytest.approx((0.5 + 0.8 + 0.9 + 0.95) / 8)
    assert result["coverage90_min"] == 0.0
    spread = float(grid.std())
    assert result["narrowing"] == pytest.approx({"a": spread, "b": 2 * spread}, rel=1e-5)

    density = (-0.5 * (theta.double() ** 2).sum(dim=1) + reduced.log_scale.double() - 0.5)[:rows - 1]
    means = torch.stack([density[batch_ids[:rows - 1] == b].mean() for b in range(5)])
    assert result["n_test"] == rows - 1
    assert result["logp_mean"] == pytest.approx(float(density.mean()), rel=1e-6)
    assert result["logp_median"] == pytest.approx(float(density.median()), rel=1e-6)
    assert result["logp_se_batches"] == pytest.approx(float(means.std() / math.sqrt(5)), rel=1e-5)
    assert result["log_densities"].shape == (rows,) and bool(torch.isnan(result["log_densities"][rows - 1]))
    assert torch.allclose(result["log_densities"][:rows - 1], density, atol=1e-4)


# ── the step check ────────────────────────────────────────────────────────────────────────────────────────────────────
def test_the_step_check_passes_at_chance_and_fails_on_a_shift():
    """The same parameter rows' representations at the clock's step and at half of it: two sets drawn alike pass, a
    classifier telling them apart no better than chance within three binomial errors; the same set twice reads 0.5
    exactly; a set shifted by one standard deviation fails. Beside it, the mean log density at each step."""
    rows, frames, width = 400, 16, 8
    generator = torch.Generator().manual_seed(9)
    theta = torch.randn((rows, 2), generator=generator)

    def at(seed: int, shift: float, log_scale: float) -> Rows:
        traces = torch.randn((rows, frames), generator=torch.Generator().manual_seed(seed)) + shift
        return Rows(theta, _by_hand(traces, torch.zeros(rows), torch.full((rows,), log_scale), torch.empty((rows, 0))))

    trained = Trained(estimator=_KnownFlow(), embedding=_Leading(width), info={})
    alike = step_check(trained, at(1, 0.0, 0.0), at(2, 0.0, 0.25), seed=0)
    n = 2 * rows
    assert (alike["n"], alike["se"]) == (n, math.sqrt(0.25 / n))
    assert alike["passed"] and abs(alike["accuracy"] - 0.5) <= 3 * alike["se"], alike
    density = float((-0.5 * (theta.double() ** 2).sum(dim=1)).mean())
    assert alike["logp_at_step"] == pytest.approx(density, abs=1e-5)
    assert alike["logp_at_half"] == pytest.approx(density + 0.25, abs=1e-5)
    same = step_check(trained, at(1, 0.0, 0.0), at(1, 0.0, 0.0), seed=0)
    assert same["accuracy"] == 0.5 and same["passed"]
    shifted = step_check(trained, at(1, 0.0, 0.0), at(2, 1.0, 0.0), seed=0)
    assert not shifted["passed"] and shifted["accuracy"] > 0.5 + 3 * shifted["se"], shifted
    assert step_check(trained, at(1, 0.0, 0.0), at(2, 1.0, 0.0), seed=0) == shifted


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


# ── on the card ───────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_a_tiny_training_runs_on_the_card(ar1):
    """A tiny training on the card with the recipe's own flow, its rows in pinned memory as a pass leaves them: it runs,
    its network and flow on the card, and learns the parameter; its evaluation draws on the card, and its spread is
    fitted there."""
    def pinned(rows: Rows) -> Rows:
        return Rows(rows.theta, dataclasses.replace(rows.reduced, traces=rows.reduced.traces.pin_memory()))

    training, validation, test = pinned(ar1.training), pinned(ar1.validation), pinned(ar1.test)
    embedding = _embedding(training.reduced)
    trained = train(embedding, training, validation, recipe=Recipe(batch=64, max_epochs=30, halve_after=3,
                                                                   stop_after=6, wall_s=300.0),
                    seed=1, flow=FLOW, device="cuda")
    assert all(p.is_cuda for p in trained.estimator.parameters()) and embedding.lo.is_cuda
    result = evaluate(trained, test, batch_ids=torch.arange(256) // 64, log_sd_sum=ar1.log_sd_sum, names=["phi"],
                      n_samples=100, seed=0)
    assert result["n_test"] == 256 and result["logp_mean"] > -math.log(_HIGH - _LOW) + 1.0, result
    assert 0.0 < result["narrowing"]["phi"] < 0.5
    spread = fit_spread(trained.embedding, training.reduced, validation.reduced)
    assert bool(torch.isfinite(distances(trained.embedding, test.reduced, spread)).all())


# ── what the network reads ────────────────────────────────────────────────────────────────────────────────────────────
def test_reduced_imports_without_the_row_maker():
    """What the trainer reads of a recording (``Reduced``) is a module of its own, which the row maker hands back and
    the network and the trainer import and annotate with: a fresh interpreter that imports it, the network and the
    trainer holds neither the row maker nor the recordings call, through which the drives of an experiment are reached;
    and the annotations of the network's and the trainer's readers of a recording name it."""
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
    assert typing.get_type_hints(hybrid_training.Rows)["reduced"] is reduced.Reduced
