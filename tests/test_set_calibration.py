"""Checks of a set posterior at a fixed design (core/SBI/set_calibration.py): observations simulated at an experiment's
own design, from truths drawn as the set trainer draws its rows, and the calibration of the posterior there, with the
floor of its spread, written as a record of kind calibration.

WHAT THESE LOCK DOWN.
On the processor, for the typed 3D model on its master box and a set posterior of its development family cut to
recordings of 1 to 2 s, its networks fresh:
    * a check's generators share no stream with a training's: the check's seed, 16 hexadecimal digits of the sha256 of
      its name and its seed modulo 2**63, is neither the seed nor the seed a fixed set's generator is salted to, in its
      lowest 32 bits too, which torch's processor generator is seeded from, and no two checks' seeds are one, nor the
      calibration's truths' and its posterior draws';
    * a check's truths are the set trainer's rows at the check's seed: the trainer's draws for the posterior, at its
      clock, its grid and its z-scoring, a time scale past the fine-step guard drawn again and counted, at the design
      given, the check's generator read for no design;
    * a truth is covered at a level when the share of the draws below it lies in the central interval of that mass,
      its two edges included; a level's line is four binomial errors under it, and a coverage under it fails;
    * an observation none of whose recordings is finite is out of the observations read and counted, and the record
      holds the design, the seed, the parents and what the results name;
    * the floor averages the spread over the box's parameters but the temperature, which is reported apart, and draws
      as spread as the prior's read 1;
    * a design's own recordings are one row of the posterior's family, and a design outside it is refused under the
      design, naming the recording;
    * a calibration at half the step draws its truths once inside the fine-step guard at half the step and simulates
      them at half the step and then at the step, its control, both ranked from one seed and read into one record,
      an observation unreadable at either step left out of both and each reading's in-distribution shares counting
      the recordings finite at both steps alone, its reading and its control pinned on a small batch; without it, a
      calibration is today's, its ranks in the bins and its floor to the bit;
    * a calibration lets each batch it reads go before the next is copied, each batch of draws before the next is
      drawn, and at half the step the recordings of half the step before those at the step are simulated;
    * the guard a given truth is held to is the set trainer's fine-step guard at the trainer's clock, which it holds
      alone, and finds past it exactly the rows the trainer's draws find past it;
    * each of the set trainer's refusals of a narrowing round's region reaches a calibration under the posterior, its
      reason kept apart from the trainer's advice to raise the level, which is left out;
    * a check of a narrowed average, the trainings of one round averaged, draws its truths inside the round's region
      at its design;
    * a recording of two variables is put back in each kept channel's units, as an inference's file holds it.
On the card: a tiny training's posterior calibrated at a design of its family, 8 observations of 50 draws each, the
observations simulated twice from one seed the same bits; and the same posterior calibrated at half the step, its
control beside it.

Everything is written to the suites' temp store; the models are registered from their files and taken out again.
"""
import contextlib
import hashlib
import json
import logging
import math
import time
import weakref
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from core import cli, config, experiments, registry, rng
from core.artifacts import Accept, ArtifactStore
from core.experiments import Box, ComponentSpec, Condition, Recording, read_experiment
from core.refusals import Refusal
from core.SBI import (design_draws, hybrid, reparam, set_average, set_calibration, set_records, set_rounds,
                      set_simulation, set_training, statistic_sets, training_rows)
from core.SBI.set_encoder import flags_of
from core.SBI.set_simulation import SetBatch, SetGroup
from tests._fixtures import _prior_artifact, made_up_set_batch, two_variable_set_posterior

_NAME = "HAIRBUNDLEGATINGSPRING3D"
_CPU = torch.device("cpu")
_GENERIC = (statistic_sets.choose("generic"),)
_LEVELS = (0.5, 0.8, 0.9, 0.95)


# ── the model, its box, the experiment and the posterior ─────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def models():
    """Every model of one's own registered from its file, the typed 3D model among them; the models this registered are
    taken out again when the module ends."""
    before = set(registry.user_model_names())
    registry.load_user_models()
    try:
        assert _NAME in set(registry.user_model_names()), registry.load_errors
        yield
    finally:
        for name in set(registry.user_model_names()) - before:
            registry.unregister(name)


def _config(device: str):
    """The typed 3D model's master box with its entrained cell put in, on ``device``."""
    labels = config.VALID_LABELS[config.VALID_MODELS.index(_NAME)]
    hw = config.DeviceConfig(device=torch.device(device), dtype=torch.float32, batch_size=8)
    made = cli.make_sim_config(_NAME, labels, registry.state_dep_drift(_NAME),
                               str(config.bounds_folder(_NAME) / "master.txt"), hw=hw)
    cli.load_and_validate_gt(made, str(config.cells_folder(_NAME) / "master_entrained.txt"))
    return made


@pytest.fixture(scope="module")
def cfg(models):
    return _config("cpu")


def _experiment(lo: float = 1.0, hi: float = 2.0, *, noise: "float | None" = None):
    """The typed 3D model's development experiment, its family's recordings ``lo`` to ``hi`` seconds long and its own
    recordings ``lo`` long; with ``noise``, x recorded with that measurement noise, in nm."""
    experiment = read_experiment(config.experiments_folder(_NAME) / "development.json")
    (channel,) = experiment.channels
    if noise is not None:
        channel = replace(channel, noise=noise)
    return replace(experiment, channels=(channel,),
                   recordings=tuple(replace(recording, length=lo) for recording in experiment.recordings),
                   family=replace(experiment.family, length=Box(lo, hi, "log")))


def _design(experiment, *recordings, conditions=()):
    """A design of ``experiment``'s: its recordings ``recordings``, each its condition's name (None for a spontaneous
    one) and its length in seconds, its conditions those of the experiment's its recordings name, then ``conditions``,
    so that it can be written as its file."""
    named = {condition for condition, _length in recordings}
    kept = tuple(condition for condition in experiment.conditions if condition.name in named)
    return replace(experiment, name="design", conditions=kept + tuple(conditions),
                   recordings=tuple(Recording(condition, length) for condition, length in recordings))


@pytest.fixture(scope="module")
def held(cfg, tmp_path_factory):
    """A set posterior of the development family cut to recordings of 1 to 2 s, reading the generic set and the
    learned part, its networks fresh, written with its prior in a store of its own; its training block holds the
    frames of a batch and of a call, its element spread flags nothing, and nor does the range its training read."""
    store = ArtifactStore(tmp_path_factory.mktemp("set-calibration"))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    experiment = _experiment()
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    n_params = len(cfg.params_dict) + len(cfg.rescale_params)
    shape = set_training.encoder_shape(experiment, _GENERIC, learned=True, n_params=n_params)
    with rng.seeded(5, _CPU):
        encoder, estimator = set_records.build_networks(shape, flags_of(_GENERIC), _CPU)
    encoder.seen_lo.fill_(-1e30)
    encoder.seen_hi.fill_(1e30)
    width = shape["element_width"]
    spread = hybrid.Spread(mean=torch.zeros(width, dtype=torch.float64),
                           precision=torch.eye(width, dtype=torch.float64) * 1e-12, distance_threshold=1e30,
                           scaling=encoder.scaling, excursion_threshold=1e30)
    posterior = set_records.write_set_posterior(
        store, cfg, prior=prior, experiment=experiment, chosen=_GENERIC, learned=True, grid=grid, encoder=encoder,
        estimator=estimator, theta_mean=torch.linspace(-0.5, 0.5, n_params, dtype=torch.float64),
        theta_std=torch.linspace(0.5, 2.0, n_params, dtype=torch.float64), spread=spread,
        training={"passes": 1, "stop": "max_passes", "batch_frames": 2 ** 17, "call_frames": 2 ** 19}, name="held")
    return SimpleNamespace(store=store, posterior=posterior, prior=prior, experiment=experiment)


@pytest.fixture(scope="module")
def two(cfg, tmp_path_factory):
    """A set posterior of the development family of two variables, x kept in every design and p in half of them, cut
    to recordings of 1 to 2 s, reading the generic set on each variable and the between set on the pair, its networks
    fresh, written with its prior in a store of its own."""
    store = ArtifactStore(tmp_path_factory.mktemp("set-calibration-two"))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    posterior, experiment = two_variable_set_posterior(store, cfg, prior, lo=1.0, hi=2.0)
    return SimpleNamespace(store=store, posterior=posterior, prior=prior, experiment=experiment)


# ── the check's generators ───────────────────────────────────────────────────────────────────────────────────────────
def test_a_checks_generators_share_no_stream_with_a_training():
    """A check's seed is 16 hexadecimal digits of the sha256 of its name and its seed, modulo 2**63: for each seed and
    each check, it is neither the seed a training draws its parameters and its passes' keys from nor the one a fixed
    set's generator, the validation's, is salted to, in its lowest 32 bits too, which torch's processor generator is
    seeded from; and no two checks share one, the calibration's posterior draws, drawn under a name of their own, among
    them. The check's generator is seeded from it."""
    names = ("calibration", set_calibration.DRAWS, "predictive", "step", "input use")
    assert set_calibration.DRAWS == "calibration draws"
    for seed in (0, 1, 7, 2 ** 31 - 1):
        salted = training_rows.fixed_generator(seed).initial_seed()
        seeds = {}
        for name in names:
            mine = set_calibration.check_seed(name, seed)
            digest = hashlib.sha256(f"{name}:{seed}".encode("utf-8")).hexdigest()[:16]
            assert mine == int(digest, 16) % 2 ** 63 and 0 <= mine < 2 ** 63
            assert mine not in (seed, salted), (name, seed)
            assert mine % 2 ** 32 not in (seed % 2 ** 32, salted % 2 ** 32), (name, seed)
            assert set_calibration.check_generator(name, seed).initial_seed() == mine
            assert set_calibration.check_seed(name, seed) == mine, "the same name and seed give the same seed"
            seeds[name] = mine
        assert len(set(seeds.values())) == len(names), seeds
        assert len({value % 2 ** 32 for value in seeds.values()}) == len(names), seeds


# ── the truths ───────────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_checks_truths_are_drawn_as_training_rows_are(cfg, held):
    """A check's truths are the set trainer's rows (``RowDraws``) for the posterior: from its prior, at the clock the
    set simulation call reads for the posterior's experiment, its grid of lengths, its log box and its own z-scoring;
    drawn at the check's seed, and at the design given, so that the check's generator is read for no design. With a
    fine step a thousand times shorter, rows of recordings of 2 s at short time scales pass the fine-step guard: each is
    drawn again, its time scale alone, and counted, as a chunk of the trainer's is."""
    posterior = held.posterior
    draws = set_calibration.row_draws(cfg, posterior, held.prior)
    clock = set_training._clock_of(cfg, posterior.experiment)
    assert (draws.dt_exp, draws.dt_nd_min) == clock[:2]
    assert draws.grid == tuple(posterior.manifest.body["conditioning"]["length_grid"])
    assert torch.equal(draws.theta_mean, posterior.theta_mean) and torch.equal(draws.theta_std, posterior.theta_std)
    assert draws.family == posterior.family and draws.redrawn == 0
    designs = set_calibration.design_of(cfg, posterior, _design(held.experiment, (None, 2.0), (None, 2.0)))
    draws.dt_nd_min = 2.5e-5
    twin = set_training.RowDraws(cfg, held.prior, posterior.family, draws.grid, dt_exp=clock[0], dt_nd_min=2.5e-5,
                                 log_params=list(posterior.manifest.body["transform"]["log_params"]),
                                 model_names=registry.get(_NAME).compiled.param_names)
    twin.theta_mean, twin.theta_std = posterior.theta_mean, posterior.theta_std
    generator = set_calibration.check_generator("calibration", 3)
    held_state, torch_state = generator.get_state(), torch.get_rng_state()
    truths = set_calibration.drawn_truths(draws, designs, generator, count=64, name="calibration", seed=3, device=_CPU)
    assert torch.equal(generator.get_state(), held_state), "no design was drawn"
    assert torch.equal(torch.get_rng_state(), torch_state), "torch's generator was put back"
    with rng.seeded(set_calibration.check_seed("calibration", 3), _CPU):
        expected = twin.chunk(torch.Generator().manual_seed(0), rows=64, designs=designs)
    for name in ("theta", "nd", "rescale"):
        assert torch.equal(getattr(truths, name), getattr(expected, name)), name
    assert truths.designs.frames.tolist() == [[2000, 2000]] * 64
    assert draws.redrawn == twin.redrawn > 0
    # Each row past the guard kept its draw but for its time scale.
    with rng.seeded(set_calibration.check_seed("calibration", 3), _CPU):
        first = twin.latent.sample((64,))
    latent = truths.theta.double() * posterior.theta_std + posterior.theta_mean
    column = len(cfg.params_dict) + cfg.rescale_idx["t_scale"]
    moved = ~torch.isclose(latent[:, column].float(), first[:, column].float(), rtol=1e-5, atol=1e-5)
    assert 0 < int(moved.sum()) < 64
    others = [k for k in range(first.shape[1]) if k != column]
    assert torch.allclose(latent[:, others].float(), first[:, others].float(), rtol=1e-5, atol=1e-5)


def test_the_guard_at_half_the_step_reads_twice_the_steps_and_counts_what_the_step_would_draw_again(cfg, held,
                                                                                                    monkeypatch):
    """The step check's draws read the fine-step guard at a step divisor: a whole number from 1, another refused; at
    half the step a row is past the guard exactly when the trainer's own guard finds a recording of twice its frames
    less one, more one, past it, so every row past it at the step is past it at half the step, and more are. With a
    fine step a thousand times shorter, truths of two recordings of 2 s drawn at half the step are none of them past
    the guard there, some were drawn again, and of those the draws count the ones the guard at the step would have
    drawn again too, fewer; drawn at the step, that count is the count drawn again."""
    posterior = held.posterior
    for wrong in (0, -1, True, 1.5, "2"):
        with pytest.raises(ValueError, match="whole number"):
            set_calibration.row_draws(cfg, posterior, held.prior, step_divisor=wrong)
    step = set_calibration.row_draws(cfg, posterior, held.prior)
    half = set_calibration.row_draws(cfg, posterior, held.prior, step_divisor=2)
    assert type(step) is set_training.RowDraws and isinstance(half, set_training.RowDraws)
    assert half.step_divisor == 2 and (half.dt_exp, half.dt_nd_min) == (step.dt_exp, step.dt_nd_min)
    step.dt_nd_min = half.dt_nd_min = 2.5e-5
    with rng.seeded(11, _CPU):
        latent = step.latent.sample((4096,))
    _nd, rescale = set_training.to_typed(step.T(latent), step.names, step.model_names)
    t_scales = rescale[:, step.t_column]
    for frames in (1, 2, 1000, 2000):
        longest = torch.full((4096,), frames, dtype=torch.int64)
        at_half = half.past_the_guard(t_scales, longest)
        twice = torch.full_like(longest, 2 * (frames - 1) + 1)
        assert torch.equal(at_half, step.past_the_guard(t_scales, twice)), frames
        at_step = step.past_the_guard(t_scales, longest)
        assert not bool((at_step & ~at_half).any()), f"a row past the guard at the step is past it at half ({frames})"
        if frames == 2000:
            assert int(at_half.sum()) > int(at_step.sum()) > 0
    real = set_calibration.row_draws

    def finer(*args, **kwargs):
        draws = real(*args, **kwargs)
        draws.dt_nd_min = 2.5e-5
        return draws

    monkeypatch.setattr(set_calibration, "row_draws", finer)
    designs = set_calibration.design_of(cfg, posterior, _design(held.experiment, (None, 2.0), (None, 2.0)))
    drawn = {divisor: set_calibration.drawn_observations(cfg, posterior, held.prior, designs, count=256, name="step",
                                                         seed=3, device=_CPU, step_divisor=divisor)
             for divisor in (2, 1)}
    longest = drawn[2].rows.designs.frames.max(dim=1).values
    assert not bool(half.past_the_guard(drawn[2].rows.rescale[:, half.t_column], longest).any())
    assert 0 < drawn[2].past_at_the_step < drawn[2].redrawn
    assert drawn[1].past_at_the_step == drawn[1].redrawn > 0


# ── coverage, the line, the floor ────────────────────────────────────────────────────────────────────────────────────
class _Drawn:
    """A flow stand-in: every observation's draws are ``values`` (draws, parameters), as (draws, rows, parameters)."""

    def __init__(self, values: torch.Tensor):
        self.values = values

    def sample(self, shape, condition):
        (n,) = shape
        rows = condition.shape[0]
        return self.values[:n, None, :].expand(n, rows, self.values.shape[1]).clone()


class _Lost(_Drawn):
    """The flow stand-in, some draws not finite: ``lost`` maps (draw, observation, parameter) to the value put there,
    the observation counted in the call's rows."""

    def __init__(self, values: torch.Tensor, lost: dict):
        super().__init__(values)
        self.lost = lost

    def sample(self, shape, condition):
        drawn = super().sample(shape, condition)
        for (draw, row, column), value in self.lost.items():
            if draw < drawn.shape[0] and row < drawn.shape[1]:
                drawn[draw, row, column] = value
        return drawn


def _merged(estimator, condition: torch.Tensor, truths: torch.Tensor, n_samples: int, draws: int):
    """The ranks and the spreads of a flow all of whose draws are finite, as the calibration has always read them, one
    observation at a time in batches of ``draws`` draws: each rank the draws below the truth, each spread the draws'
    standard deviation with one degree of freedom taken, the batches' moments joined each about its own mean."""
    ranks, spreads = [], []
    for row in range(int(truths.shape[0])):
        given, truth = condition[row:row + 1], truths[row:row + 1].to(torch.float32)
        below = torch.zeros(truth.shape, dtype=torch.int64)
        mean = torch.zeros(truth.shape, dtype=torch.float64)
        squares = torch.zeros_like(mean)
        seen = 0
        while seen < n_samples:
            take = min(draws, n_samples - seen)
            drawn = estimator.sample((take,), given)
            below += (drawn < truth).sum(dim=0)
            values = drawn.to(torch.float64)
            part = values.mean(dim=0)
            total = seen + take
            delta = part - mean
            squares += ((values - part) ** 2).sum(dim=0) + delta ** 2 * (seen * take / total)
            mean += delta * (take / total)
            seen = total
        ranks.append(below)
        spreads.append((squares / (n_samples - 1)).sqrt())
    return torch.cat(ranks), torch.cat(spreads)


def test_a_flow_draw_that_is_not_finite_is_left_out_of_its_rank_and_counted(monkeypatch):
    """Of 40 draws, 0 to 39, of two parameters, the first observation's draw 10 is not a number and the second's draw 30
    is infinite in one parameter: each is left out of its observation's ranks and spreads in both parameters, which
    are its 39 finite draws' alone, and counted. A truth at 20.5 has 20 finite draws below it in the first, 21 in the
    second and 21 of 40 in the third; each coverage is read against its own observation's draws, the floor's reading
    stays a number, and the results count the draws left out and the observations they were drawn for. With every draw
    finite, in batches of 16 draws, the ranks and the spreads are what the calibration always read, bit for bit, and so
    are the results."""
    n = 40
    values = torch.stack([torch.arange(n, dtype=torch.float32), 2.0 * torch.arange(n, dtype=torch.float32)], dim=1)
    truths = torch.tensor([[20.5, 41.0]] * 3)
    lost = _Lost(values, {(10, 0, 0): math.nan, (30, 1, 1): math.inf})
    ranks, spreads, finite = set_calibration.ranked(lost, torch.zeros((3, 2)), truths, n)
    assert finite.tolist() == [39, 39, 40]
    assert ranks.tolist() == [[20, 20], [21, 21], [21, 21]]
    for row, gone in ((0, 10), (1, 30), (2, None)):
        kept = values.double()[[d for d in range(n) if d != gone]]
        assert torch.allclose(spreads[row], kept.std(dim=0), rtol=1e-12, atol=0), row
    results = set_calibration.calibration_results(["k", "x_scale"], ranks, spreads, n_samples=n, simulated=3,
                                                  redrawn=0, finite=finite)
    assert results["non_finite_draws"] == {"draws": 2, "observations": 2, "unranked": 0}
    assert all(math.isfinite(entry["narrowing"]) for entry in results["parameters"])
    assert math.isfinite(results["floor"]["spread"])
    for entry in results["parameters"]:
        assert sum(entry["rank_histogram"]) == 3
        at = {level["level"]: level for level in entry["coverage"]}
        assert at[0.5]["coverage"] == 1.0, at
    # every draw finite, in batches of 16: the ranks and the spreads as they always were, bit for bit
    monkeypatch.setattr(set_calibration, "PROCESSOR_DRAWS", 16)
    whole = _Drawn(values)
    ranks, spreads, finite = set_calibration.ranked(whole, torch.zeros((3, 2)), truths, n)
    before_ranks, before_spreads = _merged(whole, torch.zeros((3, 2)), truths, n, 16)
    assert torch.equal(ranks, before_ranks) and torch.equal(spreads, before_spreads)
    assert finite.tolist() == [n] * 3
    given = set_calibration.calibration_results(["k", "x_scale"], ranks, spreads, n_samples=n, simulated=3,
                                                redrawn=0, finite=finite)
    alone = set_calibration.calibration_results(["k", "x_scale"], ranks, spreads, n_samples=n, simulated=3, redrawn=0)
    assert given == alone and given["non_finite_draws"] == {"draws": 0, "observations": 0, "unranked": 0}


def test_an_observation_with_no_finite_draw_is_left_out_of_its_readings_and_counted():
    """An observation every draw of which is not finite has no rank: it is left out of the coverages, the histogram and
    the narrowing, and counted as unranked; the others are read as they are."""
    n = 40
    values = torch.arange(n, dtype=torch.float32)[:, None]
    lost = _Lost(values, {(d, 1, 0): math.nan for d in range(n)})
    ranks, spreads, finite = set_calibration.ranked(lost, torch.zeros((3, 2)), torch.tensor([[20.5]] * 3), n)
    assert finite.tolist() == [40, 0, 40]
    results = set_calibration.calibration_results(["k"], ranks, spreads, n_samples=n, simulated=3, redrawn=0,
                                                  finite=finite)
    assert results["non_finite_draws"] == {"draws": 40, "observations": 1, "unranked": 1}
    (only,) = results["parameters"]
    assert sum(only["rank_histogram"]) == 2 and math.isfinite(only["narrowing"])
    assert all(level["line"] == set_calibration.coverage_line(level["level"], 2) for level in only["coverage"])


def test_a_calibrated_posterior_holds_its_line_at_few_draws():
    """A calibrated posterior's rank is uniform over 0 to the draws, so its expected coverage at a level is the share of
    those ranks the central interval holds, (hi - lo + 1) / (n + 1): at 50 draws 25/51 at 0.5, 45/51 at 0.9 and 47/51
    at 0.95, under the level. Each line is taken under the lesser of the level and that share, so that ranks exactly
    uniform over 0 to 50, twenty of each, hold at every level, though at 0.95 their coverage lies under the line the
    level alone would give. Where the share is at or above the level, at 40 draws and at 1,000, the line is the
    level's, as it always was."""
    n, each = 50, 20
    ranks = torch.arange(n + 1).repeat_interleave(each)[:, None]
    read = int(ranks.shape[0])
    results = set_calibration.calibration_results(["k"], ranks, torch.ones((read, 1), dtype=torch.float64),
                                                  n_samples=n, simulated=read, redrawn=0)
    (only,) = results["parameters"]
    at = {level["level"]: level for level in only["coverage"]}
    for level, share in ((0.5, 25 / 51), (0.8, 41 / 51), (0.9, 45 / 51), (0.95, 47 / 51)):
        lo, hi = set_calibration.central(n, level)
        assert (hi - lo + 1) / (n + 1) == pytest.approx(share) and at[level]["coverage"] == pytest.approx(share)
        assert at[level]["line"] == set_calibration.coverage_line(min(level, share), read), level
        assert at[level]["holds"], at[level]
    assert at[0.95]["coverage"] < set_calibration.coverage_line(0.95, read)
    for many in (40, 1000):
        for level in _LEVELS:
            lo, hi = set_calibration.central(many, level)
            assert (hi - lo + 1) / (many + 1) >= level, (many, level)


def test_coverage_counts_the_truth_inside_the_central_interval():
    """Of 40 draws, 0 to 39, a truth with r draws below it lies inside the central interval of mass L when r/40 lies
    from (1 - L) / 2 to (1 + L) / 2, both edges included, counted exactly: at 0.5 from 10 to 30, at 0.8 from 4 to 36,
    at 0.9 from 2 to 38 and at 0.95 from 1 to 39. A truth at each edge is covered, and one a draw past it is not."""
    n = 40
    values = torch.arange(n, dtype=torch.float32)[:, None]
    for level, (lo, hi) in zip(_LEVELS, [(10, 30), (4, 36), (2, 38), (1, 39)]):
        assert set_calibration.central(n, level) == (lo, hi), level
        wanted = [lo - 1, lo, hi, hi + 1]
        truths = torch.tensor([[r - 0.5] for r in wanted])
        ranks, spreads, _finite = set_calibration.ranked(_Drawn(values), torch.zeros((4, 3)), truths, n)
        assert ranks[:, 0].tolist() == wanted, level
        results = set_calibration.calibration_results(["k"], ranks, spreads, n_samples=n, simulated=4, redrawn=0)
        (only,) = results["parameters"]
        coverage = {entry["level"]: entry["coverage"] for entry in only["coverage"]}
        assert coverage[level] == 0.5, (level, coverage)
    assert set_calibration.central(1000, 0.9) == (50, 950)
    assert set_calibration.central(1000, 0.95) == (25, 975)


def test_the_line_is_four_binomial_errors_under_the_level():
    """A level's line is ``level - 4 * sqrt(level * (1 - level) / n)``, n the observations read: about 0.86 at 0.9 for
    1,000 (0.862, within 1e-3). A coverage at or above the line holds, and one under it fails: 863 of 1,000 at 0.9
    holds, 862 does not. Coverage above the level holds too."""
    line = set_calibration.coverage_line(0.9, 1000)
    assert line == 0.9 - 4 * math.sqrt(0.9 * (1 - 0.9) / 1000)
    assert abs(line - 0.862) < 1e-3
    for covered, holds in ((863, True), (862, False), (1000, True)):
        ranks = torch.tensor([[20]] * covered + [[0]] * (1000 - covered))
        results = set_calibration.calibration_results(["k"], ranks, torch.ones((1000, 1), dtype=torch.float64),
                                                      n_samples=40, simulated=1000, redrawn=0)
        (only,) = results["parameters"]
        at = {entry["level"]: entry for entry in only["coverage"]}[0.9]
        assert at["coverage"] == covered / 1000 and at["line"] == line and at["holds"] is holds, at


def test_the_floor_averages_the_spread_over_the_parameters_but_the_temperature():
    """The narrowing is each parameter's draws' standard deviation averaged over the observations read; the floor's
    reading averages it over the box's parameters but those named as its temperatures, here ``T``, which is reported apart,
    and None when the box holds none. Draws exactly as spread as the prior's, in the flow's coordinates, read 1."""
    names = ["k", "n", "T", "x_scale"]
    spreads = torch.tensor([[1.0, 0.5, 0.2, 0.3], [1.0, 0.7, 0.4, 0.3]], dtype=torch.float64)
    ranks = torch.full((2, 4), 20)
    results = set_calibration.calibration_results(names, ranks, spreads, n_samples=40, simulated=2, redrawn=0,
                                                  temperatures=("T",))
    assert [entry["narrowing"] for entry in results["parameters"]] == pytest.approx([1.0, 0.6, 0.3, 0.3])
    floor = results["floor"]
    assert floor["parameters"] == ["k", "n", "x_scale"]
    assert floor["spread"] == pytest.approx((1.0 + 0.6 + 0.3) / 3) and floor["temperature"] == pytest.approx(0.3)
    without = set_calibration.calibration_results(["k", "n", "x_scale"], ranks[:, [0, 1, 3]], spreads[:, [0, 1, 3]],
                                                  n_samples=40, simulated=2, redrawn=0)
    assert without["floor"]["temperature"] is None and without["floor"]["parameters"] == ["k", "n", "x_scale"]
    assert without["floor"]["spread"] == pytest.approx((1.0 + 0.6 + 0.3) / 3)
    values = torch.randn((1000, 3), generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    values = ((values - values.mean(dim=0)) / values.std(dim=0)).to(torch.float32)
    ranks, spreads, _finite = set_calibration.ranked(_Drawn(values), torch.zeros((5, 2)), torch.zeros((5, 3)), 1000)
    prior_like = set_calibration.calibration_results(["k", "T", "x_scale"], ranks, spreads, n_samples=1000,
                                                     simulated=5, redrawn=0, temperatures=("T",))
    assert prior_like["floor"]["spread"] == pytest.approx(1.0, abs=1e-6)
    assert prior_like["floor"]["temperature"] == pytest.approx(1.0, abs=1e-6)


# ── a whole calibration on the processor ─────────────────────────────────────────────────────────────────────────────
def _simulated(cfg, held, design, unreadable: int, *, noise: int = 6, lost=()):
    """Three observations at ``design`` (two spontaneous recordings of 1.5 s), their truths the trainer's rows at seed 5
    and their recordings made up on the processor from a generator seeded at ``noise``, finite but for the row
    ``unreadable``'s (no row for -1), both of whose recordings are not, and each recording ``lost`` names by its row and
    its slot."""
    posterior = held.posterior
    designs = set_calibration.design_of(cfg, posterior, design)
    draws = set_calibration.row_draws(cfg, posterior, held.prior)
    rows = set_calibration.drawn_truths(draws, designs, set_calibration.check_generator("calibration", 5), count=3,
                                        name="calibration", seed=5, device=_CPU)
    generator = torch.Generator().manual_seed(noise)
    width = sum(len(one.columns) for one in posterior.sets)
    row = torch.tensor([0, 0, 1, 1, 2, 2])
    slot = torch.tensor([0, 1, 0, 1, 0, 1])
    finite = row != unreadable
    for lost_row, lost_slot in lost:
        finite &= ~((row == lost_row) & (slot == lost_slot))
    statistics = torch.randn((6, width), generator=generator)
    statistics[~finite] = math.nan
    group = SetGroup(frames=1500, row=row, slot=slot,
                     traces=torch.randn((6, 1, 1500), generator=generator), drive=torch.zeros((6, 1, 1500)),
                     statistics=statistics, offset=torch.zeros((6, 1)), log_scale=torch.zeros((6, 1)),
                     kept=torch.ones((6, 1), dtype=torch.bool), finite=finite)
    batch = SetBatch(groups=(group,), designs=rows.designs, rows=3)
    return set_calibration.Simulated(rows=rows, physical=set_calibration.physical_of(cfg, rows), batch=batch,
                                     tags=design_draws.tag_features(rows.designs, posterior.family),
                                     readable=set_calibration.readable_rows(batch), redrawn=draws.redrawn)


def test_an_unreadable_observation_is_out_of_n_and_counted(cfg, held, monkeypatch):
    """Three observations, the second none of whose recordings is finite: it is unreadable, left out of the
    observations every coverage, its line, the histogram and the narrowing are read over, and counted. The record, of
    kind calibration, its parents the posterior and the prior it was trained from, holds its results alone, as every
    calibration's body does: the check on sets of recordings it is, the design by its name and its file's digest, the
    seed, and what the module names: each parameter in the box's order, its coverage at the four levels with their
    lines, the rank histogram of 20 bins, the mean coverage error and the narrowing; the floor; the observations
    simulated, read and left out; and the share of the finite recordings the in-distribution check flags, by part."""
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    simulated = _simulated(cfg, held, design, unreadable=1)
    assert simulated.readable.tolist() == [True, False, True]
    asked = []

    def simulate(c, posterior, prior, designs, *, count, name, seed, device):
        asked.append((prior.id, tuple(designs.frames.tolist()[0]), count, name, seed, str(device)))
        return simulated

    monkeypatch.setattr(set_calibration, "simulated_observations", simulate)
    monkeypatch.setattr(set_calibration.torch.cuda, "is_available", lambda: True)
    loaded = set_calibration.calibrate_sets(cfg, held.posterior, design, observations=3, n_samples=40, seed=5,
                                            store=held.store, name="unreadable")
    assert asked == [(held.prior.id, (1500, 1500), 3, "calibration", 5, "cuda")]
    manifest = loaded.manifest
    assert manifest.kind == "calibration" and manifest.name == "unreadable"
    assert manifest.parents == {"posterior": held.posterior.id, "prior": held.prior.id}
    text = experiments.experiment_text(design)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert set(manifest.body) == {"results"} and manifest.config["observations"] == 3
    assert manifest.config["n_samples"] == 40 and manifest.config["seed"] == 5
    results = loaded.results
    assert set(results) == {"mode", "check", "design", "seed", "n_samples", "observations", "parameters", "passes",
                            "floor", "non_finite_draws", "in_distribution"}
    assert results["non_finite_draws"] == {"draws": 0, "observations": 0, "unranked": 0}
    assert results["mode"] == "sets" and results["check"] == "calibration"
    assert results["design"] == {"name": "design", "sha256": digest, "text": text} and results["seed"] == 5
    assert json.loads((loaded.path / "results.json").read_text(encoding="utf-8")) == results
    assert results["observations"] == {"simulated": 3, "read": 2, "left_out": 1, "time_scales_redrawn": 0}
    names = list(cfg.params_dict) + list(cfg.rescale_params)
    assert [entry["name"] for entry in results["parameters"]] == names
    for entry in results["parameters"]:
        assert set(entry) == {"name", "coverage", "holds", "rank_histogram", "mean_coverage_error", "narrowing"}
        assert [level["level"] for level in entry["coverage"]] == list(_LEVELS)
        for level in entry["coverage"]:
            assert level["coverage"] in (0.0, 0.5, 1.0), level
            assert level["line"] == set_calibration.coverage_line(level["level"], 2)
        assert len(entry["rank_histogram"]) == 20 and sum(entry["rank_histogram"]) == 2
        assert entry["holds"] == all(level["holds"] for level in entry["coverage"])
        assert entry["narrowing"] > 0.0
    assert results["passes"] == all(entry["holds"] for entry in results["parameters"])
    assert results["floor"]["parameters"] == names and results["floor"]["temperature"] is None
    assert results["in_distribution"] == {"recordings": 4, "distance": 0.0, "excursion": 0.0, "range": 0.0,
                                          "any": 0.0, "element_spread": True}
    json.dumps(results, allow_nan=False)


def _narrowed_alike(posterior, frames: int = 1500):
    """``posterior`` read as a narrowed one whose round was trained at two spontaneous recordings of ``frames`` frames:
    a region holding that design alone, nothing else of it read where it stands in."""
    region = SimpleNamespace(design=({"condition": None, "frames": frames},) * 2)
    return replace(posterior, region=region, accepted=["truncated"])


@pytest.mark.parametrize("narrowed", [False, True], ids=["amortized", "narrowed"])
def test_what_the_truths_drew_again_is_named_for_what_was_drawn(cfg, held, monkeypatch, narrowed):
    """A calibration counts what its truths drew again past the fine-step guard under the name of what was drawn: an
    amortized posterior's truths draw a time scale alone again (``time_scales_redrawn``), a narrowed posterior's a whole
    row inside its region (``rows_redrawn``), as its round's training names them; the narrowed one's record holds the
    consent it was read under."""
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    simulated = replace(_simulated(cfg, held, design, unreadable=-1), redrawn=4)
    posterior = _narrowed_alike(held.posterior) if narrowed else held.posterior
    monkeypatch.setattr(set_calibration, "simulated_observations", lambda *args, **kwargs: simulated)
    monkeypatch.setattr(set_calibration.torch.cuda, "is_available", lambda: True)
    results = set_calibration.calibrate_sets(cfg, posterior, design, observations=3, n_samples=8, seed=5,
                                             store=held.store).results
    key = "rows_redrawn" if narrowed else "time_scales_redrawn"
    assert results["observations"] == {"simulated": 3, "read": 3, "left_out": 0, key: 4}, results["observations"]
    assert results.get("accepted") == (["truncated"] if narrowed else None)


def test_a_calibration_refuses_before_anything_is_spent(cfg, held, monkeypatch):
    """Too few observations or draws, a device that is not a card, a seed out of range and a design outside the family
    are each refused under their own key before anything is simulated or written."""
    design = _design(held.experiment, (None, 1.5), (None, 1.5))

    def simulate(*_args, **_kwargs):
        raise AssertionError("observations were simulated")

    monkeypatch.setattr(set_calibration, "simulated_observations", simulate)
    monkeypatch.setattr(set_calibration.torch.cuda, "is_available", lambda: True)
    before = [(row.id, row.complete) for row in held.store.list("calibration")]
    for knobs, field in ((dict(observations=0), "observations"), (dict(n_samples=0), "n_samples"),
                         (dict(device="cpu"), "device"), (dict(seed=-1), "seed"),
                         (dict(design=_design(held.experiment, (None, 5.0))), "design")):
        given = {"design": design, **knobs}
        with pytest.raises(Refusal) as refused:
            set_calibration.calibrate_sets(cfg, held.posterior, given.pop("design"), store=held.store, **given)
        assert refused.value.field == field, (knobs, refused.value.field, str(refused.value))
    assert [(row.id, row.complete) for row in held.store.list("calibration")] == before, "nothing was written"


def test_a_seed_of_none_is_drawn_and_recorded(cfg, held, monkeypatch):
    """A calibration given no seed draws one, simulates from it and records it."""
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    simulated = _simulated(cfg, held, design, unreadable=-1)
    seeds = []

    def simulate(c, posterior, prior, designs, *, count, name, seed, device):
        seeds.append(seed)
        return simulated

    monkeypatch.setattr(set_calibration, "simulated_observations", simulate)
    monkeypatch.setattr(set_calibration.torch.cuda, "is_available", lambda: True)
    loaded = set_calibration.calibrate_sets(cfg, held.posterior, design, observations=3, n_samples=40,
                                            store=held.store, name="drawn")
    (seed,) = seeds
    assert isinstance(seed, int) and 0 <= seed <= rng.SEED_MAX
    assert loaded.results["seed"] == seed and loaded.manifest.config["seed"] == seed


# ── a calibration at half the step ───────────────────────────────────────────────────────────────────────────────────
#: Today's reading of three observations at two spontaneous recordings of 1.5 s, the second unreadable, 40 draws each
#: at seed 5 (``test_without_half_step_the_calibration_is_as_it_was_before_it``), read from a call made before a
#: calibration at half the step was built: its floor's reading and the histogram's bins each parameter's two ranks
#: lie in.
_BEFORE_HALF_STEP_FLOOR = 1.0094776765118982
_BEFORE_HALF_STEP_BINS = {"k": [18, 19], "n": [10, 19], "beta": [14, 19], "f_max": [19, 19], "s": [17, 18],
                          "lam": [0, 11], "temp": [13, 15], "tau": [15, 17], "tau_c": [12, 15], "delta_E": [6, 11],
                          "x_scale": [6, 7], "t_scale": [0, 0], "f_scale": [0, 3]}
_BEFORE_HALF_STEP_KEYS = {"mode", "check", "design", "seed", "n_samples", "observations", "parameters", "passes",
                          "floor", "non_finite_draws", "in_distribution"}
_CONTROL_KEYS = {"step_divisor", "parameters", "passes", "floor", "non_finite_draws", "in_distribution"}


def _bins(results: dict) -> dict:
    """Each parameter's histogram as the bins its ranks lie in, a bin once a rank."""
    return {entry["name"]: [at for at, count in enumerate(entry["rank_histogram"]) for _ in range(count)]
            for entry in results["parameters"]}


def test_without_half_step_the_calibration_is_as_it_was_before_it(cfg, held, monkeypatch):
    """Without ``half_step``, or with it False, a calibration is today's: three observations at two spontaneous
    recordings of 1.5 s, the second unreadable, 40 draws each at seed 5, simulated once at the step and nothing drawn
    or simulated apart, are read as a call made before a calibration at half the step was built read them: each
    parameter's ranks in the bins they lay in then, and the floor's reading to the bit; the results hold today's keys
    alone, no step divisor and no control, and the record's configuration no ``half_step``."""
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    simulated = _simulated(cfg, held, design, unreadable=1)
    asked = []

    def simulate(c, posterior, prior, designs, *, count, name, seed, device):
        asked.append((count, name, seed))
        return simulated

    def apart(*_args, **_kwargs):
        raise AssertionError("the truths were drawn or simulated apart")

    monkeypatch.setattr(set_calibration, "simulated_observations", simulate)
    monkeypatch.setattr(set_calibration, "drawn_observations", apart)
    monkeypatch.setattr(set_calibration, "simulated_at", apart)
    monkeypatch.setattr(set_calibration.torch.cuda, "is_available", lambda: True)
    for given in ({}, {"half_step": False}):
        asked.clear()
        loaded = set_calibration.calibrate_sets(cfg, held.posterior, design, observations=3, n_samples=40, seed=5,
                                                store=held.store, **given)
        results = loaded.results
        assert asked == [(3, "calibration", 5)], given
        assert set(results) == _BEFORE_HALF_STEP_KEYS, (given, set(results))
        assert "half_step" not in loaded.manifest.config, given
        assert results["observations"] == {"simulated": 3, "read": 2, "left_out": 1, "time_scales_redrawn": 0}
        assert _bins(results) == _BEFORE_HALF_STEP_BINS, given
        assert results["floor"]["spread"] == _BEFORE_HALF_STEP_FLOOR, given
        json.dumps(results, allow_nan=False)


# ── a subset of the variables ────────────────────────────────────────────────────────────────────────────────────────
#: What the flow's ranking (``ranked``) gave, read from a call made before a check read a subset of variables, for the
#: calibration of ``test_without_half_step_the_calibration_is_as_it_was_before_it``: three observations at two
#: spontaneous recordings of 1.5 s, the second unreadable, 40 draws each at seed 5; the sha256 ``_ranked_digest`` takes
#: of the ranks, the spreads and the finite draws, read alike in two processes.
_ONE_VARIABLE_RANKED = "6120484d1f04857ae6c259f76380ac2d665162eee3bd5bf0925c51a260e2e293"


def _ranked_digest(ranks: torch.Tensor, spreads: torch.Tensor, finite: torch.Tensor) -> str:
    """The sha256 of ``ranked``'s three tensors, each its type, its shape and its bytes, in that order."""
    digest = hashlib.sha256()
    for tensor in (ranks.to(torch.int64), spreads.to(torch.float64), finite.to(torch.bool)):
        tensor = tensor.detach().to("cpu").contiguous()
        digest.update(f"{tensor.dtype}|{tuple(tensor.shape)}|".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def test_a_one_variable_calibration_is_the_same_bits_as_before(cfg, held, monkeypatch):
    """A calibration of the posterior of one variable reads as one read before a check read a subset of variables: with
    no variables named, with None, and with its one variable, x, named, its three observations at two spontaneous
    recordings of 1.5 s, the second unreadable, 40 draws each at seed 5, are ranked to the bit as then, and its floor
    reads as then. The record's configuration holds the variables read, x alone."""
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    simulated = _simulated(cfg, held, design, unreadable=1)
    ranked = []
    real = set_calibration.ranked

    def ranking(*args, **kwargs):
        out = real(*args, **kwargs)
        ranked.append(out)
        return out

    monkeypatch.setattr(set_calibration, "ranked", ranking)
    monkeypatch.setattr(set_calibration, "simulated_observations",
                        lambda c, posterior, prior, designs, *, count, name, seed, device: simulated)
    monkeypatch.setattr(set_calibration.torch.cuda, "is_available", lambda: True)
    for given in ({}, {"variables": None}, {"variables": ("x",)}, {"variables": ["x"]}):
        ranked.clear()
        loaded = set_calibration.calibrate_sets(cfg, held.posterior, design, observations=3, n_samples=40, seed=5,
                                                store=held.store, **given)
        (one,) = ranked
        assert _ranked_digest(*one) == _ONE_VARIABLE_RANKED, given
        assert loaded.results["floor"]["spread"] == _BEFORE_HALF_STEP_FLOOR, given
        assert set(loaded.results) == _BEFORE_HALF_STEP_KEYS, given
        assert loaded.manifest.config["variables"] == ["x"], given


def test_a_calibration_at_a_subset_simulates_the_hidden_variable_zeroed_and_records_the_subset(cfg, two, monkeypatch):
    """A posterior of two variables, x kept in every design and p in half of them, calibrated at a design of two
    spontaneous recordings of 1.5 s with x alone named: its truths are drawn and its observations simulated at the
    design's rows, each keeping x and hiding p, made up here as the set simulation call reduces its own, p simulated and
    then its trace, its own numbers, its offset and its log scale put to 0; the record's configuration holds the
    variables read, x alone, and its results hold what a calibration's always held. With none named, every row keeps
    both, and the record holds both. p alone, which leaves out x, kept in every design of the family, is refused under
    the variables drawn; a name the posterior was not trained on, and the names given as one text, under the variables;
    each before anything is simulated or written."""
    design = _design(two.experiment, (None, 1.5), (None, 1.5))
    names = statistic_sets.columns_of(two.posterior.sets, ("x", "p")).names
    own_p = [k for k, name in enumerate(names) if name.startswith("p:")]
    asked = []

    def simulate(c, posterior, prior, designs, *, count, name, seed, device):
        draws = set_calibration.row_draws(c, posterior, prior)
        rows = set_calibration.drawn_truths(draws, designs, set_calibration.check_generator(name, seed), count=count,
                                            name=name, seed=seed, device=_CPU)
        batch = made_up_set_batch(posterior, rows.designs, torch.Generator().manual_seed(seed))
        asked.append((designs, batch))
        return set_calibration.Simulated(rows=rows, physical=set_calibration.physical_of(c, rows), batch=batch,
                                         tags=design_draws.tag_features(rows.designs, posterior.family),
                                         readable=set_calibration.readable_rows(batch), redrawn=draws.redrawn)

    monkeypatch.setattr(set_calibration, "simulated_observations", simulate)
    monkeypatch.setattr(set_calibration.torch.cuda, "is_available", lambda: True)
    for given, kept, recorded in (({"variables": ("x",)}, [True, False], ["x"]),
                                  ({"variables": ["p", "x"]}, [True, True], ["x", "p"]),
                                  ({}, [True, True], ["x", "p"])):
        asked.clear()
        loaded = set_calibration.calibrate_sets(cfg, two.posterior, design, observations=3, n_samples=20, seed=5,
                                                store=two.store, **given)
        ((designs, batch),) = asked
        assert designs.variables == ("x", "p") and designs.kept.tolist() == [kept], given
        for group in batch.groups:
            assert group.kept.tolist() == [kept] * int(group.row.shape[0]), given
            hidden = [not bool(group.traces[:, 1].any()), not bool(group.offset[:, 1].any()),
                      not bool(group.log_scale[:, 1].any()), not bool(group.statistics[:, own_p].any())]
            assert hidden == [not kept[1]] * 4, (given, hidden)
        assert loaded.manifest.config["variables"] == recorded, given
        assert set(loaded.results) == _BEFORE_HALF_STEP_KEYS, given
        assert loaded.results["observations"]["simulated"] == 3, given
    asked.clear()
    before = len(two.store.list("calibration"))
    for variables, field in ((("p",), "variables_drawn"), (("x", "q"), "variables"), ("x", "variables")):
        with pytest.raises(Refusal) as refused:
            set_calibration.calibrate_sets(cfg, two.posterior, design, observations=3, n_samples=20, seed=5,
                                           store=two.store, variables=variables)
        assert refused.value.field == field, (variables, refused.value.field, str(refused.value))
    assert asked == [] and len(two.store.list("calibration")) == before


def _at_half_the_step(cfg, held, design, monkeypatch, *, posterior=None, unreadable=None, lost=None):
    """The drawing and the simulation of a calibration at half the step stood in for on the processor, each call
    recorded: the truths drawn once (a ``Drawn`` of ``_simulated``'s three truths at ``design``, 5 time scales drawn
    again past the guard at half the step, 2 of them past it at the step too); each simulation made up as ``_simulated``
    makes it, on those truths, its recordings from a generator of its step divisor's own, the row
    ``unreadable[divisor]`` unreadable (none when not given) and the recordings ``lost[divisor]`` names, each by its row
    and its slot, not finite. A calibration simulated at the step alone fails."""
    unreadable, lost = dict(unreadable or {}), dict(lost or {})
    made = _simulated(cfg, held, design, unreadable=-1)
    observed = set_calibration.Drawn(rows=made.rows, calls=(), keys=(), word=0, redrawn=5, past_at_the_step=2)
    calls = SimpleNamespace(drawn=[], simulated=[], observed=observed)

    def drawn_observations(c, posterior, prior, designs, *, count, name, seed, device, step_divisor=1):
        calls.drawn.append({"count": count, "name": name, "seed": seed, "frames": designs.frames.tolist(),
                            "device": str(device), "step_divisor": step_divisor})
        return observed

    def simulated_at(c, posterior, drawn, *, device, step_divisor=1):
        one = replace(_simulated(cfg, held, design, unreadable=unreadable.get(step_divisor, -1),
                                 noise=6 + step_divisor, lost=lost.get(step_divisor, ())), rows=drawn.rows)
        calls.simulated.append((drawn, step_divisor, one))
        return one

    def at_the_step_alone(*_args, **_kwargs):
        raise AssertionError("the observations were simulated at the step alone")

    monkeypatch.setattr(set_calibration, "drawn_observations", drawn_observations)
    monkeypatch.setattr(set_calibration, "simulated_at", simulated_at)
    monkeypatch.setattr(set_calibration, "simulated_observations", at_the_step_alone)
    monkeypatch.setattr(set_calibration.torch.cuda, "is_available", lambda: True)
    return calls


def _rankings(monkeypatch) -> list:
    """Each ranking a calibration makes, recorded as it is made: the representations and the truths it is handed and
    the seed torch's processor generator was seeded from."""
    rankings, real = [], set_calibration.ranked

    def ranked(estimator, condition, truths, n_samples, *, each=None):
        rankings.append({"condition": condition.clone(), "truths": truths.clone(), "seed": torch.initial_seed()})
        return real(estimator, condition, truths, n_samples, each=each)

    monkeypatch.setattr(set_calibration, "ranked", ranked)
    return rankings


def test_a_half_step_calibration_draws_once_inside_the_guard_at_half_the_step(cfg, held, monkeypatch):
    """A calibration at half the step draws its truths once, at the calibration's name and seed and at the design's
    own recordings, each time scale inside the fine-step guard read at half the step (a step divisor of 2), and
    simulates those same draws twice, at half the step and then at the step, its control: the same ``Drawn`` handed to
    both, and nothing simulated at the step alone."""
    assert set_calibration.HALF_STEP == 2
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    calls = _at_half_the_step(cfg, held, design, monkeypatch)
    set_calibration.calibrate_sets(cfg, held.posterior, design, observations=3, n_samples=40, seed=5, half_step=True,
                                   store=held.store)
    assert calls.drawn == [{"count": 3, "name": "calibration", "seed": 5, "frames": [[1500, 1500]], "device": "cuda",
                            "step_divisor": 2}]
    assert [divisor for _drawn, divisor, _one in calls.simulated] == [2, 1]
    assert all(drawn is calls.observed for drawn, _divisor, _one in calls.simulated)


def test_the_control_reads_the_same_truths_at_the_step(cfg, held, monkeypatch):
    """The reading at half the step and its control at the step rank the same truths from the same seed, the
    calibration draws' own, each on the representations its own simulation was read to, half the step's first. The
    results are today's keys for the reading at half the step, which decides whether the design passes, with its step
    divisor, 2, and the control's under ``control``: its step divisor, 1, its parameters, its verdict, its floor, its
    draws that were not finite and its in-distribution shares. The observations count the time scales drawn again past
    the guard at half the step and, beside them, those the guard at the step would have drawn again too."""
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    calls = _at_half_the_step(cfg, held, design, monkeypatch)
    rankings = _rankings(monkeypatch)
    results = set_calibration.calibrate_sets(cfg, held.posterior, design, observations=3, n_samples=40, seed=5,
                                             half_step=True, store=held.store).results
    half, step = rankings
    assert torch.equal(half["truths"], step["truths"]) and torch.equal(half["truths"], calls.observed.rows.theta)
    assert half["seed"] == step["seed"] == set_calibration.check_seed(set_calibration.DRAWS, 5)
    batch_frames = int(held.posterior.manifest.body["training"]["batch_frames"])
    for got, (_drawn, divisor, one) in zip((half, step), calls.simulated):
        read, _readings = set_calibration.read_observations(held.posterior, one, batch_frames=batch_frames)
        assert torch.equal(got["condition"], read), divisor
    assert not torch.equal(half["condition"], step["condition"]), "each reading reads its own simulation"
    assert set(results) == _BEFORE_HALF_STEP_KEYS | {"step_divisor", "control"}, set(results)
    assert results["step_divisor"] == 2 and results["control"]["step_divisor"] == 1
    control = results["control"]
    assert set(control) == _CONTROL_KEYS, set(control)
    names = list(cfg.params_dict) + list(cfg.rescale_params)
    for reading in (results, control):
        assert [entry["name"] for entry in reading["parameters"]] == names
        assert reading["passes"] == all(entry["holds"] for entry in reading["parameters"])
        assert reading["non_finite_draws"] == {"draws": 0, "observations": 0, "unranked": 0}
        assert reading["in_distribution"]["recordings"] == 6
    assert results["parameters"] != control["parameters"], "the control is a reading of its own"
    assert results["observations"] == {"simulated": 3, "read": 3, "left_out": 0, "time_scales_redrawn": 5,
                                       "time_scales_redrawn_at_the_step": 2}


def test_an_observation_unreadable_at_either_step_is_left_out_of_both(cfg, held, monkeypatch):
    """Of three observations, the first unreadable at half the step alone and the third at the step alone: both are
    left out of both readings and counted, and each reading ranks the one observation readable at both, its truth
    alone, its histograms summing to it and each line read over it."""
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    calls = _at_half_the_step(cfg, held, design, monkeypatch, unreadable={2: 0, 1: 2})
    rankings = _rankings(monkeypatch)
    results = set_calibration.calibrate_sets(cfg, held.posterior, design, observations=3, n_samples=40, seed=5,
                                             half_step=True, store=held.store).results
    assert [one.readable.tolist() for _drawn, _divisor, one in calls.simulated] == [[False, True, True],
                                                                                     [True, True, False]]
    count = 3
    assert results["observations"] == {"simulated": count, "read": count - 2, "left_out": 2,
                                       "time_scales_redrawn": 5, "time_scales_redrawn_at_the_step": 2}
    for ranking in rankings:
        assert torch.equal(ranking["truths"], calls.observed.rows.theta[[1]])
    for reading in (results, results["control"]):
        for entry in reading["parameters"]:
            assert sum(entry["rank_histogram"]) == count - 2, entry
            assert all(level["line"] == set_calibration.coverage_line(level["level"], count - 2)
                       for level in entry["coverage"]), entry


def test_both_readings_count_the_recordings_finite_at_both_steps(cfg, held, monkeypatch):
    """Of three observations, each readable at both steps, the second recording of the first not finite at half the
    step and the first of the third and the second of the second not finite at the step: the reading at half the step
    and its control each count, in their in-distribution shares, the three recordings finite at both steps alone, so
    that the two compare like with like. Each recording's reading names its observation's row, whatever batch it was
    read in."""
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    _at_half_the_step(cfg, held, design, monkeypatch, lost={2: [(0, 1)], 1: [(2, 0), (1, 1)]})
    results = set_calibration.calibrate_sets(cfg, held.posterior, design, observations=3, n_samples=8, seed=5,
                                             half_step=True, store=held.store).results
    assert results["observations"]["read"] == 3
    assert results["in_distribution"]["recordings"] == results["control"]["in_distribution"]["recordings"] == 3
    made = _simulated(cfg, held, design, unreadable=-1)
    _read, readings = set_calibration.read_observations(held.posterior, made, batch_frames=3000)
    assert [(reading.row, reading.slot) for reading in readings] == [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]


@pytest.mark.parametrize("narrowed", [False, True], ids=["amortized", "narrowed"])
def test_a_half_step_calibration_names_what_its_truths_drew_again_at_both_steps(cfg, held, monkeypatch, narrowed):
    """At half the step, what the truths drew again past the guard is counted under the name of what was drawn, and
    what the guard at the step would have drawn again of it under that name at the step: a time scale alone for an
    amortized posterior, a whole row inside its region for a narrowed one, whose record holds the consent it was read
    under."""
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    posterior = _narrowed_alike(held.posterior) if narrowed else held.posterior
    _at_half_the_step(cfg, held, design, monkeypatch)
    results = set_calibration.calibrate_sets(cfg, posterior, design, observations=3, n_samples=8, seed=5,
                                             half_step=True, store=held.store).results
    key = "rows_redrawn" if narrowed else "time_scales_redrawn"
    assert results["observations"] == {"simulated": 3, "read": 3, "left_out": 0, key: 5, f"{key}_at_the_step": 2}
    assert results.get("accepted") == (["truncated"] if narrowed else None)


def test_the_half_step_record_says_so(cfg, held, monkeypatch, caplog):
    """A calibration at half the step writes one record, its control in it, whose configuration holds ``half_step``
    true beside the settings every calibration records; its log's start line names half the step, and the control's
    coverage table, at the step, follows the reading's at half the step."""
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    _at_half_the_step(cfg, held, design, monkeypatch)
    caplog.set_level(logging.INFO, logger="core")
    before = len(held.store.list("calibration"))
    loaded = set_calibration.calibrate_sets(cfg, held.posterior, design, observations=3, n_samples=40, seed=5,
                                            half_step=True, store=held.store, name="halved")
    assert len(held.store.list("calibration")) == before + 1, "the control is read into the same record"
    config = loaded.manifest.config
    assert config["half_step"] is True
    assert (config["observations"], config["n_samples"], config["seed"]) == (3, 40, 5)
    assert json.loads((loaded.path / "results.json").read_text(encoding="utf-8")) == loaded.results
    said = [record.getMessage() for record in caplog.records if record.name == set_calibration.__name__]
    (start,) = [line for line in said if line.startswith("[sets] calibrating")]
    assert "half the step" in start, start
    tables = [line.splitlines()[0] for line in said if line.startswith("[sets] coverage at the design")]
    assert len(tables) == 2, tables
    assert tables[0].startswith("[sets] coverage at the design 'design' at half the step "), tables
    assert tables[1].startswith("[sets] coverage at the design 'design' at the step "), tables


#: A calibration at half the step of ``_at_half_the_step``'s three observations, 40 draws each at seed 5, every
#: observation readable at both steps (``test_a_half_step_calibration_reads_as_pinned``): the bins each parameter's
#: three ranks lie in and the floor's reading, of the reading at half the step and of its control at the step, pinned
#: so that a change to how the two are read, or put in the results, shows. The two readings' ranks lie in the same bins
#: here, and their floors differ.
_HALF_STEP_BINS = {"k": [18, 19, 19], "n": [7, 14, 19], "beta": [14, 14, 19], "f_max": [18, 19, 19], "s": [16, 17, 18],
                   "lam": [0, 0, 10], "temp": [12, 15, 16], "tau": [10, 15, 17], "tau_c": [12, 16, 18],
                   "delta_E": [3, 6, 10], "x_scale": [6, 11, 12], "t_scale": [0, 0, 0], "f_scale": [0, 0, 1]}
_HALF_STEP_FLOOR = 1.0195182729812493
_CONTROL_BINS = _HALF_STEP_BINS
_CONTROL_FLOOR = 1.019513308081666


def test_a_half_step_calibration_reads_as_pinned(cfg, held, monkeypatch):
    """A calibration at half the step of three observations at two spontaneous recordings of 1.5 s, 40 draws each at
    seed 5, its recordings made up at each step as ``_at_half_the_step`` makes them: the reading at half the step and
    its control at the step each hold the bins and the floor pinned for it, and the observations' counts hold both
    steps'."""
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    _at_half_the_step(cfg, held, design, monkeypatch)
    results = set_calibration.calibrate_sets(cfg, held.posterior, design, observations=3, n_samples=40, seed=5,
                                             half_step=True, store=held.store).results
    assert results["observations"] == {"simulated": 3, "read": 3, "left_out": 0, "time_scales_redrawn": 5,
                                       "time_scales_redrawn_at_the_step": 2}
    control = results["control"]
    assert (_bins(results), results["floor"]["spread"]) == (_HALF_STEP_BINS, _HALF_STEP_FLOOR)
    assert (_bins(control), control["floor"]["spread"]) == (_CONTROL_BINS, _CONTROL_FLOOR)


# ── what a calibration lets go ───────────────────────────────────────────────────────────────────────────────────────
def test_reading_observations_lets_each_batch_go_before_the_next_is_copied(cfg, held, monkeypatch):
    """Read in batches of one observation each, every batch the reading copies to the encoder's device is let go, and
    so is the piece of the simulation it was cut from, before the next is copied: no two are held at once."""
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    made = _simulated(cfg, held, design, unreadable=-1)
    copy, refs, alive = set_calibration._on, [], []

    def on(batch, device):
        alive.append([ref() is not None for ref in refs])
        copied = copy(batch, device)
        refs.extend((weakref.ref(batch), weakref.ref(copied)))
        return copied

    monkeypatch.setattr(set_calibration, "_on", on)
    representation, readings = set_calibration.read_observations(held.posterior, made, batch_frames=3000)
    assert alive == [[], [False, False], [False] * 4], alive
    assert representation.shape[0] == 3 and len(readings) == 6


def test_ranking_lets_each_batch_of_draws_go_before_the_next_is_drawn(monkeypatch):
    """Ranked in batches of four draws, ten an observation, each batch of the flow's draws is let go, and so is its copy
    in double precision, before the next is drawn: no two batches of draws are held at once."""
    monkeypatch.setattr(set_calibration, "PROCESSOR_DRAWS", 4)
    refs, alive = [], []

    class Flow:
        """Draws in double precision, so that the draws and their copy in double precision are one tensor."""

        def sample(self, shape, condition):
            alive.append(sum(ref() is not None for ref in refs))
            (n,) = shape
            drawn = torch.randn((n, int(condition.shape[0]), 3), dtype=torch.float64)
            refs.append(weakref.ref(drawn))
            return drawn

    ranks, _spreads, finite = set_calibration.ranked(Flow(), torch.zeros((2, 5)), torch.zeros((2, 3)), 10)
    assert alive == [0] * 6, alive
    assert finite.tolist() == [10, 10] and int(ranks.max()) <= 10


def test_a_batch_of_draws_on_the_card_stays_under_the_size_its_solve_turns_slow_at(monkeypatch):
    """However much room the card has, a batch holds fewer than 2^19 draws, the size from which one triangular solve
    inside the flow takes seconds: 1,000 observations of 1,000 draws go 512 at a time, the batch a limit of 6 GiB gives,
    and an observation of a million draws 2^18 at a time. With little room the room decides, as it did."""
    class Condition:
        shape, device = (1000, 4), torch.device("cuda")

        def __getitem__(self, _rows):
            return self

    monkeypatch.setattr(torch.random, "fork_rng", lambda devices: contextlib.nullcontext())
    for name, value in (("synchronize", None), ("reset_peak_memory_stats", None), ("memory_allocated", 0),
                        ("max_memory_allocated", 1)):
        monkeypatch.setattr(torch.cuda, name, lambda _device, value=value: value)
    flow = SimpleNamespace(sample=lambda _shape, _condition: None)
    room = {}
    monkeypatch.setattr(set_calibration.memory, "sim_memory_budget_elements", lambda _device, _dtype: room["elements"])
    room["elements"] = 2 ** 40
    assert set_calibration._draw_batch(flow, Condition(), 1000) == (512, 1000)
    assert set_calibration._draw_batch(flow, Condition(), 10 ** 6) == (1, 2 ** 18)
    room["elements"] = 2 ** 16                 # half of four bytes each: 131,072 draws of a byte
    assert set_calibration._draw_batch(flow, Condition(), 1000) == (128, 1000)


def test_ranked_with_a_hook_ranks_to_the_bit_as_without_and_shows_it_every_draw(monkeypatch):
    """A hook handed to the ranking reads every batch of draws and changes nothing: under one seed, ranked with it and
    without it, five observations of 40 draws each, in batches of 16 draws an observation, from a flow drawing normals
    of which some are not finite, give the same ranks, spreads and finite draws, bit for bit. The hook is called after
    every batch with the first observation of the batch, its draws (draws, observations, parameters) and their finite
    mask (draws, observations, 1), each the flow's own; its rows times its draws sum to the observations times the
    draws, each observation's to its draws, and the finite draws it is shown are those counted."""
    monkeypatch.setattr(set_calibration, "PROCESSOR_DRAWS", 16)

    class Flow:
        def sample(self, shape, condition):
            (n,) = shape
            drawn = torch.randn((n, int(condition.shape[0]), 3))
            drawn[torch.rand((n, int(condition.shape[0]))) < 0.05] = math.nan
            return drawn

    condition, truths = torch.zeros((5, 4)), torch.zeros((5, 3))
    with rng.seeded(11, _CPU):
        without = set_calibration.ranked(Flow(), condition, truths, 40)
    seen = []

    def each(first, drawn, finite):
        assert drawn.dim() == 3 and finite.shape == (*drawn.shape[:2], 1) and finite.dtype == torch.bool
        assert torch.equal(finite, torch.isfinite(drawn).all(dim=-1, keepdim=True))
        seen.append((first, int(drawn.shape[0]), int(drawn.shape[1]), finite[..., 0].sum(dim=0).tolist()))

    with rng.seeded(11, _CPU):
        hooked = set_calibration.ranked(Flow(), condition, truths, 40, each=each)
    for one, other in zip(without, hooked):
        assert one.dtype == other.dtype and torch.equal(one, other)
    assert sum(take * rows for _first, take, rows, _finite in seen) == 5 * 40
    per_observation, finite_seen = [0] * 5, [0] * 5
    for first, take, rows, finite in seen:
        for k in range(rows):
            per_observation[first + k] += take
            finite_seen[first + k] += finite[k]
    assert per_observation == [40] * 5 and finite_seen == hooked[2].tolist()
    assert min(hooked[2].tolist()) < 40, "the flow drew some draws that are not finite"


def test_a_half_step_calibration_lets_the_half_steps_recordings_go_before_the_steps(cfg, held, monkeypatch):
    """At half the step, the processor's copy of the recordings simulated at half the step is let go once read, before
    those at the step are simulated: the two steps' recordings are never held at once."""
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    calls = _at_half_the_step(cfg, held, design, monkeypatch)
    simulate, refs, alive = set_calibration.simulated_at, [], []

    def simulated_at(c, posterior, drawn, *, device, step_divisor=1):
        alive.append([ref() is not None for ref in refs])
        one = simulate(c, posterior, drawn, device=device, step_divisor=step_divisor)
        calls.simulated.clear()
        refs.append(weakref.ref(one))
        return one

    monkeypatch.setattr(set_calibration, "simulated_at", simulated_at)
    set_calibration.calibrate_sets(cfg, held.posterior, design, observations=3, n_samples=8, seed=5, half_step=True,
                                   store=held.store)
    assert alive == [[], [False]], alive


# ── the region's refusals, re-filed ──────────────────────────────────────────────────────────────────────────────────
def _box_region(dimension: int, *, lo, hi):
    """A narrowing round's region stand-in over ``dimension`` latent coordinates, measured in them as they are (no
    z-scoring, its axes the coordinates' own): from ``lo`` to ``hi`` along the first ``len(lo)``, the whole line along
    the rest."""
    return SimpleNamespace(theta_mean=torch.zeros(dimension, dtype=torch.float64),
                           theta_std=torch.ones(dimension, dtype=torch.float64),
                           axes=torch.eye(dimension, dtype=torch.float64),
                           lo=torch.tensor(lo, dtype=torch.float64), hi=torch.tensor(hi, dtype=torch.float64))


#: The set trainer's three refusals of a narrowing round's region, each by the opening of its reason: the region
#: prior's two (a region that keeps none of the prior; rounds of draws that leave rows outside it) and the region's
#: chunk's (rows whose time scales stay past the fine-step guard).
_REGION_REFUSALS = {"none kept": "None of 65,536 draws of the prior lies inside the narrowing round's region",
                    "too little kept": "Draws of the prior made 1,000 times over leave rows of the narrowing round",
                    "past the guard": "Rows of the narrowing round drawn 1,000 times over still take a recording"}


@pytest.mark.parametrize("half_step", [False, True], ids=["at the step", "at half the step"])
@pytest.mark.parametrize("refusal", list(_REGION_REFUSALS))
def test_each_region_refusal_reaches_a_check_without_the_advice(cfg, held, monkeypatch, refusal, half_step):
    """Each of the set trainer's three refusals of a narrowing round's region, made under the level as the region's
    rows are drawn (``RegionPrior.sample``'s two, for a region that keeps none of the prior and for rounds of draws
    that leave rows outside it, and ``RowDraws._chunk_inside``'s, for rows the region's time scales keep past the
    fine-step guard), reaches a calibration, at the step and at half the step, re-filed under the posterior
    (``drawn_inside``) before anything is simulated: its reason kept, the posterior named, and its text ending on the
    round that draws a region that keeps more, without the advice to raise the level or narrow fewer directions, which
    no check takes, and naming no flag. The trainer's refusal carries its reason apart from its advice, and the check
    re-files the reason alone: advice of any words is left out."""
    dimension = len(cfg.params_dict) + len(cfg.rescale_params)
    made = set_training.RegionRefusal("A reason.", "Its advice.", field="hpd_level")
    assert isinstance(made, Refusal) and (str(made), made.reason, made.advice, made.field) == (
        "A reason. Its advice.", "A reason.", "Its advice.", "hpd_level")
    monkeypatch.setattr(set_training, "REGION_ADVICE", "Advice in other words.")
    real = set_calibration.row_draws

    def inside_a_region(*args, **kwargs):
        draws = real(*args, **kwargs)
        if refusal == "past the guard":
            draws.dt_nd_min = 1e-30
            region, kept = _box_region(dimension, lo=[], hi=[]), 1.0
        else:
            region, kept = _box_region(dimension, lo=[1.0], hi=[0.0]), (0.0 if refusal == "none kept" else 1.0)
        draws.inside = set_training.RegionPrior(draws.latent, region, kept=kept)
        return draws

    def spent(*_args, **_kwargs):
        raise AssertionError("observations were simulated")

    seeded = rng.seeded
    monkeypatch.setattr(rng, "seeded", lambda seed, device: seeded(seed, _CPU))
    monkeypatch.setattr(set_calibration, "row_draws", inside_a_region)
    monkeypatch.setattr(set_calibration, "simulated_at", spent)
    monkeypatch.setattr(set_calibration.torch.cuda, "is_available", lambda: True)
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    with pytest.raises(Refusal) as refused:
        set_calibration.calibrate_sets(cfg, held.posterior, design, observations=4, n_samples=4, seed=1,
                                       store=held.store, **({"half_step": True} if half_step else {}))
    said = str(refused.value)
    assert refused.value.field == "posterior", (refused.value.field, said)
    assert said.startswith(_REGION_REFUSALS[refusal]), said
    assert "the posterior 'held'" in said, said
    assert "Raise the level" not in said and "narrow fewer directions" not in said, said
    assert "Advice in other words." not in said and " The region is the one the posterior 'held'" in said, said
    assert said.endswith("draws one that keeps more."), said
    assert "--" not in said, said


# ── a narrowed average ───────────────────────────────────────────────────────────────────────────────────────────────
def test_a_check_of_a_narrowed_average_draws_its_truths_inside_its_region(cfg, held, tmp_path):
    """Two trainings of one narrowing round of the held posterior, narrowed in one region around an observation of two
    spontaneous recordings of 1.5 s, each of its own seed and z-scoring, averaged: the narrowed average reads back with
    the consent to read a narrowed posterior, holding the round's region, and a check of it draws its truths, at the
    step and at half of it, inside that region at the round's design, where many of the prior's draws are not."""
    store = ArtifactStore(tmp_path / "narrowed-average")
    posterior, n = held.posterior, len(cfg.params_dict) + len(cfg.rescale_params)
    draws = set_calibration.row_draws(cfg, posterior, held.prior)
    with rng.seeded(4, _CPU):
        latent = draws.latent.sample((20_000,)).double()
    q = torch.quantile(((latent - posterior.theta_mean) / posterior.theta_std)[:, :2],
                       torch.tensor([0.15, 0.85], dtype=torch.float64), dim=0)
    region = set_rounds.SetRegion(axes=torch.eye(n, dtype=torch.float64), lo=q[0], hi=q[1],
                                  theta_mean=posterior.theta_mean, theta_std=posterior.theta_std, level=0.999,
                                  n_directions=2, parent=posterior.id, observation_digest="ab" * 8,
                                  design=({"condition": None, "frames": 1500},) * 2,
                                  prior_fingerprint=held.prior.fingerprint)
    narrowing = set_training.Narrowing(region=region, designs=set_rounds.designs_at(region, posterior),
                                       observation="20260101T000009",
                                       record={"truth": None, "prior_kept": 0.5, "inside_guard": 1.0})
    grid = design_draws.length_grid(held.experiment.family.length, held.experiment.frame_interval)
    shape = set_training.encoder_shape(held.experiment, _GENERIC, learned=True, n_params=n)
    for name, seed, shift in (("one", 6, 0.0), ("two", 7, 0.3)):
        with rng.seeded(seed, _CPU):
            encoder, estimator = set_records.build_networks(shape, flags_of(_GENERIC), _CPU)
        encoder.seen_lo.fill_(-1e30)
        encoder.seen_hi.fill_(1e30)
        set_records.write_set_posterior(
            store, cfg, prior=held.prior, experiment=held.experiment, chosen=_GENERIC, learned=True, grid=grid,
            encoder=encoder, estimator=estimator, theta_mean=posterior.theta_mean + shift,
            theta_std=posterior.theta_std * (1.0 + shift), spread=None,
            training={"passes": 1, "stop": "max_passes", "batch_frames": 2 ** 17, "call_frames": 2 ** 19}, name=name,
            narrowing=narrowing)
    set_average.average_sets(cfg, ["one", "two"], name="navg", store=store, accept=Accept(truncated=True))
    average = set_records.load_set_posterior(store, cfg, "navg", accept=Accept(truncated=True))
    assert average.region.digest() == region.digest() and len(average.members) == 2
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    designs = set_calibration.design_of(cfg, average, design)
    assert designs.frames.tolist() == [[1500, 1500]]
    for divisor in (1, 2):
        drawn = set_calibration.drawn_observations(cfg, average, held.prior, designs, count=64, name="calibration",
                                                   seed=3, device=_CPU, step_divisor=divisor)
        inside = region.contains(drawn.rows.theta.double() * average.theta_std + average.theta_mean)
        assert bool(inside.all()), divisor
        assert drawn.rows.designs.frames.tolist() == [[1500, 1500]] * 64
    share = float(region.contains(latent).double().mean())
    assert 0.1 < share < 0.7, share


# ── the design ───────────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_designs_own_recordings_are_one_row_of_the_posteriors_family(cfg, held):
    """A design's recordings, in its order, are one row of designs of the posterior's family: each its condition's
    place among the design's, -1 for a spontaneous one, and its length in frames of the frame interval; the design's
    own family block is not read."""
    design = replace(_design(held.experiment, (None, 1.5), ("tone", 2.0)),
                     family=replace(held.experiment.family, recordings=(1, 1)))
    designs = set_calibration.design_of(cfg, held.posterior, design)
    assert designs.frames.tolist() == [[1500, 2000]] and designs.condition.tolist() == [[-1, 0]]
    assert designs.entry_points == tuple(held.posterior.family.entry_points)


_THREE = ComponentSpec("sin", "F", {"amp": 2e-12, "freq": 31.64, "phase": 0.0, "offset": 0.0}, 1)


@pytest.mark.parametrize("case, named", [("condition", "Recording 2"), ("length", "Recording 2"),
                                         ("count", "Recording 9"), ("frame interval", None)])
def test_a_design_outside_the_posteriors_family_is_refused_by_field(cfg, held, case, named):
    """A design is checked against the posterior's family as an inference checks the recordings it is given: a
    condition the family could not draw (three components where it draws two at most), a recording longer than its
    longest, more spontaneous recordings than it draws in a set, and a frame interval other than the posterior's are
    each refused under the design, naming the design and the recording at fault."""
    if case == "condition":
        design = _design(held.experiment, (None, 1.5), ("three", 1.5),
                         conditions=(Condition("three", (_THREE, _THREE, _THREE)),))
    elif case == "length":
        design = _design(held.experiment, (None, 1.5), (None, 5.0))
    elif case == "count":
        design = _design(held.experiment, *[(None, 1.5)] * 9)
    else:
        design = replace(_design(held.experiment, (None, 1.5)), frame_interval=0.002)
    with pytest.raises(Refusal) as refused:
        set_calibration.design_of(cfg, held.posterior, design)
    message = str(refused.value)
    assert refused.value.field == "design", (refused.value.field, message)
    assert "'design'" in message, message
    if named is not None:
        assert named in message, message


# ── one observation of a given truth ─────────────────────────────────────────────────────────────────────────────────
def test_a_given_truth_is_simulated_from_the_checks_generator_inside_the_trainers_guard(cfg, held, monkeypatch):
    """One observation of a given truth (``simulated_truth``): the truth, in the box's order and the physical
    parameters, put in the simulator's parameters and the posterior's z-scored coordinates as the trainer puts a row,
    at the design given; cut into calls as the posterior's training cut its validation, each call's keys and then the
    seed of the starts' generator drawn from the check's generator, as a calibration draws them, nothing drawn again;
    simulated with torch's generators seeded from the check's seed and left as they were. Its time scale is held to
    the set trainer's fine-step guard at the clock the set simulation call reads: across the box's time scales, with the
    guard brought down so that some are past it, a truth is refused under the cell exactly where the trainer's draws
    would draw its time scale again."""
    from core.Solvers import fused
    design = _design(held.experiment, (None, 1.5), ("tone", 2.0))
    designs = set_calibration.design_of(cfg, held.posterior, design)
    truth = torch.tensor([value for value, _ in cfg.params_dict.values()]
                         + [value for value, _ in cfg.rescale_params.values()], dtype=torch.float64)
    handed = []

    def simulated_at(_cfg, posterior, drawn, *, device, step_divisor=1):
        handed.append((posterior, drawn, device, step_divisor, torch.rand(1)))
        return "simulated"

    monkeypatch.setattr(set_calibration, "simulated_at", simulated_at)
    before = torch.get_rng_state()
    assert set_calibration.simulated_truth(cfg, held.posterior, designs, truth, name="cell", seed=7,
                                           device=_CPU) == "simulated"
    assert torch.equal(torch.get_rng_state(), before)
    ((posterior, drawn, device, divisor, drew),) = handed
    assert posterior is held.posterior and (device, divisor) == (_CPU, 1)
    with rng.seeded(set_calibration.check_seed("cell", 7), _CPU):
        assert torch.equal(drew, torch.rand(1)), "simulated with torch's generators seeded from the check's seed"
    generator = set_calibration.check_generator("cell", 7)
    keys = training_rows.pass_keys(generator)
    word = int(torch.randint(0, 2 ** 32, (1,), generator=generator, dtype=torch.int64))
    assert (drawn.keys, drawn.word, len(drawn.calls)) == ((keys,), word, 1)
    assert (drawn.redrawn, drawn.past_at_the_step) == (0, 0)
    nd, rescale = set_training.to_typed(truth[None], list(cfg.params_dict),
                                        registry.get(cfg.model).compiled.param_names)
    assert torch.equal(drawn.rows.nd, nd) and torch.equal(drawn.rows.rescale, rescale)
    assert torch.equal(drawn.calls[0].nd, nd) and torch.equal(drawn.rows.designs.frames, designs.frames)
    transform = reparam.build_inferred_bijection(cfg, log_params=list(
        held.posterior.manifest.body["transform"]["log_params"]))
    latent = transform.inv(truth.to(torch.float32)[None]).double()
    assert torch.allclose(drawn.rows.theta.double(), (latent - held.posterior.theta_mean) / held.posterior.theta_std,
                          atol=1e-5)

    monkeypatch.setattr(fused, "MAX_FINE_STEPS", 20 * 1999)
    draws = set_calibration.row_draws(cfg, held.posterior, held.prior)
    column = len(cfg.params_dict) + cfg.rescale_idx["t_scale"]
    longest = designs.frames.max(dim=1).values
    verdicts = []
    for t_scale in torch.linspace(1.0, 40.0, 40, dtype=torch.float64).tolist():
        moved = truth.clone()
        moved[column] = t_scale
        past = bool(draws.past_the_guard(torch.tensor([t_scale]), longest).any())
        try:
            set_calibration.truth_rows(cfg, held.posterior, designs, moved)
        except Refusal as error:
            assert error.field == "cell" and past, (t_scale, str(error))
        else:
            assert not past, t_scale
        verdicts.append(past)
    assert any(verdicts) and not all(verdicts), verdicts


def test_the_clock_guard_reads_only_the_frame_and_least_step(cfg, held, monkeypatch):
    """The guard a given truth is held to (``GuardAtTheClock``) is the set trainer's fine-step guard alone, at the
    clock the trainer's draws read: it holds the frame interval and the least fine step, in the cell's time unit, that
    the set simulation call reads for the posterior's experiment, and nothing else of the trainer's draws, no prior and
    no family; and across the box's time scales, those that are no number above 0 among them, and recordings of one
    frame to a few thousand, with the guard brought down so that some are past it, it finds past the guard exactly the
    rows the trainer's draws find past it. Were the trainer's guard to read anything of its draws but the two, this one,
    which holds nothing else, would fail."""
    from core.Solvers import fused
    experiment = held.posterior.experiment
    guard = set_calibration.GuardAtTheClock.for_experiment(cfg, None, experiment, (), log_params=(), model_names=())
    dt_exp, dt_nd_min, _steady = set_training._clock_of(cfg, experiment)
    assert vars(guard) == {"dt_exp": float(dt_exp), "dt_nd_min": float(dt_nd_min)}
    monkeypatch.setattr(fused, "MAX_FINE_STEPS", 20 * 1999)
    draws = set_calibration.row_draws(cfg, held.posterior, held.prior)
    t_scales = torch.cat([torch.linspace(0.5, 40.0, 80, dtype=torch.float64),
                          torch.tensor([0.0, -1.0, math.nan, math.inf], dtype=torch.float64)])
    verdicts = []
    for frames in (1, 2, 1000, 2000, 4000):
        longest = torch.full(t_scales.shape, frames, dtype=torch.int64)
        past = draws.past_the_guard(t_scales, longest)
        assert torch.equal(guard.past_the_guard(t_scales, longest), past), frames
        verdicts.extend(past[:80].tolist())
    assert any(verdicts) and not all(verdicts), verdicts


def test_a_batch_of_two_variables_is_put_back_in_each_kept_channels_units():
    """A recording of two variables is put back in its channels' units (``channel_recordings``) a variable at a time,
    each its trace times its scale plus its offset, as an inference's file holds it: (frames, variables), the channels'
    order, for one that keeps both; (frames,) for one that keeps x alone, p's left out; and a recording whose frames
    are not all finite reads so."""
    generator = torch.Generator().manual_seed(23)
    n, frames = 3, 300
    traces = torch.randn((n, 2, frames), generator=generator)
    traces[2, 0, 7] = math.nan
    offset = torch.tensor([[3.0, 0.5], [2.0, 0.25], [1.0, 0.75]])
    log_scale = torch.tensor([[0.1, -2.0], [0.2, -2.5], [0.3, -3.0]])
    kept = torch.tensor([[True, True], [True, False], [True, True]])
    group = SetGroup(frames=frames, row=torch.zeros(n, dtype=torch.int64), slot=torch.arange(n), traces=traces,
                     drive=torch.zeros((n, 0, frames)), statistics=torch.zeros((n, 2)), offset=offset,
                     log_scale=log_scale, kept=kept, finite=torch.ones(n, dtype=torch.bool))
    batch = SetBatch(groups=(group,), designs=SimpleNamespace(variables=("x", "p")), rows=1)
    raw = traces.double() * torch.exp(log_scale.double())[:, :, None] + offset.double()[:, :, None]
    (both, both_finite), (alone, alone_finite), (gap, gap_finite) = set_calibration.channel_recordings(batch)
    assert both.dtype == torch.float64 and tuple(both.shape) == (frames, 2) and torch.equal(both, raw[0].T)
    assert tuple(alone.shape) == (frames,) and torch.equal(alone, raw[1, 0])
    assert (both_finite, alone_finite, gap_finite) == (True, True, False) and tuple(gap.shape) == (frames, 2)


# ── on the card ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _tiny_posterior(cfg, store):
    """A tiny training of the development family cut to recordings of 1 to 2 s (a pass of 64 rows, a validation of 32,
    two passes), written to ``store``: its experiment, its prior, its posterior read back on the card and that
    configuration."""
    experiment = _experiment(noise=0.5)
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    trained = set_training.train_sets(cfg, prior, experiment, seed=11, pass_rows=64, validation_rows=32, max_passes=2,
                                      batch_frames=2 ** 17, call_frames=2 ** 19, store=store)
    card = _config("cuda")
    return experiment, prior, set_records.load_set_posterior(store, card, trained.id), card


@pytest.mark.gpu
def test_a_tiny_calibration_runs_on_the_card(cfg, store):
    """A tiny training of the development family cut to recordings of 1 to 2 s (a pass of 64 rows, a validation of 32,
    two passes), its posterior read back on the card, calibrated at a design of a spontaneous recording and a tone, 8
    observations of 50 draws each. The observations simulated twice from one seed are the same truths and the same
    bits; the record holds every parameter's coverage at the four levels, between 0 and 1, its histogram summing to
    the observations read, a finite narrowing above 0 and a floor with no temperature on this box."""
    experiment, prior, posterior, card = _tiny_posterior(cfg, store)
    design = _design(experiment, (None, 1.5), ("tone", 2.0))
    designs = set_calibration.design_of(card, posterior, design)
    loaded = set_records.load_training_prior(store, card, prior.id)
    began = time.monotonic()
    twice = [set_calibration.simulated_observations(card, posterior, loaded, designs, count=8, name="calibration",
                                                    seed=3, device="cuda") for _ in range(2)]
    one, two = twice
    assert torch.equal(one.rows.theta, two.rows.theta) and torch.equal(one.readable, two.readable)
    assert [group.frames for group in one.batch.groups] == [2000, 1500]
    for mine, theirs in zip(one.batch.groups, two.batch.groups):
        assert mine.traces.device.type == "cpu"
        for name in set_simulation.GROUP_FIELDS:
            assert torch.equal(getattr(mine, name), getattr(theirs, name)), name
    calibration = set_calibration.calibrate_sets(card, posterior, design, observations=8, n_samples=50, seed=3,
                                                 store=store)
    seconds = time.monotonic() - began
    assert calibration.manifest.parents == {"posterior": posterior.id, "prior": prior.id}
    assert calibration.results["seed"] == 3 and calibration.results["design"]["name"] == "design"
    results = calibration.results
    read = results["observations"]["read"]
    assert read + results["observations"]["left_out"] == 8 and read >= 1
    assert results["n_samples"] == 50
    for entry in results["parameters"]:
        assert all(0.0 <= level["coverage"] <= 1.0 for level in entry["coverage"]), entry
        assert sum(entry["rank_histogram"]) == read
        assert math.isfinite(entry["narrowing"]) and entry["narrowing"] > 0.0
    assert math.isfinite(results["floor"]["spread"]) and results["floor"]["temperature"] is None
    assert seconds < 600, seconds


@pytest.mark.gpu
def test_a_tiny_half_step_calibration_runs_on_the_card(cfg, store):
    """The tiny training of the card's calibration test, its posterior read back on the card, calibrated at half the
    step at a design of a spontaneous recording and a tone, 8 observations of 50 draws each from seed 3: the reading
    at half the step and its control at the step read the same observations, each parameter's histogram in each
    summing to them, every coverage between 0 and 1; one record, its configuration saying so."""
    experiment, prior, posterior, card = _tiny_posterior(cfg, store)
    design = _design(experiment, (None, 1.5), ("tone", 2.0))
    began = time.monotonic()
    calibration = set_calibration.calibrate_sets(card, posterior, design, observations=8, n_samples=50, seed=3,
                                                 half_step=True, store=store)
    seconds = time.monotonic() - began
    assert calibration.manifest.parents == {"posterior": posterior.id, "prior": prior.id}
    assert calibration.manifest.config["half_step"] is True
    results = calibration.results
    assert results["step_divisor"] == 2 and results["control"]["step_divisor"] == 1
    read = results["observations"]["read"]
    assert read + results["observations"]["left_out"] == 8 and read >= 1
    for reading in (results, results["control"]):
        for entry in reading["parameters"]:
            assert all(0.0 <= level["coverage"] <= 1.0 for level in entry["coverage"]), entry
            assert sum(entry["rank_histogram"]) == read, entry
    assert seconds < 600, seconds
