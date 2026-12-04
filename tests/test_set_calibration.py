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
      design, naming the recording.
On the card: a tiny training's posterior calibrated at a design of its family, 8 observations of 50 draws each, the
observations simulated twice from one seed the same bits.

Everything is written to the suites' temp store; the models are registered from their files and taken out again.
"""
import hashlib
import json
import math
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from core import cli, config, experiments, registry, rng
from core.artifacts import ArtifactStore
from core.experiments import Box, ComponentSpec, Condition, Recording, read_experiment
from core.refusals import Refusal
from core.SBI import (design_draws, hybrid, set_calibration, set_records, set_simulation, set_training, statistic_sets,
                      training_rows)
from core.SBI.set_encoder import flags_of
from core.SBI.set_simulation import SetBatch, SetGroup
from tests._fixtures import _prior_artifact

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
    reading averages it over the box's parameters but the temperature ``T``, which is reported apart, and None when
    the box holds none. Draws exactly as spread as the prior's, in the flow's coordinates, read 1."""
    names = ["k", "n", "T", "x_scale"]
    spreads = torch.tensor([[1.0, 0.5, 0.2, 0.3], [1.0, 0.7, 0.4, 0.3]], dtype=torch.float64)
    ranks = torch.full((2, 4), 20)
    results = set_calibration.calibration_results(names, ranks, spreads, n_samples=40, simulated=2, redrawn=0)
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
                                                     simulated=5, redrawn=0)
    assert prior_like["floor"]["spread"] == pytest.approx(1.0, abs=1e-6)
    assert prior_like["floor"]["temperature"] == pytest.approx(1.0, abs=1e-6)


# ── a whole calibration on the processor ─────────────────────────────────────────────────────────────────────────────
def _simulated(cfg, held, design, unreadable: int):
    """Three observations at ``design`` (two spontaneous recordings of 1.5 s), their truths the trainer's rows at seed 5
    and their recordings made up on the processor, finite but for the row ``unreadable``'s (no row for -1), both of
    whose recordings are not."""
    posterior = held.posterior
    designs = set_calibration.design_of(cfg, posterior, design)
    draws = set_calibration.row_draws(cfg, posterior, held.prior)
    rows = set_calibration.drawn_truths(draws, designs, set_calibration.check_generator("calibration", 5), count=3,
                                        name="calibration", seed=5, device=_CPU)
    generator = torch.Generator().manual_seed(6)
    width = sum(len(one.columns) for one in posterior.sets)
    row = torch.tensor([0, 0, 1, 1, 2, 2])
    finite = row != unreadable
    statistics = torch.randn((6, width), generator=generator)
    statistics[~finite] = math.nan
    group = SetGroup(frames=1500, row=row, slot=torch.tensor([0, 1, 0, 1, 0, 1]),
                     traces=torch.randn((6, 1500), generator=generator), drive=torch.zeros((6, 1, 1500)),
                     statistics=statistics, offset=torch.zeros(6), log_scale=torch.zeros(6), finite=finite)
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
    digest = hashlib.sha256(experiments.experiment_text(design).encode("utf-8")).hexdigest()
    assert set(manifest.body) == {"results"} and manifest.config["observations"] == 3
    assert manifest.config["n_samples"] == 40 and manifest.config["seed"] == 5
    results = loaded.results
    assert set(results) == {"mode", "check", "design", "seed", "n_samples", "observations", "parameters", "passes",
                            "floor", "non_finite_draws", "in_distribution"}
    assert results["non_finite_draws"] == {"draws": 0, "observations": 0, "unranked": 0}
    assert results["mode"] == "sets" and results["check"] == "calibration"
    assert results["design"] == {"name": "design", "sha256": digest} and results["seed"] == 5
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


# ── on the card ──────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_a_tiny_calibration_runs_on_the_card(cfg, store):
    """A tiny training of the development family cut to recordings of 1 to 2 s (a pass of 64 rows, a validation of 32,
    two passes), its posterior read back on the card, calibrated at a design of a spontaneous recording and a tone, 8
    observations of 50 draws each. The observations simulated twice from one seed are the same truths and the same
    bits; the record holds every parameter's coverage at the four levels, between 0 and 1, its histogram summing to
    the observations read, a finite narrowing above 0 and a floor with no temperature on this box."""
    experiment = _experiment(noise=0.5)
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    trained = set_training.train_sets(cfg, prior, experiment, seed=11, pass_rows=64, validation_rows=32, max_passes=2,
                                      batch_frames=2 ** 17, call_frames=2 ** 19, store=store)
    card = _config("cuda")
    posterior = set_records.load_set_posterior(store, card, trained.id)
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
        for name in ("row", "slot", "traces", "drive", "statistics", "offset", "log_scale", "finite"):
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
