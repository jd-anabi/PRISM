"""The readable predictive check of a set posterior (core/SBI/set_predictive.py): at a design, observations simulated
there as a calibration simulates its own, or one recorded observation; each judged against the posterior's draws given
it, each draw simulated at the observation's design, by three statistics a person can read; written as a record of kind
calibration.

WHAT THESE LOCK DOWN.
On the processor:
    * an observation and its draws drawn from one distribution are flagged at most one time in a hundred, the
      correction counting three tests a recording;
    * an exact posterior's own observation, its draws drawn given it, is flagged no more often, within three binomial
      errors, near the prior and where the observation informs the parameters;
    * an observation whose spectrum holds a peak its draws lack is flagged;
    * the observed is judged by the reference its draws are judged by: swapping it with any draw swaps their
      discrepancies and changes nothing else, bit for bit;
    * a draw or an observed statistic that is not finite is left out of the reference and the p-value and counted, and
      a constant recording reads as numbers that are not finite;
    * a draw a test loses is drawn again after the main draws, so that a test of 600 draws that lost one can flag its
      observation again; a check that loses none asks for its main draws alone and judges as it always did; a test
      still short after the rounds of drawing again is recorded, test by test, as one that cannot flag, warned of,
      and counted beside the flagged; each test's draws left out are those not finite among the draws it went
      through to read its full count, and a figure's band is read over the draws its recording's tests read, a draw
      drawn again after them read by neither, no p-value changing;
    * the tests are three a recording, 6, 12 and 96 at the three shipped designs, and fewer draws than a hundred times
      the tests are refused under the draws before anything is simulated, as are the observations, the device, the
      seed and a check given neither a design nor an observation, or both;
    * a recording's readable statistics are its own alone and in a batch, read in its own units: its spectrum's level
      moves by twice the log of a scale it is multiplied by, its histograms do not move, and a recording a simulation
      holds normalised reads as it reads recorded; a batch of two variables is read, and given a mean and a deviation,
      on each variable its rows keep, a variable they hide read by no test, each variable's traces read as a block of
      their own, with no warning;
    * the tests are three a recording and variable kept: at a design of two recordings, 12 for a posterior of two
      variables, 6 with one named alone, the draws a hundred a test; at a recorded observation of a subset, the
      observation's own variables are read and no other may be named;
    * the record at a design holds each observation's p-values by recording and statistic, its smallest corrected,
      whether it is flagged, the flagged count and the verdict, the draws left out, and the figures of the first
      observation and the most flagged; at a recorded observation it holds the observation as a parent, and an
      observation recorded otherwise than the posterior's training is refused under the observation;
    * what the observations drew again past the fine-step guard is named for what was drawn, a time scale alone or,
      for a narrowed posterior, a whole row; a narrowed posterior reads a recorded observation as an inference does,
      another digest only with the consent to, another design never.
For the typed 3D model on its master box and a set posterior of its development family cut to recordings of 1 to 2 s,
its networks fresh, with the posterior's draws standing in on the processor.
On the card: a tiny training's posterior checked at a design of a spontaneous recording and a tone, 2 observations, the
draws at their least, the references on.

Everything is written to the suites' temp store; the models are registered from their files and taken out again.
"""
import json
import math
import time
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import cli, config, experiments, registry, rng
from core.artifacts import Accept, ArtifactStore
from core.experiments import Box, Recording, read_experiment
from core.refusals import Refusal
from core.SBI import (design_draws, hybrid, set_calibration, set_inference, set_predictive, set_records,
                      set_simulation, set_training, statistic_sets)
from core.SBI.set_encoder import flags_of
from core.SBI.set_simulation import SetBatch, SetGroup
from tests._fixtures import _prior_artifact, made_up_set_batch, two_variable_set_posterior

_NAME = "HAIRBUNDLEGATINGSPRING3D"
_CPU = torch.device("cpu")
_GENERIC = (statistic_sets.choose("generic"),)
_INTERVAL = 0.001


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


def _design(experiment, *recordings):
    """A design of ``experiment``'s: its recordings ``recordings``, each its condition's name (None for a spontaneous
    one) and its length in seconds, its conditions those of the experiment's its recordings name."""
    named = {condition for condition, _length in recordings}
    kept = tuple(condition for condition in experiment.conditions if condition.name in named)
    return replace(experiment, name="design", conditions=kept,
                   recordings=tuple(Recording(condition, length) for condition, length in recordings))


def _posterior(cfg, store, experiment, name: str):
    """A set posterior of ``experiment``'s family, reading the generic set and the learned part, its networks fresh,
    written with its prior to ``store``; its training block holds the frames of a batch and of a call, and nothing
    it reads lies outside what it was trained on."""
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name=f"{name}-prior").id)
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
        estimator=estimator, theta_mean=torch.zeros(n_params, dtype=torch.float64),
        theta_std=torch.ones(n_params, dtype=torch.float64), spread=spread,
        training={"passes": 1, "stop": "max_passes", "batch_frames": 2 ** 17, "call_frames": 2 ** 19}, name=name)
    return posterior, prior


@pytest.fixture(scope="module")
def held(cfg, tmp_path_factory):
    """A set posterior of the development family cut to recordings of 1 to 2 s, and one of the whole development
    family, each with its prior, in a store of their own."""
    store = ArtifactStore(tmp_path_factory.mktemp("set-predictive"))
    experiment = _experiment()
    posterior, prior = _posterior(cfg, store, experiment, "held")
    whole = read_experiment(config.experiments_folder(_NAME) / "development.json")
    full, _full_prior = _posterior(cfg, store, whole, "full")
    return SimpleNamespace(store=store, posterior=posterior, prior=prior, experiment=experiment, full=full)


@pytest.fixture(scope="module")
def two(cfg, tmp_path_factory):
    """A set posterior of the development family of two variables, x kept in every design and p in half of them, cut
    to recordings of 1 to 2 s, reading the generic set on each variable and the between set on the pair, its networks
    fresh, written with its prior in a store of its own."""
    store = ArtifactStore(tmp_path_factory.mktemp("set-predictive-two"))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    posterior, experiment = two_variable_set_posterior(store, cfg, prior, lo=1.0, hi=2.0)
    return SimpleNamespace(store=store, posterior=posterior, prior=prior, experiment=experiment)


# ── the p-value ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _exchangeable(generator: torch.Generator, rows: int) -> torch.Tensor:
    """``rows`` rows drawn alike, each eight numbers of several kinds: normal, correlated, heavy-tailed, skewed, a
    count, a share and one constant."""
    normal = torch.randn((rows, 3), generator=generator, dtype=torch.float64)
    correlated = normal[:, :1] * 0.8 + 0.2 * torch.randn((rows, 1), generator=generator, dtype=torch.float64)
    heavy = normal[:, 1:2] / torch.sqrt(torch.rand((rows, 1), generator=generator, dtype=torch.float64) + 1e-3)
    skewed = torch.exp(normal[:, 2:3])
    count = torch.floor(4 * torch.rand((rows, 1), generator=generator, dtype=torch.float64))
    share = torch.rand((rows, 1), generator=generator, dtype=torch.float64) ** 2
    constant = torch.full((rows, 1), 0.25, dtype=torch.float64)
    return torch.cat([normal[:, :2], correlated, heavy, skewed, count, share, constant], dim=1)


def test_an_observation_exchangeable_with_its_draws_is_flagged_at_most_one_percent_of_the_time():
    """2,000 trials on the processor, each an observation and its draws exchangeable, all drawn from one distribution:
    6 tests, the three statistics of two recordings, 600 draws each, the least the correction lets reach 1 %. The share
    of trials flagged lies at most three binomial errors above 1 %."""
    generator = torch.Generator().manual_seed(11)
    trials, tests, draws = 2000, 6, 600
    assert set_predictive.count_tests(2) == tests and set_predictive.DRAWS_A_TEST * tests == draws
    flagged = 0
    for _trial in range(trials):
        p_values = []
        for _test in range(tests):
            rows = _exchangeable(generator, draws + 1)
            judged = set_predictive.judged(rows[0], rows[1:])
            assert judged.read == draws and judged.left_out == 0
            p_values.append(judged.p)
        flagged += bool(set_predictive.flagged(p_values, tests))
    share = flagged / trials
    assert share <= 0.01 + 3 * math.sqrt(0.01 * 0.99 / trials), (flagged, share)


def test_an_exact_posterior_s_own_observation_is_flagged_at_most_one_percent_of_the_time():
    """An exact posterior on the processor, which a correct one is: each truth eight parameters drawn from a normal
    prior of spread ``tau`` about 0, its observation the truth with normal noise of spread 1 added, its draws from the
    exact posterior given the observation, each with fresh noise of its own. The observation is not exchangeable with
    its draws, which are drawn given it, and its p-value is a posterior predictive one. 300 trials at each of two prior
    spreads, 0.1 (the posterior near the prior, the observation near exchangeable with its draws) and 1 (the posterior
    half as wide in variance as the prior), each 6 tests of 600 draws judged and flagged by the check's own rule: the
    share of trials flagged lies at most three binomial errors above 1 % at each."""
    trials, tests, draws, width = 300, 6, 600, 8
    generator = torch.Generator().manual_seed(17)
    for tau in (0.1, 1.0):
        shrink = tau * tau / (1 + tau * tau)
        flagged = 0
        for _trial in range(trials):
            p_values = []
            for _test in range(tests):
                truth = tau * torch.randn(width, generator=generator, dtype=torch.float64)
                observed = truth + torch.randn(width, generator=generator, dtype=torch.float64)
                drawn = observed * shrink + math.sqrt(shrink) * torch.randn((draws, width), generator=generator,
                                                                            dtype=torch.float64)
                simulated = drawn + torch.randn((draws, width), generator=generator, dtype=torch.float64)
                judged = set_predictive.judged(observed, simulated)
                assert judged.read == draws and judged.left_out == 0
                p_values.append(judged.p)
            flagged += bool(set_predictive.flagged(p_values, tests))
        share = flagged / trials
        assert share <= 0.01 + 3 * math.sqrt(0.01 * 0.99 / trials), (tau, flagged, share)


def _process(generator: torch.Generator, rows: int, frames: int) -> torch.Tensor:
    """``rows`` recordings of ``frames`` frames of a slow random process: white noise smoothed by a first-order
    filter, in nm about a level of 3."""
    noise = torch.randn((rows, frames), generator=generator, dtype=torch.float64)
    out = torch.empty_like(noise)
    out[:, 0] = noise[:, 0]
    for t in range(1, frames):
        out[:, t] = 0.9 * out[:, t - 1] + noise[:, t]
    return 3.0 + 0.5 * out


def test_an_observation_unlike_its_draws_is_flagged():
    """Two recordings of a slow random process, observed beside 600 draws of the same process: not flagged. The same
    observation with a tone of 40 Hz added to its first recording, a spectrum peak its draws lack, is flagged: its
    spectrum's p-value is the least there is, one over the draws and one, and times its 6 tests it lies under 1 %."""
    generator = torch.Generator().manual_seed(3)
    frames, draws, tests = 2000, 600, 6
    drawn = [set_predictive.readable(_process(generator, draws, frames), _INTERVAL) for _slot in range(2)]
    observed = [_process(generator, 1, frames) for _slot in range(2)]
    t = torch.arange(frames, dtype=torch.float64) * _INTERVAL
    peaked = [observed[0] + 2.0 * torch.sin(2 * math.pi * 40.0 * t), observed[1]]

    def p_values(traces):
        values = []
        for trace, theirs in zip(traces, drawn):
            mine = set_predictive.readable(trace, _INTERVAL)
            values += [set_predictive.judged(mine[kind][0], theirs[kind]).p for kind in set_predictive.STATISTICS]
        return values

    quiet = p_values(observed)
    assert not set_predictive.flagged(quiet, tests), quiet
    loud = p_values(peaked)
    assert loud[0] == 1 / (draws + 1), loud
    assert set_predictive.flagged(loud, tests) and min(loud) * tests < set_predictive.LEVEL


def test_the_observed_is_judged_by_the_same_reference_as_its_draws():
    """The reference is the mean and the spread of each number over the observed and its draws together, a number
    whose spread is 0 left out, and each recording's discrepancy the mean of its squared standardised differences:
    swapping the observed with any draw swaps their two discrepancies and changes nothing else, bit for bit, and the
    p-value counts the draws at or above the observed's."""
    generator = torch.Generator().manual_seed(7)
    rows = _exchangeable(generator, 401)
    observed, drawn = rows[0], rows[1:]
    d_observed, d_drawn = set_predictive.discrepancy(observed, drawn)
    assert isinstance(d_observed, float) and tuple(d_drawn.shape) == (400,)
    kept = rows[:, :7]
    z = (kept - kept.mean(dim=0)) / kept.std(dim=0, unbiased=False)
    expected = (z * z).mean(dim=1)
    assert d_observed == pytest.approx(float(expected[0]), rel=1e-12)
    assert torch.allclose(d_drawn, expected[1:], rtol=1e-12, atol=0)
    for j in (0, 17, 399):
        swapped = drawn.clone()
        swapped[j] = observed
        e_observed, e_drawn = set_predictive.discrepancy(drawn[j], swapped)
        assert e_observed == float(d_drawn[j]) and float(e_drawn[j]) == d_observed, j
        others = torch.arange(400) != j
        assert torch.equal(e_drawn[others], d_drawn[others]), j
    at_or_above = int((d_drawn >= d_observed).sum())
    assert set_predictive.p_value(d_observed, d_drawn) == (1 + at_or_above) / 401
    assert set_predictive.p_value(10.0, torch.tensor([10.0, 9.0, 11.0])) == 3 / 4, "a tie counts against the observed"
    assert set_predictive.flagged([0.5, 0.0016], 6) and not set_predictive.flagged([0.5, 0.0017], 6)
    assert not set_predictive.flagged([], 6)


def test_a_draw_or_a_statistic_that_is_not_finite_is_left_out_and_counted():
    """A draw whose statistic holds a number that is not finite is left out of the reference and the p-value, which
    are those of the finite draws alone, and counted; an observed statistic that is not finite is judged by no p-value.
    A constant recording, or one with a frame that is not finite, reads as numbers that are not finite."""
    generator = torch.Generator().manual_seed(9)
    rows = _exchangeable(generator, 301)
    observed, drawn = rows[0], rows[1:].clone()
    drawn[4, 2] = math.nan
    drawn[9, 0] = math.inf
    judged = set_predictive.judged(observed, drawn)
    finite = torch.ones(300, dtype=torch.bool)
    finite[[4, 9]] = False
    alone = set_predictive.judged(observed, drawn[finite])
    assert (judged.read, judged.left_out) == (298, 2) and judged.p == alone.p
    d_observed, d_drawn = set_predictive.discrepancy(observed, drawn[finite])
    assert judged.p == set_predictive.p_value(d_observed, d_drawn)
    blind = set_predictive.judged(torch.full((8,), math.nan, dtype=torch.float64), drawn)
    assert blind.p is None and blind.left_out == 2
    traces = torch.randn((3, 1500), generator=generator, dtype=torch.float64)
    traces[1] = 2.5
    traces[2, 700] = math.nan
    read = set_predictive.readable(traces, _INTERVAL)
    for kind in set_predictive.STATISTICS:
        assert bool(torch.isfinite(read[kind][0]).all()), kind
        assert not bool(torch.isfinite(read[kind][1:]).any()), kind


# ── the tests and the draws ──────────────────────────────────────────────────────────────────────────────────────────
def test_the_tests_are_three_a_recording(cfg, held, monkeypatch):
    """Each recording is judged by three statistics, so an observation by three tests a recording: 6, 12 and 96 at the
    three shipped designs of the typed model, two spontaneous recordings, the bench's four and the largest's thirty-two,
    whose least draws are 600, 1,200 and 9,600. A check of the largest at 9,599 draws is refused under the draws, and
    at 9,600 reaches the simulation."""
    folder = config.experiments_folder(_NAME)
    shipped = {name: read_experiment(folder / f"{name}.json") for name in ("spontaneous-pair", "bench", "largest")}
    counts = {name: set_predictive.count_tests(len(design.recordings)) for name, design in shipped.items()}
    assert counts == {"spontaneous-pair": 6, "bench": 12, "largest": 96}
    assert {name: set_predictive.DRAWS_A_TEST * count for name, count in counts.items()} == {
        "spontaneous-pair": 600, "bench": 1200, "largest": 9600}
    assert set_predictive.STATISTICS == ("spectrum", "amplitude", "increments")

    class Reached(Exception):
        pass

    def simulate(*_args, **_kwargs):
        raise Reached

    monkeypatch.setattr(set_calibration, "simulated_observations", simulate)
    monkeypatch.setattr(set_predictive.torch.cuda, "is_available", lambda: True)
    largest = shipped["largest"]
    with pytest.raises(Refusal) as refused:
        set_predictive.predictive_check_sets(cfg, held.full, design=largest, draws=9599, store=held.store)
    assert refused.value.field == "draws" and "9600" in str(refused.value).replace(",", ""), str(refused.value)
    with pytest.raises(Reached):
        set_predictive.predictive_check_sets(cfg, held.full, design=largest, draws=9600, store=held.store)


def test_the_tests_count_each_kept_variable(cfg, two, monkeypatch):
    """Each recording is judged on each variable its observation keeps by the three statistics: one variable's count is
    what it was, 6 for two recordings, and two variables' twice it, 12, 192 at the largest design's thirty-two. A
    posterior of two variables at a design of two spontaneous recordings takes 1,200 draws, 1,199 refused under the
    draws naming the 1,200 and three a recording and variable; with x alone named, 600, 599 refused. Each refusal comes
    before anything is simulated."""
    assert set_predictive.count_tests(2) == set_predictive.count_tests(2, 1) == 6
    assert (set_predictive.count_tests(2, 2), set_predictive.count_tests(32, 2)) == (12, 192)

    class Reached(Exception):
        pass

    def simulate(*_args, **_kwargs):
        raise Reached

    monkeypatch.setattr(set_calibration, "simulated_observations", simulate)
    monkeypatch.setattr(set_predictive.torch.cuda, "is_available", lambda: True)
    design = _design(two.experiment, (None, 1.5), (None, 1.5))
    for given, least in (({}, 1200), ({"variables": ("x",)}, 600)):
        with pytest.raises(Refusal) as refused:
            set_predictive.predictive_check_sets(cfg, two.posterior, design=design, draws=least - 1, store=two.store,
                                                 **given)
        said = str(refused.value)
        assert refused.value.field == "draws" and f"{least:,} draws or more" in said, said
        assert "three a recording and variable" in said, said
        with pytest.raises(Reached):
            set_predictive.predictive_check_sets(cfg, two.posterior, design=design, draws=least, store=two.store,
                                                 **given)


def test_fewer_draws_than_one_hundred_times_the_tests_are_refused(cfg, held, monkeypatch):
    """At a design of two recordings, 6 tests: 599 draws are refused under the draws before anything is simulated, so
    that the least p-value times the tests can always fall under 1 %; and so are a number of observations below 1 (its
    sentence naming this check's default of 100), a device that is not a card, a seed out of its range, and a check
    given neither a design nor an observation, or both."""
    design = _design(held.experiment, (None, 1.5), (None, 1.5))

    def simulate(*_args, **_kwargs):
        raise AssertionError("observations were simulated")

    monkeypatch.setattr(set_calibration, "simulated_observations", simulate)
    monkeypatch.setattr(set_predictive.torch.cuda, "is_available", lambda: True)
    before = len(held.store.list("calibration"))
    for knobs, field in ((dict(design=design, draws=599), "draws"), (dict(design=design, draws=0), "draws"),
                         (dict(design=design, observations=0), "observations"),
                         (dict(design=design, device="cpu"), "device"), (dict(design=design, seed=-1), "seed"),
                         (dict(), "design"), (dict(design=design, observation=object()), "observation")):
        with pytest.raises(Refusal) as refused:
            set_predictive.predictive_check_sets(cfg, held.posterior, store=held.store, **knobs)
        assert refused.value.field == field, (knobs, refused.value.field, str(refused.value))
        if field == "observations":
            assert "(default 100)" in str(refused.value), str(refused.value)
    assert set_predictive.OBSERVATIONS == 100
    assert len(held.store.list("calibration")) == before, "nothing was written"


# ── the readable statistics ──────────────────────────────────────────────────────────────────────────────────────────
def _mixed(generator: torch.Generator, rows: int, frames: int) -> torch.Tensor:
    t = torch.arange(frames, dtype=torch.float64) * _INTERVAL
    tone = torch.sin(2 * math.pi * 31.64 * t + torch.rand((rows, 1), generator=generator, dtype=torch.float64))
    return _process(generator, rows, frames) + 1.5 * tone


@pytest.mark.parametrize("frames", (1500, 10000))
def test_the_readable_statistics_are_the_same_alone_and_in_a_batch(frames):
    """A recording's three readable statistics are its own, whatever the recordings read beside it: five recordings
    read together give each one's statistics read alone, bit for bit, at 10,000 frames too, where torch's own transform
    on the processor gives a row alone other bits than in a batch. The spectrum holds the full-length periodogram's bins
    averaged in runs of ten, from the first above 0 to the last below the Nyquist frequency; the amplitude's histogram
    20 bins, its shares summing to 1; the increments' 16 bins at each of three lags."""
    generator = torch.Generator().manual_seed(5)
    traces = _mixed(generator, 5, frames)
    together = set_predictive.readable(traces, _INTERVAL)
    assert set(together) == set(set_predictive.STATISTICS)
    widths = set_predictive.widths(frames)
    assert widths == {"spectrum": ((frames - 1) // 2) // set_predictive.SPECTRUM_RUN,
                      "amplitude": set_predictive.AMPLITUDE_BINS,
                      "increments": len(set_predictive.LAGS) * set_predictive.INCREMENT_BINS}
    assert (set_predictive.SPECTRUM_RUN, set_predictive.AMPLITUDE_BINS, set_predictive.INCREMENT_BINS,
            set_predictive.LAGS) == (10, 20, 16, (1, 10, 100))
    for kind, values in together.items():
        assert tuple(values.shape) == (5, widths[kind]), kind
        assert bool(torch.isfinite(values).all()), kind
    assert torch.allclose(together["amplitude"].double().sum(dim=1), torch.ones(5, dtype=torch.float64), atol=1e-6)
    for i in range(5):
        alone = set_predictive.readable(traces[i:i + 1], _INTERVAL)
        for kind in set_predictive.STATISTICS:
            assert torch.equal(alone[kind][0], together[kind][i]), (i, kind)
    assert torch.equal(set_predictive.readable(traces[[3, 1]], _INTERVAL)["spectrum"], together["spectrum"][[3, 1]])


def test_the_readable_statistics_read_the_recording_in_its_units():
    """A recording is read as recorded, in its units: its spectrum is the log of its one-sided power spectral density,
    in its units squared a hertz, as an independent computation in double precision gives it; multiplied by 4 and
    moved by 3, its spectrum moves by twice the log of 4 and its two histograms, about its own level and spread, stay
    as they were. A recording a simulation holds normalised, with its offset and its log scale, reads as it reads
    recorded, bit for bit."""
    generator = torch.Generator().manual_seed(8)
    frames, run = 2000, set_predictive.SPECTRUM_RUN
    traces = _mixed(generator, 3, frames)
    read = set_predictive.readable(traces, _INTERVAL)
    x = traces.numpy()
    spectrum = np.fft.rfft(x - x.mean(axis=1, keepdims=True), axis=1)
    density = 2 * _INTERVAL * np.abs(spectrum) ** 2 / frames
    runs = ((frames - 1) // 2) // run
    expected = np.log(density[:, 1:1 + runs * run].reshape(3, runs, run).mean(axis=2))
    assert np.allclose(read["spectrum"].numpy(), expected, rtol=0, atol=1e-4)
    moved = set_predictive.readable(4.0 * traces + 3.0, _INTERVAL)
    assert torch.allclose(moved["spectrum"], read["spectrum"] + 2 * math.log(4.0), rtol=0, atol=1e-4)
    for kind in ("amplitude", "increments"):
        assert torch.allclose(moved[kind], read[kind], rtol=0, atol=2.0 / frames), kind
    as_float = traces.to(torch.float32)
    group = set_simulation.reduce_group(as_float[:, None], torch.zeros((3, 0, frames)),
                                        torch.full((3, 2, 2), math.nan, dtype=torch.float64),
                                        kept=torch.ones((3, 1), dtype=torch.bool), rows=torch.tensor([0, 1, 2]),
                                        slots=torch.zeros(3, dtype=torch.int64), frame_interval=1.0,
                                        statistics=lambda inputs: torch.zeros((3, 0)))
    designs = SimpleNamespace(frames=torch.full((3, 1), frames, dtype=torch.int64),
                              kept=torch.ones((3, 1), dtype=torch.bool))
    batch = SetBatch(groups=(group,), designs=designs, rows=3)
    (held,) = set_predictive.batch_readable(batch, _INTERVAL, slots=1, device=_CPU, batch_frames=2 * frames)
    recorded = set_predictive.readable(as_float, _INTERVAL)
    for kind in set_predictive.STATISTICS:
        assert torch.equal(held[kind], recorded[kind]), kind
    assert not torch.equal(set_predictive.readable(group.traces[:, 0], _INTERVAL)["spectrum"], recorded["spectrum"]), (
        "the normalised trace is not the recording as recorded")


def test_each_kept_variable_is_read_for_its_readable_statistics():
    """A batch of two recordings a row of two variables, x and p, held normalised as a simulation holds them, read by
    the readable statistics (``batch_readable``), recording by recording and, within each, variable by variable: with
    both kept, four readings a row, each the statistics of that variable of that recording as recorded, bit for bit,
    and each with its mean and its deviation (``_levels``); with p hidden, two readings a row, x's alone, p read by none.
    One variable reads as it always did, a reading a recording. Rows that keep other variables than each other are
    not read together, a ValueError."""
    generator = torch.Generator().manual_seed(29)
    n, frames = 3, 1500
    recorded = (torch.randn((n, 2, 2, frames), generator=generator, dtype=torch.float64) * 2.0 + 3.0).to(torch.float32)
    traces = recorded.reshape(2 * n, 2, frames)
    row, slot = torch.arange(n).repeat_interleave(2), torch.tensor([0, 1] * n)
    for kept in ((True, True), (True, False)):
        held = torch.tensor([kept] * (2 * n))
        group = set_simulation.reduce_group(traces, torch.zeros((2 * n, 0, frames)),
                                            torch.full((2 * n, 2, 2), math.nan, dtype=torch.float64), kept=held,
                                            rows=row, slots=slot, frame_interval=1.0,
                                            statistics=None, columns=statistic_sets.columns_of(_GENERIC, ("x", "p")))
        designs = SimpleNamespace(frames=torch.full((n, 2), frames, dtype=torch.int64),
                                  kept=torch.tensor([kept] * n), variables=("x", "p"))
        batch = SetBatch(groups=(group,), designs=designs, rows=n)
        read = set_predictive.batch_readable(batch, _INTERVAL, slots=2, device=_CPU, batch_frames=3 * frames)
        places = [v for v, keeps in enumerate(kept) if keeps]
        assert len(read) == 2 * len(places), kept
        mean, deviation = set_predictive._levels(SimpleNamespace(batch=batch), slots=2)
        assert tuple(mean.shape) == tuple(deviation.shape) == (n, 2 * len(places)), kept
        for recording in range(2):
            for j, v in enumerate(places):
                unit = recording * len(places) + j
                alone = set_predictive.readable(recorded[:, recording, v], _INTERVAL)
                for kind in set_predictive.STATISTICS:
                    assert torch.equal(read[unit][kind], alone[kind]), (kept, recording, v, kind)
                values = recorded[:, recording, v].to(torch.float64)
                assert torch.allclose(mean[:, unit], values.mean(dim=1), rtol=1e-5), (kept, recording, v)
                assert torch.allclose(deviation[:, unit], values.std(dim=1, correction=0), rtol=1e-4), (kept, v)
    one = set_simulation.reduce_group(traces[:, :1].clone(), torch.zeros((2 * n, 0, frames)),
                                      torch.full((2 * n, 2, 2), math.nan, dtype=torch.float64),
                                      kept=torch.ones((2 * n, 1), dtype=torch.bool), rows=row, slots=slot,
                                      frame_interval=1.0, statistics=lambda inputs: torch.zeros((2 * n, 0)))
    designs = SimpleNamespace(frames=torch.full((n, 2), frames, dtype=torch.int64),
                              kept=torch.ones((n, 1), dtype=torch.bool), variables=("x",))
    read = set_predictive.batch_readable(SetBatch(groups=(one,), designs=designs, rows=n), _INTERVAL, slots=2,
                                         device=_CPU, batch_frames=3 * frames)
    assert len(read) == 2
    for recording in range(2):
        alone = set_predictive.readable(recorded[:, recording, 0], _INTERVAL)
        assert all(torch.equal(read[recording][kind], alone[kind]) for kind in set_predictive.STATISTICS)
    mixed = SimpleNamespace(frames=torch.full((n, 2), frames, dtype=torch.int64),
                            kept=torch.tensor([[True, True], [True, False], [True, True]]), variables=("x", "p"))
    with pytest.raises(ValueError, match="keep"):
        set_predictive.batch_readable(SetBatch(groups=(group,), designs=mixed, rows=n), _INTERVAL, slots=2,
                                      device=_CPU, batch_frames=3 * frames)


def test_each_variable_is_read_from_a_trace_of_its_own_in_one_block_and_warns_of_nothing(monkeypatch):
    """A batch of two recordings a row of two variables, both kept, read by the readable statistics
    (``batch_readable``): each variable's traces are handed to the reader as one block of memory of their own, a
    recording a row, never a view that strides over the other variable, and with every warning made an error the batch
    is read (torch's sorted search warns of a value tensor that is not one block)."""
    generator = torch.Generator().manual_seed(31)
    n, frames = 3, 1500
    traces = (torch.randn((2 * n, 2, frames), generator=generator, dtype=torch.float64) * 2.0 + 3.0).to(torch.float32)
    group = set_simulation.reduce_group(traces, torch.zeros((2 * n, 0, frames)),
                                        torch.full((2 * n, 2, 2), math.nan, dtype=torch.float64),
                                        kept=torch.ones((2 * n, 2), dtype=torch.bool),
                                        rows=torch.arange(n).repeat_interleave(2), slots=torch.tensor([0, 1] * n),
                                        frame_interval=1.0, statistics=None,
                                        columns=statistic_sets.columns_of(_GENERIC, ("x", "p")))
    designs = SimpleNamespace(frames=torch.full((n, 2), frames, dtype=torch.int64),
                              kept=torch.ones((n, 2), dtype=torch.bool), variables=("x", "p"))
    handed, read = [], set_predictive._read

    def reading(z, log_scale, frame_interval):
        handed.append(z.is_contiguous())
        return read(z, log_scale, frame_interval)

    monkeypatch.setattr(set_predictive, "_read", reading)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        set_predictive.batch_readable(SetBatch(groups=(group,), designs=designs, rows=n), _INTERVAL, slots=2,
                                      device=_CPU, batch_frames=3 * frames)
    assert handed == [True] * 4


class _UnitDraws:
    """The posterior's draws standing in on the processor at a design of several variables: each draw a recording of
    a slow random process for each recording and variable its designs keep, read by the readable statistics, the
    draws' own seeds; ``made`` holds each drawer, its designs among it."""
    made = []

    def __init__(self, cfg, posterior, prior, designs, *, count, seed, device):
        kept = designs.kept[0].tolist()
        self.designs, self.count = designs, count
        self.frames = [frames for frames in designs.frames[0].tolist() for keeps in kept if keeps]
        self.generator = torch.Generator().manual_seed(seed)
        self.spent = {"flow": 0.0, "simulation": 0.0, "statistics": 0.0}
        _UnitDraws.made.append(self)

    def statistics(self, representation, count=None):
        count = self.count if count is None else int(count)
        statistics = [set_predictive.readable(_process(self.generator, count, frames), _INTERVAL)
                      for frames in self.frames]
        return set_predictive.Drawn(statistics=statistics, draws=count, redrawn=0, past=0)

    def close(self):
        pass


def test_a_check_of_two_variables_judges_each_recording_on_each_kept_variable(cfg, two, monkeypatch):
    """A posterior of two variables checked at a design of two spontaneous recordings of 1.5 s, three observations made
    up as a simulation reduces its own: with x alone named, its draws are simulated at the design's rows keeping x and
    hiding p, and each observation is judged by 6 tests, x's three statistics of each recording; with none named, by
    12, each recording's x and then its p. The record's configuration holds the variables read, and its results name
    them, the p-values laid out recording by recording, each recording's variables in turn."""
    design = _design(two.experiment, (None, 1.5), (None, 1.5))

    def simulate(c, posterior, prior, designs, *, count, name, seed, device):
        draws = set_calibration.row_draws(c, posterior, prior)
        rows = set_calibration.drawn_truths(draws, designs, set_calibration.check_generator(name, seed), count=count,
                                            name=name, seed=seed, device=_CPU)
        batch = made_up_set_batch(posterior, rows.designs, torch.Generator().manual_seed(seed))
        return set_calibration.Simulated(rows=rows, physical=set_calibration.physical_of(c, rows), batch=batch,
                                         tags=design_draws.tag_features(rows.designs, posterior.family),
                                         readable=set_calibration.readable_rows(batch), redrawn=draws.redrawn)

    monkeypatch.setattr(set_calibration, "simulated_observations", simulate)
    monkeypatch.setattr(set_predictive.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_predictive, "Draws", _UnitDraws)
    for given, kept, read in (({"variables": ("x",)}, [True, False], ["x"]), ({}, [True, True], ["x", "p"])):
        _UnitDraws.made.clear()
        loaded = set_predictive.predictive_check_sets(cfg, two.posterior, design=design, observations=3,
                                                      references=False, seed=5, store=two.store, **given)
        (made,) = _UnitDraws.made
        assert made.designs.kept.tolist() == [kept] and made.count == 100 * 3 * 2 * len(read), given
        results = loaded.results
        assert results["tests"] == 3 * 2 * len(read) and results["variables"] == read, given
        assert loaded.manifest.config["variables"] == read, given
        for entry in results["per_observation"]:
            assert len(entry["p_values"]) == 2 * len(read) and all(len(one) == 3 for one in entry["p_values"])
        json.dumps(results, allow_nan=False)


def test_a_check_at_an_observation_of_a_subset_reads_its_own_variables(cfg, two, monkeypatch, tmp_path):
    """A recorded observation of a posterior of two variables recording x alone, two recordings, one spontaneous and one
    a tone, written by an inference: its check reads x alone, its own variable, as the inference read it, its draws
    simulated at its design's rows keeping x and hiding p, 6 tests of 600 draws, and nothing is simulated before any
    refusal. Naming variables beside a recorded observation is refused under the variables, before anything is drawn:
    an observation's variables are its own."""
    t = np.arange(1500) * _INTERVAL
    noise = np.random.default_rng(4)
    paths = []
    for name, tone in (("a", False), ("b", True)):
        trace = 3.0 + noise.normal(0.0, 0.5, 1500) + (2.0 * np.sin(2 * np.pi * 31.64 * t) if tone else 0.0)
        paths.append(tmp_path / f"{name}.npy")
        np.save(paths[-1], trace)
    given = [set_inference.GivenRecording(str(paths[0]), None, _INTERVAL),
             set_inference.GivenRecording(str(paths[1]), "tone", _INTERVAL)]
    inference = set_inference.infer_sets(cfg, two.posterior, two.experiment, given, variables=("x",), n_samples=4,
                                         store=two.store)
    observation = set_inference.load_set_observation(two.store, cfg, inference.manifest.parents["observation"])
    assert tuple(observation.variables) == ("x",)
    _UnitDraws.made.clear()
    monkeypatch.setattr(set_predictive.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_predictive, "Draws", _UnitDraws)
    for variables in (("x",), ("x", "p")):
        with pytest.raises(Refusal) as refused:
            set_predictive.predictive_check_sets(cfg, two.posterior, observation=observation, variables=variables,
                                                 seed=2, store=two.store)
        assert refused.value.field == "variables", (variables, refused.value.field, str(refused.value))
    assert _UnitDraws.made == []
    loaded = set_predictive.predictive_check_sets(cfg, two.posterior, observation=observation, seed=2,
                                                  store=two.store)
    (made,) = _UnitDraws.made
    assert made.designs.kept.tolist() == [[True, False]] and made.count == 600 and made.frames == [1500, 1500]
    results = loaded.results
    assert results["tests"] == 6 and results["variables"] == ["x"] and loaded.manifest.config["variables"] == ["x"]
    (entry,) = results["per_observation"]
    assert len(entry["p_values"]) == 2 and entry["observation"] == 1


# ── a whole check on the processor ───────────────────────────────────────────────────────────────────────────────────
class _Draws:
    """The posterior's draws standing in on the processor: each draw of each recording a recording of a slow random
    process read by the readable statistics; the draws' own seeds. ``lose`` says which calls lose a draw of the first
    recording, not finite: ``"first"``, an observation's main draws alone (the second draw); ``"always"``, every call,
    the draws drawn again among them; ``"never"``. ``asked`` holds the draws each call was asked for."""
    made = []
    lose = "first"

    def __init__(self, cfg, posterior, prior, designs, *, count, seed, device):
        self.count, self.frames = count, designs.frames[0].tolist()
        self.generator = torch.Generator().manual_seed(seed)
        self.lose = _Draws.lose
        _Draws.made.append(self)
        self.closed = False
        self.asked = []
        self.spent = {"flow": 0.0, "simulation": 0.0, "statistics": 0.0}

    def statistics(self, representation, count=None):
        assert tuple(representation.shape)[0] == 1
        count = self.count if count is None else int(count)
        self.asked.append(count)
        lost = self.lose == "always" or (self.lose == "first" and count == self.count)
        statistics = []
        for slot, frames in enumerate(self.frames):
            traces = _process(self.generator, count, frames)
            if slot == 0 and lost:
                traces[min(1, count - 1), 10] = math.nan
            statistics.append(set_predictive.readable(traces, _INTERVAL))
        return set_predictive.Drawn(statistics=statistics, draws=count, redrawn=0, past=0)

    def close(self):
        self.closed = True


def _peaked(frames: int = 2000) -> list:
    """An observation of two recordings of a slow random process, a tone of 40 Hz added to the first, read by the
    readable statistics: a spectrum peak no draw of the stand-in holds."""
    generator = torch.Generator().manual_seed(3)
    traces = [_process(generator, 1, frames) for _slot in range(2)]
    t = torch.arange(frames, dtype=torch.float64) * _INTERVAL
    traces[0] = traces[0] + 2.0 * torch.sin(2 * math.pi * 40.0 * t)
    return [{kind: values[0] for kind, values in set_predictive.readable(trace, _INTERVAL).items()}
            for trace in traces]


def _drawer(lose: str, monkeypatch, frames: int = 2000) -> _Draws:
    monkeypatch.setattr(_Draws, "lose", lose)
    designs = SimpleNamespace(frames=torch.tensor([[frames, frames]]))
    return _Draws(None, None, None, designs, count=600, seed=4, device=_CPU)


def test_a_lost_draw_is_drawn_again_so_its_test_can_flag(monkeypatch):
    """An observation of two recordings judged by 6 tests of 600 draws, its first recording holding a peak its draws
    lack. Its second draw of the first recording is lost, not finite: on 599 draws its least p-value, one over 600,
    times 6 tests is 1 %, not under it, and it could never be flagged. The lost draw is drawn again, after the main
    draws, by the same drawer: the first recording's three tests read 600 draws, the spectrum's p-value is one over 601,
    and the observation is flagged. The record holds the draws each test read and left out, whether each can still
    flag, and the draws drawn again."""
    drawer = _drawer("first", monkeypatch)
    entry = set_predictive._Judging(drawer, 6).one(1, _peaked(), torch.zeros((1, 3)))
    assert drawer.asked == [600, 1], "the main draws, then the one lost drawn again"
    assert entry["read"] == [[600, 600, 600], [600, 600, 600]]
    assert entry["left_out"] == [[1, 1, 1], [0, 0, 0]]
    assert entry["reachable"] == [[True, True, True], [True, True, True]]
    assert entry["p_values"][0][0] == 1 / 601 and entry["flagged"]
    assert (entry["draws"], entry["drawn_again"]) == (601, 1)


def test_a_check_that_loses_no_draw_judges_as_it_did(monkeypatch):
    """With no draw lost, the drawer is asked once for its draws and nothing is drawn again: each test reads all 600
    and is judged as it always was, by every draw (``judged`` given no count), bit for bit."""
    drawer = _drawer("never", monkeypatch)
    kept = []
    statistics = drawer.statistics

    def held(representation, count=None):
        drawn = statistics(representation, count)
        kept.append(drawn)
        return drawn

    drawer.statistics = held
    observed = _peaked()
    entry = set_predictive._Judging(drawer, 6).one(1, observed, torch.zeros((1, 3)))
    assert drawer.asked == [600]
    (drawn,) = kept
    for slot, (mine, theirs) in enumerate(zip(observed, drawn.statistics)):
        for k, kind in enumerate(set_predictive.STATISTICS):
            alone = set_predictive.judged(mine[kind], theirs[kind])
            assert entry["p_values"][slot][k] == alone.p and entry["left_out"][slot][k] == alone.left_out == 0
            assert entry["read"][slot][k] == alone.read == 600
    assert (entry["draws"], entry["drawn_again"], entry["flagged"]) == (600, 0, True)


class _LosesLate(_Draws):
    """The draws standing in, as ``_Draws`` with ``lose`` ``"first"``, but for the draws drawn again after the main
    draws: their second recording's are not finite, every number of them."""

    def statistics(self, representation, count=None):
        drawn = super().statistics(representation, count)
        if count is not None:
            for kind in set_predictive.STATISTICS:
                drawn.statistics[1][kind][:] = math.nan
        return drawn


def _kept(drawer):
    """Each call's draws ``drawer`` makes, kept as it makes them."""
    kept = []
    statistics = drawer.statistics

    def held(representation, count=None):
        drawn = statistics(representation, count)
        kept.append(drawn)
        return drawn

    drawer.statistics = held
    return kept


def _first_finite(rows: torch.Tensor, count: int) -> torch.Tensor:
    return rows[torch.isfinite(rows).all(dim=1)][:count]


def test_the_figures_band_reads_the_draws_a_test_read(monkeypatch):
    """An observation whose first recording loses a draw of its main 600, drawn again after them, so that its second
    recording holds 601 finite draws, of which each of its tests reads the first 600. The band a figure shows of each
    recording, its 5, 50 and 95 % quantiles of each number, is read over the draws that recording's tests read: the
    first 600 finite draws, in the order drawn, not the 601. No p-value changes."""
    drawer = _drawer("first", monkeypatch)
    kept = _kept(drawer)
    observed = _peaked()
    judging = set_predictive._Judging(drawer, 6)
    entry = judging.one(1, observed, torch.zeros((1, 3)))
    assert drawer.asked == [600, 1] and entry["read"] == [[600] * 3] * 2
    differs = False
    for slot in range(2):
        for k, kind in enumerate(set_predictive.STATISTICS):
            rows = torch.cat([drawn.statistics[slot][kind] for drawn in kept])
            assert rows.shape[0] == 601
            read = _first_finite(rows, 600)
            q = torch.tensor(set_predictive._BAND, dtype=rows.dtype)
            band = judging.shown[1]["band"][slot][kind]
            assert torch.equal(band, torch.quantile(read, q, dim=0).to(torch.float32)), (slot, kind)
            every = torch.quantile(_first_finite(rows, 601), q, dim=0).to(torch.float32)
            differs = differs or (slot == 1 and not torch.equal(band, every))
            assert entry["p_values"][slot][k] == set_predictive.judged(observed[slot][kind], read).p, (slot, kind)
    assert differs, "the second recording's band over all 601 draws would be another"


def test_left_out_counts_the_draws_a_test_read(monkeypatch):
    """A test reading the first ``count`` finite draws counts as left out the draws that are not finite among those it
    went through to find them, not one drawn after them. Alone: of ten draws, the third and the ninth not finite, a
    test of five reads the first, second, fourth, fifth and sixth and leaves out one; of eight, nine or none given,
    all eight finite and both. In a check: the first recording loses a draw of its main 600 and a draw is drawn again,
    which the second recording does not read and loses: its tests left out none. No p-value changes."""
    generator = torch.Generator().manual_seed(9)
    rows = _exchangeable(generator, 11)
    observed, drawn = rows[0], rows[1:].clone()
    drawn[2, 0] = math.nan
    drawn[8, 1] = math.inf
    finite = torch.isfinite(drawn).all(dim=1)
    for most, read, left_out in ((5, 5, 1), (9, 8, 2), (None, 8, 2), (8, 8, 2), (6, 6, 1), (7, 7, 1)):
        judged = set_predictive.judged(observed, drawn, most=most)
        assert (judged.read, judged.left_out) == (read, left_out), (most, judged)
        alone = set_predictive.judged(observed, drawn[finite][:read])
        assert judged.p == alone.p, most
    monkeypatch.setattr(_Draws, "lose", "first")
    designs = SimpleNamespace(frames=torch.tensor([[2000, 2000]]))
    drawer = _LosesLate(None, None, None, designs, count=600, seed=4, device=_CPU)
    kept = _kept(drawer)
    observed = _peaked()
    entry = set_predictive._Judging(drawer, 6).one(1, observed, torch.zeros((1, 3)))
    assert drawer.asked == [600, 1]
    assert entry["read"] == [[600] * 3] * 2 and entry["left_out"] == [[1, 1, 1], [0, 0, 0]], entry["left_out"]
    for slot in range(2):
        for k, kind in enumerate(set_predictive.STATISTICS):
            every = torch.cat([drawn.statistics[slot][kind] for drawn in kept])
            assert entry["p_values"][slot][k] == set_predictive.judged(observed[slot][kind],
                                                                       _first_finite(every, 600)).p, (slot, kind)


def test_a_test_still_short_after_the_rounds_is_recorded_and_warned(cfg, held, monkeypatch, caplog):
    """A draw of the first recording lost in every call, the draws drawn again among them: after ``TOP_UP_ROUNDS``
    rounds of drawing again its three tests still read 599 draws and cannot flag. Each observation's record says so,
    test by test, with the draws drawn again; a warning names the observation, the recording and the test; and the
    results count the observations holding a test that cannot flag beside those flagged."""
    assert set_predictive.TOP_UP_ROUNDS == 5
    drawer = _drawer("always", monkeypatch)
    with caplog.at_level("WARNING", logger="core.SBI.set_predictive"):
        entry = set_predictive._Judging(drawer, 6).one(1, _peaked(), torch.zeros((1, 3)))
    assert drawer.asked == [600] + [1] * set_predictive.TOP_UP_ROUNDS
    assert entry["read"] == [[599, 599, 599], [600, 600, 600]]
    assert entry["reachable"] == [[False, False, False], [True, True, True]]
    assert entry["drawn_again"] == set_predictive.TOP_UP_ROUNDS and not entry["flagged"]
    warned = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert len(warned) == 3 and all("observation 1" in said and "recording 1" in said for said in warned), warned
    assert [kind for kind in set_predictive.STATISTICS if any(kind in said for said in warned)] == list(
        set_predictive.STATISTICS)
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    simulated = _simulated(cfg, held, design)
    monkeypatch.setattr(set_calibration, "simulated_observations", lambda *args, **kwargs: simulated)
    monkeypatch.setattr(set_predictive.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_predictive, "Draws", _Draws)
    loaded = set_predictive.predictive_check_sets(cfg, held.posterior, design=design, observations=3,
                                                  references=False, seed=5, store=held.store)
    results = loaded.results
    assert (results["observations"]["read"], results["unreachable"], results["flagged"]) == (2, 2, 0)


def _simulated(cfg, held, design):
    """Three observations at ``design`` (two spontaneous recordings of 1.5 s), their truths the trainer's rows at seed 5
    and their recordings a slow random process, normalised as a simulation holds them, finite but for the second
    row's."""
    posterior = held.posterior
    designs = set_calibration.design_of(cfg, posterior, design)
    draws = set_calibration.row_draws(cfg, posterior, held.prior)
    rows = set_calibration.drawn_truths(draws, designs, set_calibration.check_generator("predictive", 5), count=3,
                                        name="predictive", seed=5, device=_CPU)
    generator = torch.Generator().manual_seed(6)
    raw = _process(generator, 6, 1500)
    raw[2:4] = math.nan
    traces, offset, log_scale = set_simulation.normalised(raw)
    row = torch.tensor([0, 0, 1, 1, 2, 2])
    finite = row != 1
    width = sum(len(one.columns) for one in posterior.sets)
    statistics = torch.randn((6, width), generator=generator)
    statistics[~finite] = math.nan
    group = SetGroup(frames=1500, row=row, slot=torch.tensor([0, 1, 0, 1, 0, 1]), traces=traces[:, None],
                     drive=torch.zeros((6, 1, 1500)), statistics=statistics, offset=offset[:, None],
                     log_scale=log_scale[:, None], kept=torch.ones((6, 1), dtype=torch.bool), finite=finite)
    batch = SetBatch(groups=(group,), designs=rows.designs, rows=3)
    return set_calibration.Simulated(rows=rows, physical=set_calibration.physical_of(cfg, rows), batch=batch,
                                     tags=design_draws.tag_features(rows.designs, posterior.family),
                                     readable=set_calibration.readable_rows(batch), redrawn=0)


def test_the_record_at_a_design_holds_each_observations_p_values_and_the_verdict(cfg, held, monkeypatch):
    """Three observations at a design of two spontaneous recordings, the second none of whose recordings is finite: it
    is left out and counted. The record, of kind calibration, its parents the posterior and its prior, holds its
    results alone: the predictive check on sets of recordings it is, the design by its name and its file's digest,
    the seed, the draws and the tests; for each observation read, its p-values by recording and statistic, the draws
    each left out, its smallest p-value and that times its tests, and whether it is flagged; the flagged count and
    whether the design passes, at most 4 in 100 flagged; and the figures of the first observation and the most
    flagged, one a statistic, PNG files of the record."""
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    simulated = _simulated(cfg, held, design)
    asked = []

    def simulate(c, posterior, prior, designs, *, count, name, seed, device):
        asked.append((prior.id, count, name, seed, str(device)))
        return simulated

    _Draws.made.clear()
    monkeypatch.setattr(set_calibration, "simulated_observations", simulate)
    monkeypatch.setattr(set_predictive.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_predictive, "Draws", _Draws)
    loaded = set_predictive.predictive_check_sets(cfg, held.posterior, design=design, observations=3,
                                                  references=False, seed=5, store=held.store, name="ppc")
    assert asked == [(held.prior.id, 3, "predictive", 5, "cuda")]
    (made,) = _Draws.made
    assert made.count == 600 and made.closed
    assert made.asked == [600, 1, 600, 1], "each observation's main draws, then the one it lost drawn again"
    manifest = loaded.manifest
    assert manifest.kind == "calibration" and manifest.name == "ppc"
    assert manifest.parents == {"posterior": held.posterior.id, "prior": held.prior.id}
    assert set(manifest.body) == {"results"}
    assert (manifest.config["observations"], manifest.config["draws"], manifest.config["seed"]) == (3, 600, 5)
    results = loaded.results
    assert json.loads((loaded.path / "results.json").read_text(encoding="utf-8")) == results
    held_design = {"name": "design", "sha256": set_calibration.design_digest(design),
                   "text": experiments.experiment_text(design)}
    assert (results["mode"], results["check"], results["design"], results["observation"], results["seed"]) == (
        "sets", "predictive", held_design, None, 5)
    assert (results["draws"], results["tests"], results["level"]) == (600, 6, 0.01)
    assert results["statistics"]["names"] == list(set_predictive.STATISTICS)
    assert results["observations"] == {"simulated": 3, "read": 2, "left_out": 1, "time_scales_redrawn": 0}
    entries = results["per_observation"]
    assert [entry["observation"] for entry in entries] == [1, 3]
    for entry in entries:
        assert len(entry["p_values"]) == 2 and all(len(one) == 3 for one in entry["p_values"])
        values = [p for one in entry["p_values"] for p in one]
        assert all(1 / 601 <= p <= 1 for p in values), values
        assert entry["left_out"] == [[1, 1, 1], [0, 0, 0]], "the draw not finite is left out of its recording's tests"
        assert entry["read"] == [[600] * 3] * 2, "and drawn again, so that each test reads its full count"
        assert entry["reachable"] == [[True] * 3] * 2
        assert entry["smallest"] == min(values) and entry["corrected"] == pytest.approx(min(values) * 6)
        assert entry["flagged"] == (entry["corrected"] < 0.01)
        assert (entry["draws"], entry["redrawn"], entry["past_the_guard"], entry["drawn_again"]) == (601, 0, 0, 1)
    flagged = sum(entry["flagged"] for entry in entries)
    assert results["flagged"] == flagged and results["passes"] == (flagged <= 0.04 * 2)
    assert results["unreachable"] == 0
    assert results["references"] is None
    first, most = results["figures"]["first"], results["figures"]["most_flagged"]
    assert first == 1 and most == min(entries, key=lambda entry: entry["corrected"])["observation"]
    figures = manifest.figures
    assert len(figures) == (3 if first == most else 6), figures
    assert all((loaded.path / figure).is_file() and figure.endswith(".png") for figure in figures)
    json.dumps(results, allow_nan=False)


def test_a_check_at_a_recorded_observation_holds_it_as_a_parent(cfg, held, monkeypatch, tmp_path):
    """A recorded observation of two recordings, one spontaneous and one a tone, written by an inference: its check
    judges it alone, by 6 tests of 600 draws simulated at its own design, and records it as a parent; there is no
    verdict of a design. An observation recorded otherwise than the posterior's training, here on another channel's
    scale, is refused under the observation before anything is drawn."""
    t = np.arange(1500) * _INTERVAL
    noise = np.random.default_rng(4)
    paths = []
    for name, tone in (("a", False), ("b", True)):
        trace = 3.0 + noise.normal(0.0, 0.5, 1500) + (2.0 * np.sin(2 * np.pi * 31.64 * t) if tone else 0.0)
        paths.append(tmp_path / f"{name}.npy")
        np.save(paths[-1], trace)
    given = [set_inference.GivenRecording(str(paths[0]), None, _INTERVAL),
             set_inference.GivenRecording(str(paths[1]), "tone", _INTERVAL)]
    inference = set_inference.infer_sets(cfg, held.posterior, held.experiment, given, n_samples=4, store=held.store)
    observation = set_inference.load_set_observation(held.store, cfg, inference.manifest.parents["observation"])
    _Draws.made.clear()
    monkeypatch.setattr(set_predictive.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_predictive, "Draws", _Draws)
    loaded = set_predictive.predictive_check_sets(cfg, held.posterior, observation=observation, seed=2,
                                                  store=held.store)
    (made,) = _Draws.made
    assert made.count == 600 and made.frames == [1500, 1500]
    assert loaded.manifest.parents == {"posterior": held.posterior.id, "prior": held.prior.id,
                                       "observation": observation.id}
    results = loaded.results
    assert results["design"] is None and results["observation"] == observation.id and results["passes"] is None
    assert results["observations"] == {"recorded": 1, "read": 1, "left_out": 0}
    (entry,) = results["per_observation"]
    assert len(entry["p_values"]) == 2 and entry["observation"] == 1
    assert results["flagged"] == int(entry["flagged"])
    other = replace(observation, channels=tuple(replace(channel, scale=None) for channel in observation.channels))
    with pytest.raises(Refusal) as refused:
        set_predictive.predictive_check_sets(cfg, held.posterior, observation=other, seed=2, store=held.store)
    assert refused.value.field == "observation", (refused.value.field, str(refused.value))


def _narrowed_alike(posterior, design, digest: str):
    """``posterior`` read as a narrowed one whose round was trained at ``design`` (a region's design: each recording's
    condition record and frames) around the observation of ``digest``, nothing else of the region read where it stands
    in."""
    region = SimpleNamespace(design=tuple(design), observation_digest=digest)
    return replace(posterior, region=region, accepted=["truncated"])


@pytest.mark.parametrize("narrowed", [False, True], ids=["amortized", "narrowed"])
def test_what_the_observations_drew_again_is_named_for_what_was_drawn(cfg, held, monkeypatch, narrowed):
    """At a design, the observations' truths drawn again past the fine-step guard are counted under the name of what was
    drawn: a time scale alone for an amortized posterior (``time_scales_redrawn``), a whole row inside the region for a
    narrowed one (``rows_redrawn``), whose record holds the consent it was read under."""
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    simulated = replace(_simulated(cfg, held, design), redrawn=4)
    posterior = held.posterior
    if narrowed:
        posterior = _narrowed_alike(posterior, [{"condition": None, "frames": 1500}] * 2, "0" * 16)
    monkeypatch.setattr(set_calibration, "simulated_observations", lambda *args, **kwargs: simulated)
    monkeypatch.setattr(set_predictive.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_predictive, "Draws", _Draws)
    results = set_predictive.predictive_check_sets(cfg, posterior, design=design, observations=3, references=False,
                                                   seed=5, store=held.store).results
    key = "rows_redrawn" if narrowed else "time_scales_redrawn"
    assert results["observations"] == {"simulated": 3, "read": 2, "left_out": 1, key: 4}, results["observations"]
    assert results.get("accepted") == (["truncated"] if narrowed else None)


def test_a_narrowed_posterior_reads_a_recorded_observation_as_an_inference_does(cfg, held, monkeypatch, tmp_path,
                                                                                caplog):
    """A narrowed posterior checked on a recorded observation reads it as an inference from sets of recordings reads
    recordings: the observation its region was drawn around is checked, its consent recorded; one of another digest is
    refused under the consent to read another observation before anything is drawn, and with that consent checked,
    warned about and the consent recorded after its own; and one of another design than its round's is refused under
    the observation whatever is given, before anything is drawn."""
    t = np.arange(1500) * _INTERVAL
    noise = np.random.default_rng(7)
    given = []
    for name, condition in (("quiet", None), ("tone", "tone")):
        trace = 3.0 + noise.normal(0.0, 0.5, 1500)
        if condition is not None:
            trace = trace + 2.0 * np.sin(2 * np.pi * 31.64 * t)
        np.save(tmp_path / f"{name}.npy", trace)
        given.append(set_inference.GivenRecording(str(tmp_path / f"{name}.npy"), condition, _INTERVAL))
    inference = set_inference.infer_sets(cfg, held.posterior, held.experiment, given, n_samples=4, store=held.store)
    observation = set_inference.load_set_observation(held.store, cfg, inference.manifest.parents["observation"])
    slots = set_inference.slots_of(observation.recordings)
    monkeypatch.setattr(set_predictive.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_predictive, "Draws", _Draws)
    _Draws.made.clear()
    own = _narrowed_alike(held.posterior, slots, observation.digest)
    loaded = set_predictive.predictive_check_sets(cfg, own, observation=observation, seed=2, store=held.store)
    assert loaded.results["accepted"] == ["truncated"] and loaded.results["observation"] == observation.id
    assert loaded.manifest.parents["observation"] == observation.id
    assert len(_Draws.made) == 1
    other = _narrowed_alike(held.posterior, slots, "f" * 16)
    before = len(held.store.list("calibration"))
    with pytest.raises(Refusal) as refused:
        set_predictive.predictive_check_sets(cfg, other, observation=observation, seed=2, store=held.store)
    assert refused.value.field == "accept_other_observation", (refused.value.field, str(refused.value))
    assert len(_Draws.made) == 1 and len(held.store.list("calibration")) == before
    caplog.set_level("WARNING", logger="core")
    loaded = set_predictive.predictive_check_sets(cfg, other, observation=observation, seed=2, store=held.store,
                                                  accept=Accept(other_observation=True))
    assert loaded.results["accepted"] == ["truncated", "other_observation"]
    assert any("f" * 16 in record.getMessage() and observation.digest in record.getMessage()
               for record in caplog.records if record.levelname == "WARNING"), caplog.text
    elsewhere = _narrowed_alike(held.posterior, [dict(slots[0], frames=1000), slots[1]], observation.digest)
    for accept in (None, Accept(other_observation=True)):
        with pytest.raises(Refusal) as refused:
            set_predictive.predictive_check_sets(cfg, elsewhere, observation=observation, seed=2, store=held.store,
                                                 accept=accept)
        assert refused.value.field == "observation" and "Recording 1" in str(refused.value), str(refused.value)
    assert len(_Draws.made) == 2


def test_the_checks_draw_from_seeds_of_their_own():
    """The predictive check's observations, its posterior draws and its references each draw from a check's seed of
    their own, none of them the calibration's or another's."""
    names = ("calibration", set_calibration.DRAWS, set_predictive.CHECK, set_predictive.DRAWS,
             set_predictive.REFERENCES)
    assert (set_predictive.CHECK, set_predictive.DRAWS, set_predictive.REFERENCES) == (
        "predictive", "predictive draws", "predictive references")
    for seed in (0, 1, 2 ** 31 - 1):
        seeds = {set_calibration.check_seed(name, seed) for name in names}
        assert len(seeds) == len(names) and len({value % 2 ** 32 for value in seeds}) == len(names), seed


# ── on the card ──────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_a_tiny_predictive_check_runs_on_the_card(cfg, store):
    """A tiny training of the development family cut to recordings of 1 to 2 s (a pass of 64 rows, a validation of 32,
    two passes), its posterior read back on the card and checked at a design of a spontaneous recording of 1.5 s and a
    tone of 2 s: 2 observations, 600 draws each, the least for 6 tests, and the references on: white noise and a pure
    tone at the observations' recordings' level and spread, and each parameter in turn past its box. Every p-value lies
    from one over the draws and one to 1, each reference's flagged share from 0 to 1, and the figures are written."""
    experiment = _experiment(noise=0.5)
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    trained = set_training.train_sets(cfg, prior, experiment, seed=11, pass_rows=64, validation_rows=32, max_passes=2,
                                      batch_frames=2 ** 17, call_frames=2 ** 19, store=store)
    card = _config("cuda")
    posterior = set_records.load_set_posterior(store, card, trained.id)
    design = _design(experiment, (None, 1.5), ("tone", 2.0))
    began = time.monotonic()
    check = set_predictive.predictive_check_sets(card, posterior, design=design, observations=2, seed=3, store=store)
    seconds = time.monotonic() - began
    results = check.results
    assert check.manifest.parents == {"posterior": posterior.id, "prior": prior.id}
    assert (results["draws"], results["tests"], results["seed"]) == (600, 6, 3)
    read = results["observations"]["read"]
    assert read + results["observations"]["left_out"] == 2 and read >= 1
    for entry in results["per_observation"]:
        for p in (p for one in entry["p_values"] for p in one if p is not None):
            assert 1 / 601 <= p <= 1, entry
    references = results["references"]
    assert set(references) == {"white_noise", "pure_tone", "outside_the_box"}
    assert references["pure_tone"]["frequency"] == 31.64
    assert references["outside_the_box"]["observations"] == len(cfg.params_dict) + len(cfg.rescale_params)
    for reference in references.values():
        assert reference["share"] is None or 0.0 <= reference["share"] <= 1.0, reference
        assert 0 <= reference["unreachable"] <= reference["read"], reference
    assert 0 <= results["unreachable"] <= read
    for entry in results["per_observation"]:
        assert entry["draws"] >= 600 - entry["past_the_guard"] and entry["drawn_again"] >= 0, entry
    assert check.manifest.figures and all((check.path / figure).is_file() for figure in check.manifest.figures)
    assert seconds < 600, seconds
