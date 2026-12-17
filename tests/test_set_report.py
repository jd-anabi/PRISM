"""The identifiability report of a set posterior (core/SBI/set_report.py): the posterior read at each design named with
each subset of its variables its training drew, as a calibration reads it, each parameter's narrowing and coverage,
the principal directions against the prior's spread, the log ratio of posterior to prior at the truths and how often
the training drew such a design; and, given a threshold, which variable is needed for which parameter, confirmed or
not by a posterior trained without it. Written as a record of kind diagnostic.

WHAT THESE LOCK DOWN.
On the processor, for the typed 3D model on its master box, a set posterior of the shipped development family of two
variables (x kept in every design, p in half of them) and one of the development family of x alone, both from one
prior, their networks fresh, the simulation standing in (each observation's truths the calibration's own draws and its
recordings made up as the set simulation call reduces its own):
    * a variable is claimed needed for a parameter only when some pair of a design and a subset holding it reaches the
      threshold and no readable pair lacking it does, over every design; a variable no readable pair leaves out cannot
      be judged, and is listed so, never claimed;
    * a claim is confirmed when the confirming posterior stays above the threshold at every design, not confirmed when
      it reaches it at any, and unconfirmed with no confirming posterior or where a design it could not read leaves
      the question open;
    * the log ratio is the mean of the finite differences with its standard error, those not finite left out and
      counted; the prior's density at a truth is the latent prior's less the log of the share of it inside the
      fine-step guard at the design's longest recording, the set trainer's own share;
    * the share of designs drawn counts those of the same variables and the same number of recordings in all, over
      100,000 designs of the posterior's family from the report's own generator;
    * the principal directions are read from the posterior's draws' own covariance in log coordinates, against numpy's
      covariance of the same draws mapped by hand;
    * every subset the training drew is read, at the calibration's own seed and sizes, so that each parameter's
      narrowing and coverage are a calibration's at the same seed, bit for bit; a subset it never drew is listed as
      not readable, and nothing is simulated for it;
    * a threshold outside (0, 1] is refused under the threshold, and so is a confirming posterior with no threshold; a
      confirming posterior of another prior, of an experiment that is not the posterior's with exactly one variable
      taken out, a second for one variable, or one whose design of a name holds other recordings, is refused under its
      key, and a bench design under the design, each before anything is simulated;
    * the record is a diagnostic of the sets of recordings, naming its posterior, its prior and each confirming
      posterior, which the store then keeps from being deleted under it, with the report's limits written into it.
On the card: a tiny report of the posterior of two variables at the spontaneous pair, confirmed by the posterior of x
alone.

Everything is written to a store of the module's own; the models are registered from their files and taken out again.
"""
import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import cli, config, experiments, registry, rng
from core.artifacts import ArtifactStore, earlier
from core.artifacts.store import StoreError, kind_of_parent_key
from core.experiments import Recording, read_experiment
from core.refusals import Refusal
from core.SBI import (design_draws, identifiability, reparam, set_calibration, set_pass_rule, set_records, set_report,
                      set_training)
from core.SBI.design_draws import Designs
from tests._fixtures import _prior_artifact, made_up_set_batch, two_variable_set_posterior

_NAME = "HAIRBUNDLEGATINGSPRING3D"
_CPU = torch.device("cpu")
#: The sizes the processor's reports read at: three observations of forty draws each, from seed 5.
_SMALL = {"observations": 3, "n_samples": 40, "seed": 5}
#: Pairs of a design and a subset of x and p, each parameter's narrowing there, or None where it cannot be read.
PAIRS = {("bench", ("x", "p")): {"k": 0.3, "tau": 0.9}, ("bench", ("x",)): {"k": 0.6, "tau": 0.95},
         ("largest", ("x", "p")): {"k": 0.45, "tau": 0.8}, ("largest", ("x",)): {"k": 0.55, "tau": 0.7},
         ("bench", ("p",)): None, ("largest", ("p",)): None}


# ── the model, its box and the posteriors ────────────────────────────────────────────────────────────────────────────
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


def _one_variable(store, cfg, prior, *, name: str):
    """A set posterior of the shipped development family of x alone, reading the generic set without the learned part,
    its networks fresh, written with ``prior`` to ``store`` under ``name``."""
    experiment = read_experiment(config.experiments_folder(_NAME) / "development.json")
    chosen = set_training.chosen_sets(None, variables=1)
    columns = set_training.columns_read(experiment, chosen)
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    n_params = len(cfg.params_dict) + len(cfg.rescale_params)
    shape = set_training.encoder_shape(experiment, chosen, learned=False, n_params=n_params)
    with rng.seeded(7, _CPU):
        encoder, estimator = set_records.build_networks(shape, columns.flags, _CPU, sets=columns.parts)
    encoder.seen_lo.fill_(-1e30)
    encoder.seen_hi.fill_(1e30)
    return set_records.write_set_posterior(
        store, cfg, prior=prior, experiment=experiment, chosen=chosen, learned=False, grid=grid, encoder=encoder,
        estimator=estimator, theta_mean=torch.zeros(n_params, dtype=torch.float64),
        theta_std=torch.ones(n_params, dtype=torch.float64), spread=None,
        training={"passes": 1, "stop": "max_passes", "batch_frames": 2 ** 17, "call_frames": 2 ** 19}, name=name)


@pytest.fixture(scope="module")
def held(cfg, tmp_path_factory):
    """The store, its prior, the posterior of x and p (``two``), one of x alone from the same prior (``one``) and one
    of x alone from another prior (``elsewhere``)."""
    store = ArtifactStore(tmp_path_factory.mktemp("set-report"))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    two, experiment = two_variable_set_posterior(store, cfg, prior, name="two")
    one = _one_variable(store, cfg, prior, name="one")
    other = store.load_prior(cfg, _prior_artifact(store, cfg, name="q", seed=1).id)
    elsewhere = _one_variable(store, cfg, other, name="elsewhere")
    return SimpleNamespace(store=store, prior=prior, two=two, one=one, elsewhere=elsewhere, experiment=experiment)


# ── the simulation standing in ───────────────────────────────────────────────────────────────────────────────────────
def _simulated(c, posterior, prior, designs, *, count, name, seed, device):
    """``count`` observations at ``designs``: their truths the calibration's own draws of the check ``name`` at
    ``seed``, and their recordings made up on the processor as the set simulation call reduces its own, from a
    generator seeded at ``seed``."""
    draws = set_calibration.row_draws(c, posterior, prior)
    rows = set_calibration.drawn_truths(draws, designs, set_calibration.check_generator(name, seed), count=count,
                                        name=name, seed=seed, device=_CPU)
    batch = made_up_set_batch(posterior, rows.designs, torch.Generator().manual_seed(seed))
    return set_calibration.Simulated(rows=rows, physical=set_calibration.physical_of(c, rows), batch=batch,
                                     tags=design_draws.tag_features(rows.designs, posterior.family),
                                     readable=set_calibration.readable_rows(batch), redrawn=draws.redrawn)


@pytest.fixture
def asked(monkeypatch):
    """The simulation standing in, and the card's presence: each call's posterior, the variables its designs keep, the
    check's name and the seed, in order."""
    calls = []

    def simulate(c, posterior, prior, designs, *, count, name, seed, device):
        calls.append((posterior.id, tuple(bool(one) for one in designs.kept[0].tolist()), name, seed))
        return _simulated(c, posterior, prior, designs, count=count, name=name, seed=seed, device=device)

    monkeypatch.setattr(set_calibration, "simulated_observations", simulate)
    monkeypatch.setattr(set_calibration.torch.cuda, "is_available", lambda: True)
    return calls


def _subset(design: dict, variables) -> dict:
    return next(one for one in design["subsets"] if one["variables"] == list(variables))


# ── the claims ───────────────────────────────────────────────────────────────────────────────────────────────────────
def test_y_is_needed_for_q_only_when_pairs_holding_y_alone_reach_the_threshold():
    pairs = {("bench", ("x", "p")): {"k": 0.3, "tau": 0.9}, ("bench", ("x",)): {"k": 0.6, "tau": 0.95},
             ("largest", ("x", "p")): {"k": 0.45, "tau": 0.8}, ("largest", ("x",)): {"k": 0.55, "tau": 0.7},
             ("bench", ("p",)): None, ("largest", ("p",)): None}
    claims, not_judged = set_report.needed_claims(pairs, ("x", "p"), ("k", "tau"), 0.5)
    assert claims == [{"variable": "p", "parameter": "k", "status": "unconfirmed",
                       "by": [{"design": "bench", "variables": ["x", "p"], "narrowing": 0.3},
                              {"design": "largest", "variables": ["x", "p"], "narrowing": 0.45}]}]
    assert not_judged == [{"variable": "x", "reason": "no readable pair leaves it out"}]


def test_a_claim_is_confirmed_above_the_threshold_at_every_design_and_not_when_it_reaches_it_at_one():
    claims, _ = set_report.needed_claims(PAIRS, ("x", "p"), ("k", "tau"), 0.5)
    done = set_report.confirmations(claims, {"p": {"bench": {"k": 0.62}, "largest": {"k": 0.58}}}, 0.5)
    assert done[0]["status"] == "confirmed"
    assert set_report.confirmations(claims, {"p": {"bench": {"k": 0.62}, "largest": {"k": 0.5}}}, 0.5)[0]["status"] \
        == "not confirmed"
    assert set_report.confirmations(claims, {}, 0.5)[0]["status"] == "unconfirmed"
    assert set_report.confirmations(claims, {"p": {"bench": {"k": 0.62}, "largest": None}}, 0.5)[0]["status"] \
        == "unconfirmed"                              # a design it could not read decides nothing
    assert claims[0]["status"] == "unconfirmed", "the claims handed in are left as they were"


# ── the log ratio, the prior's density and the share of designs ──────────────────────────────────────────────────────
def test_the_log_ratio_is_the_mean_of_the_finite_differences_with_its_standard_error():
    out = set_report.log_ratio(np.array([1.0, 2.0, 3.0, np.nan]), np.array([0.5, 0.5, 0.5, 0.5]))
    assert out == {"mean": 1.5, "standard_error": pytest.approx(1 / math.sqrt(3)), "observations": 3, "left_out": 1}
    assert set_report.log_ratio(np.array([1.0]), np.array([0.25])) == {"mean": 0.75, "standard_error": None,
                                                                         "observations": 1, "left_out": 0}
    assert set_report.log_ratio(np.array([]), np.array([])) == {"mean": None, "standard_error": None,
                                                                "observations": 0, "left_out": 0}


def test_the_prior_density_at_a_truth_is_the_latent_priors_less_the_log_of_the_share_inside_the_guard(cfg, held):
    """At a design whose longest recording is the family's longest, the prior's log density at a truth is the latent
    prior's less the log of the share of the prior whose time scale keeps that recording inside the fine-step guard:
    the set trainer's own share, measured on as many draws from a fixed seed. The guard stands in here, past it every
    time scale above the median, so that the share is well under 1."""
    posterior = held.two
    draws = set_calibration.row_draws(cfg, posterior, held.prior)
    with rng.seeded(3, _CPU):
        _nd, rescale = set_training.to_typed(draws.T(draws.latent.sample((4096,))), draws.names, draws.model_names)
    cut = float(rescale[:, draws.t_column].double().median())
    draws.past_the_guard = lambda t_scales, longest: t_scales.detach().to("cpu", torch.float32).double() > cut
    longest = draws.grid[-1] * float(posterior.experiment.frame_interval)
    design = replace(held.experiment, name="design", conditions=(),
                     recordings=(Recording(None, longest), Recording(None, 1.0)))
    designs = set_calibration.design_of(cfg, posterior, design)
    assert int(designs.frames.max()) == draws.grid[-1]
    with rng.seeded(4, _CPU):
        latent = draws.latent.sample((6,))
    share = draws.inside_share(_CPU, set_report.PRIOR_COVARIANCE_DRAWS)
    assert 0.3 < share < 0.7, share
    density = set_report.prior_log_density(draws, designs, latent, device=_CPU)
    assert density.dtype == torch.float64 and density.shape == (6,)
    # each group's density is summed in double precision, the prior's own sum in single
    expected = draws.latent.log_prob(latent).to(torch.float64) - math.log(share)
    assert torch.allclose(density, expected, rtol=0, atol=1e-4), (density, expected)


def test_the_drawn_share_counts_designs_of_the_same_variables_and_recordings_in_all(cfg, held):
    """Of four designs holding 4, 4, 3 and 4 recordings, keeping x and p, x alone, both and both, two hold four
    recordings and both variables: a share of a half. The drawn share is that share over 100,000 designs of the
    posterior's family on its grid of lengths, drawn in ten chunks of 10,000 from the report's own generator."""
    present = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
    kept = torch.tensor([[1, 1], [1, 0], [1, 1], [1, 1]], dtype=torch.bool)
    four = Designs(present=present, frames=present.to(torch.int64) * 1000,
                   condition=torch.full((4, 4), -1, dtype=torch.int64), kind=torch.full((4, 4, 1), -1),
                   entry=torch.full((4, 4, 1), -1), settings=torch.full((4, 4, 1, 4), math.nan, dtype=torch.float64),
                   sign=torch.full((4, 4, 1), math.nan, dtype=torch.float64), kept=kept, entry_points=("F",),
                   variables=("x", "p"))
    assert set_report.share_of(four, recordings=4, kept=(True, True)) == 0.5
    assert set_report.share_of(four, recordings=4, kept=(True, False)) == 0.25
    assert set_report.share_of(four, recordings=3, kept=(True, False)) == 0.0
    posterior = held.two
    design = set_pass_rule.read_design(cfg, posterior, "bench")
    designs = set_calibration.design_of(cfg, posterior, design, variables=("x",))
    generator = set_calibration.check_generator("identifiability designs", 5)
    grid = tuple(posterior.manifest.body["conditioning"]["length_grid"])
    hits = 0
    for _chunk in range(10):
        drawn = design_draws.draw_designs(posterior.family, 10_000, generator, grid)
        hits += int(((drawn.present.sum(dim=1) == 4) & (drawn.kept == torch.tensor([True, False])).all(dim=1)).sum())
    assert set_report.DESIGN_SHARE_DRAWS == 100_000
    assert set_report.drawn_share(posterior, designs, seed=5) == hits / 100_000
    assert 0.0 < hits / 100_000 < 0.5, "four recordings with x alone are some of the designs drawn, not most"


# ── the directions ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_the_posterior_covariance_in_log_coordinates_is_the_draws_own(cfg, held, monkeypatch):
    """The moments the report reads from the ranking's draws are each observation's finite draws' own covariance in log
    coordinates: z-scored draws put back by the posterior's mean and spread, through its box's bijection, each
    parameter in its log where its box's low end is above 0; and the mean over the observations of those covariances is
    numpy's covariance of the same draws mapped by hand, to 1e-9. Draws that are not finite are left out of their
    observation's; read in batches of eight draws, three observations of 30 draws each."""
    monkeypatch.setattr(set_calibration, "PROCESSOR_DRAWS", 8)
    n_params = len(cfg.params_dict) + len(cfg.rescale_params)
    posterior = replace(held.two, theta_mean=torch.linspace(-0.4, 0.6, n_params, dtype=torch.float64),
                        theta_std=torch.linspace(0.3, 1.7, n_params, dtype=torch.float64))
    drawn = torch.randn((30, 3, n_params), generator=torch.Generator().manual_seed(2))
    drawn[4, 0, 2] = math.nan
    drawn[17, 2, 0] = math.inf

    class Flow:
        """Each observation's next draws of ``drawn``, the observation told by its condition's first number."""

        def __init__(self):
            self.at = [0, 0, 0]

        def sample(self, shape, condition):
            (n,) = shape
            rows = condition[:, 0].long().tolist()
            out = torch.stack([drawn[self.at[row]:self.at[row] + n, row] for row in rows], dim=1)
            for row in rows:
                self.at[row] += n
            return out.clone()

    moments = set_report.Moments(cfg, posterior, 3)
    condition = torch.arange(3, dtype=torch.float32)[:, None].repeat(1, 4)
    set_calibration.ranked(Flow(), condition, torch.zeros((3, n_params)), 30, each=moments.each)
    transform = reparam.build_inferred_bijection(
        cfg, log_params=list(posterior.manifest.body["transform"]["log_params"]))
    flags = identifiability.logged(cfg)
    covariances = []
    for row in range(3):
        finite = torch.isfinite(drawn[:, row]).all(dim=1)
        latent = drawn[finite, row].double() * posterior.theta_std + posterior.theta_mean
        physical = transform(latent).detach().numpy()
        covariances.append(np.cov(identifiability.coordinates(physical, flags), rowvar=False, ddof=1))
    assert moments.count.tolist() == [29, 30, 29]
    assert np.allclose(moments.covariance(), np.mean(covariances, axis=0), rtol=1e-9, atol=1e-12)


# ── the report ───────────────────────────────────────────────────────────────────────────────────────────────────────
def test_every_drawn_subset_is_read_and_one_never_drawn_is_listed_not_readable(cfg, held, asked):
    """The posterior of x and p, whose family keeps x in every design, is read at the spontaneous pair with x and p and
    with x alone, in that order, each simulated once at the calibration's own name and seed; p alone, which its
    training never drew, is listed as not readable and nothing else, and nothing is simulated for it."""
    loaded = set_report.report_sets(cfg, held.two, designs=("spontaneous-pair",), store=held.store, **_SMALL)
    (design,) = loaded.results["designs"]
    assert [one["variables"] for one in design["subsets"]] == [["x", "p"], ["x"], ["p"]]
    assert design["subsets"][2] == {"variables": ["p"], "readable": False}
    for one in design["subsets"][:2]:
        assert one["readable"] is True and one["observations"]["simulated"] == 3
        assert set(one) == {"variables", "readable", "drawn_share", "rarely_drawn", "parameters", "directions",
                            "log_ratio", "observations", "non_finite_draws"}
        assert one["rarely_drawn"] == (one["drawn_share"] < set_report.RARELY)
        assert len(one["directions"]) == len(cfg.params_dict) + len(cfg.rescale_params)
        assert one["log_ratio"]["observations"] + one["log_ratio"]["left_out"] == one["observations"]["read"]
    assert asked == [(held.two.id, (True, True), set_calibration.CHECK, 5),
                     (held.two.id, (True, False), set_calibration.CHECK, 5)]
    assert loaded.results["claims"] == [] and loaded.results["not_judged"] == [] and loaded.results["threshold"] is None


def test_a_variable_no_readable_pair_leaves_out_cannot_be_judged(cfg, held, asked):
    """With a threshold every narrowing reaches, x, which every readable pair holds, is listed as one that cannot be
    judged and is never claimed needed; p, which the pairs of x alone leave out, is judged."""
    loaded = set_report.report_sets(cfg, held.two, designs=("spontaneous-pair",), threshold=1.0, store=held.store,
                                    **_SMALL)
    assert loaded.results["not_judged"] == [{"variable": "x", "reason": "no readable pair leaves it out"}]
    assert all(claim["variable"] != "x" for claim in loaded.results["claims"])
    assert loaded.results["threshold"] == 1.0


def test_the_reports_coverage_and_narrowing_are_a_calibrations_at_the_same_seed(cfg, held, asked):
    """At the spontaneous pair and the bench design, with x and p and with x alone, each parameter's narrowing, coverage
    and verdict are a calibration's of the same design and subset at the same seed and sizes, three observations of 40
    draws at seed 5, bit for bit: one run gives both."""
    loaded = set_report.report_sets(cfg, held.two, designs=("spontaneous-pair", "bench"), store=held.store, **_SMALL)
    assert [design["name"] for design in loaded.results["designs"]] == ["spontaneous-pair", "bench"]
    for design in loaded.results["designs"]:
        experiment = set_pass_rule.read_design(cfg, held.two, design["name"])
        assert design["sha256"] == set_calibration.design_digest(experiment)
        for variables in (("x", "p"), ("x",)):
            calibration = set_calibration.calibrate_sets(cfg, held.two, experiment, variables=variables,
                                                         store=held.store, **_SMALL)
            want = [{key: entry[key] for key in ("name", "narrowing", "coverage", "holds")}
                    for entry in calibration.results["parameters"]]
            read = _subset(design, variables)
            assert read["parameters"] == want, (design["name"], variables)
            assert read["observations"] == calibration.results["observations"]
            assert read["non_finite_draws"] == calibration.results["non_finite_draws"]


def test_a_confirming_posterior_of_another_prior_or_experiment_is_refused_under_confirm(cfg, held, asked,
                                                                                         monkeypatch):
    """A confirming posterior trained from another prior; of an experiment with both variables taken out (its one
    channel recorded otherwise); of one with none taken out; a second for the same variable; and one whose design of
    a name holds other recordings than the posterior's: each refused under the confirming posterior's key, before
    anything is simulated or written. A bench design's name is refused under the design."""
    (channel,) = held.one.experiment.channels
    both = replace(held.one, experiment=replace(held.one.experiment, channels=(replace(channel, name="v"),)))
    before = len(held.store.list("diagnostic"))
    for confirming in ((held.elsewhere,), (both,), (held.two,), (held.one, held.one)):
        with pytest.raises(Refusal) as refused:
            set_report.report_sets(cfg, held.two, designs=("spontaneous-pair",), threshold=0.5, confirming=confirming,
                                   store=held.store, **_SMALL)
        assert refused.value.field == "confirm", (confirming, refused.value.field, str(refused.value))
    real = set_pass_rule.read_design

    def other_recordings(c, posterior, name):
        experiment = real(c, posterior, name)
        if posterior.id != held.one.id:
            return experiment
        return replace(experiment, recordings=(Recording(None, 5.0),) + tuple(experiment.recordings[1:]))

    monkeypatch.setattr(set_pass_rule, "read_design", other_recordings)
    with pytest.raises(Refusal) as refused:
        set_report.report_sets(cfg, held.two, designs=("spontaneous-pair",), threshold=0.5, confirming=(held.one,),
                               store=held.store, **_SMALL)
    assert refused.value.field == "confirm" and "Recording 1" in str(refused.value), str(refused.value)
    with pytest.raises(Refusal) as refused:
        set_report.report_sets(cfg, held.two, designs=("bench/bench_1",), store=held.store, **_SMALL)
    assert refused.value.field == "design", str(refused.value)
    assert asked == [] and len(held.store.list("diagnostic")) == before


def test_a_threshold_outside_0_to_1_is_refused_under_threshold(cfg, held, asked):
    """A threshold of 0, -0.1, 1.5, not a number, or a truth value is refused under the threshold, and so is a
    confirming posterior named with no threshold, before anything is simulated; a threshold of 1 is taken."""
    for bad in (0, 0.0, -0.1, 1.5, math.nan, True):
        with pytest.raises(Refusal) as refused:
            set_report.report_sets(cfg, held.two, designs=("spontaneous-pair",), threshold=bad, store=held.store,
                                   **_SMALL)
        assert refused.value.field == "threshold", (bad, refused.value.field)
    with pytest.raises(Refusal) as refused:
        set_report.report_sets(cfg, held.two, designs=("spontaneous-pair",), confirming=(held.one,), store=held.store,
                               **_SMALL)
    assert refused.value.field == "threshold"
    assert asked == []
    loaded = set_report.report_sets(cfg, held.two, designs=("spontaneous-pair",), threshold=1, store=held.store,
                                    **_SMALL)
    assert loaded.results["threshold"] == 1.0


def test_the_report_record_is_a_sets_diagnostic_naming_its_posterior_prior_and_each_confirming_posterior(cfg, held,
                                                                                                        asked):
    """A report at the spontaneous pair with a threshold, confirmed by a posterior of x alone from the same prior: a
    diagnostic of the sets of recordings, variant "identifiability report", its results of the sets of recordings and
    so no earlier PRISM's record; its parents the posterior, its prior and the confirming posterior under
    "confirming_p", a key the store reads as a posterior's, so that the confirming posterior cannot be deleted while the
    report stands. The confirming posterior is read at the design's file of its own variables, at the same seed and
    sizes, and each claim's status is the confirmation's of the narrowing it read there."""
    one = _one_variable(held.store, cfg, held.prior, name="one-confirming")
    loaded = set_report.report_sets(cfg, held.two, designs=("spontaneous-pair",), threshold=0.9, confirming=(one,),
                                    name="report", store=held.store, **_SMALL)
    m = loaded.manifest.to_dict()
    assert m["body"]["diagnostic"] == "sets" and m["body"]["variant"] == set_report.VARIANT == "identifiability report"
    assert loaded.results["mode"] == "sets" and loaded.results["what"] == "identifiability report"
    assert earlier.is_earlier(m) is False
    assert loaded.manifest.parents == {"posterior": held.two.id, "prior": held.prior.id, "confirming_p": one.id}
    assert kind_of_parent_key("confirming_p") == "posterior" and kind_of_parent_key("confirming_") is None
    rows = {row.name: row for row in held.store.list("diagnostic")}
    assert (rows["report"].check, rows["report"].design) == ("identifiability report", "spontaneous-pair")
    (confirming,) = loaded.results["confirming"]
    single = set_pass_rule.read_design(cfg, one, "spontaneous-pair")
    assert (confirming["variable"], confirming["posterior"]) == ("p", one.id)
    (at,) = confirming["designs"]
    assert (at["name"], at["sha256"]) == ("spontaneous-pair", set_calibration.design_digest(single))
    assert [entry["name"] for entry in at["parameters"]] == list(cfg.params_dict) + list(cfg.rescale_params)
    calibration = set_calibration.calibrate_sets(cfg, one, single, store=held.store, **_SMALL)
    assert [entry["narrowing"] for entry in at["parameters"]] == [entry["narrowing"]
                                                                  for entry in calibration.results["parameters"]]
    narrowed = {entry["name"]: entry["narrowing"] for entry in at["parameters"]}
    for claim in loaded.results["claims"]:
        assert claim["variable"] == "p"
        assert claim["status"] == ("not confirmed" if narrowed[claim["parameter"]] <= 0.9 else "confirmed"), claim
    settings = loaded.manifest.config
    assert (settings["threshold"], settings["confirming"], settings["designs"]) == (0.9, [one.id],
                                                                                    ["spontaneous-pair"])
    with pytest.raises(StoreError):
        held.store.delete("posterior", one.id)
    assert one.id in {row.id for row in held.store.list("posterior")}
    json.dumps(loaded.results, allow_nan=False)


def test_the_reports_limits_are_written_into_it(cfg, held, asked):
    """The report's limits, written into every record of it, word for word."""
    assert set_report.LIMITS == (
        "A design drawn rarely in training is read less reliably.",
        "Calibration is checked at each design on its own.",
        "The family's caps (the most recordings, conditions and lengths a design may hold) are fixed at training.",
        "Every claim holds for the representation learned, at the points and lengths tested, against the designs "
        "tested.",
        "The log ratio bounds the design's expected information gain from below, tightly only when the posterior is "
        "exact, and holds in expectation, not for each observation.")
    loaded = set_report.report_sets(cfg, held.two, designs=("spontaneous-pair",), store=held.store, **_SMALL)
    assert loaded.results["limits"] == list(set_report.LIMITS)


# ── on the card ──────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_a_tiny_report_on_the_card(held):
    """The posterior of x and p read back on the card and reported at the spontaneous pair, eight observations of 50
    draws each, with a threshold and confirmed by the posterior of x alone: x and p and x alone read, p alone listed
    as not readable, every subset read holding its parameters, its principal directions, its log ratio over the
    observations read and its share of designs drawn; the confirming posterior read at the design of its own
    variables; and the record a diagnostic naming all three posteriors' parents, its numbers all finite or None."""
    card = _config("cuda")
    two = set_records.load_set_posterior(held.store, card, held.two.id)
    one = set_records.load_set_posterior(held.store, card, held.one.id)
    loaded = set_report.report_sets(card, two, designs=("spontaneous-pair",), threshold=0.9, confirming=(one,),
                                    observations=8, n_samples=50, seed=3, store=held.store)
    results = loaded.results
    (design,) = results["designs"]
    assert [one["variables"] for one in design["subsets"]] == [["x", "p"], ["x"], ["p"]]
    assert design["subsets"][2] == {"variables": ["p"], "readable": False}
    names = list(card.params_dict) + list(card.rescale_params)
    for read in design["subsets"][:2]:
        assert read["observations"]["simulated"] == 8 and [p["name"] for p in read["parameters"]] == names
        assert len(read["directions"]) == len(names)
        narrowings = [entry["narrowing"] for entry in read["directions"]]
        assert narrowings == sorted(narrowings)
        assert read["log_ratio"]["observations"] + read["log_ratio"]["left_out"] == read["observations"]["read"]
        assert 0.0 <= read["drawn_share"] <= 1.0
    assert loaded.manifest.parents == {"posterior": two.id, "prior": held.prior.id, "confirming_p": one.id}
    (confirming,) = results["confirming"]
    assert [at["name"] for at in confirming["designs"]] == ["spontaneous-pair"]
    assert results["limits"] == list(set_report.LIMITS)
    json.dumps(results, allow_nan=False)
