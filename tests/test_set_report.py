"""The identifiability report of a set posterior (core/SBI/set_report.py): the posterior read at each design named with
each subset of its variables its training drew, as a calibration reads it, each parameter's narrowing and coverage,
the principal directions against the prior's spread, the log ratio of posterior to prior at the truths and how often
the training drew such a design; and, given a threshold, which variable is needed for which parameter, confirmed or
not by a posterior trained without it. Written as a record of kind diagnostic.

WHAT THESE LOCK DOWN.
On the processor, for the typed 3D model on its master box, a set posterior of the hair bundle's development family of
two variables (x kept in every design, p in half of them) and one of the development family of x alone, both from one
prior, their networks fresh, the simulation standing in (each observation's truths the calibration's own draws and its
recordings made up as the set simulation call reduces its own):
    * a variable is claimed needed for a parameter only when some pair of a design and a subset holding it reaches the
      threshold, at it or below, and no readable pair lacking it does, over every design: one lacking it that reaches
      it leaves no claim; a pair lacking it whose narrowing of the parameter is not a finite number, as where every
      draw of its observations was not finite, decides nothing of that parameter, and with no other lacking pair no
      claim is made on it, the parameter listed as not judged for the variable; a claim names the pairs lacking its
      variable that read nothing of its parameter, and says of each pair holding it whether its design was drawn
      rarely in training; a variable no readable pair leaves out cannot be judged, and is listed so, never claimed;
    * a claim is confirmed when the confirming posterior stays above the threshold at every design, not confirmed when
      it reaches it at any, and unconfirmed with no confirming posterior or where a design it could not read leaves
      the question open; a claim made at a threshold set between two of a parameter's narrowings takes the status
      the confirming posterior's own calibration gives it, each said in a line of its own;
    * the log ratio is the mean of the finite differences with its standard error, those not finite left out and
      counted, and the line said of a subset says when some were, and that the mean then overstates the bound; the
      flow's draws that are not finite are warned of at each subset read; the prior's density at a truth is the latent
      prior's less the log of the share of it inside the
      fine-step guard at the design's longest recording, the set trainer's own share; the posterior's, the flow's at
      the truth less the log of the posterior's spread, so that the report's log ratio is, for a flow of known density
      and a spread other than 1, the hand's: the flow's density less the prior's at the truth put back by the
      posterior's mean and spread;
    * the share of designs drawn counts those of the same variables and the same number of recordings in all, over
      100,000 designs of the posterior's family from the report's own generator, drawn once a report;
    * the principal directions are read from the posterior's draws' own covariance in log coordinates, against numpy's
      covariance of the same draws mapped by hand, and handed on first, before the prior's covariance at the design; the
      record holds each parameter's spread under that prior covariance, a design whose truths are spread otherwise its
      own, and in all else the fields it held before, every number of them, to the bit, that of a report read with no
      spread;
    * every subset the training drew is read, at the calibration's own seed and sizes, so that each parameter's
      narrowing and coverage are a calibration's at the same seed, bit for bit; a subset it never drew is listed as
      not readable, and nothing is simulated for it;
    * a threshold outside (0, 1] is refused under the threshold, and so is a confirming posterior with no threshold; a
      confirming posterior of another prior, of an experiment that is not the posterior's with exactly one variable
      taken out, a second for one variable, or one whose design of a name holds other recordings, is refused under its
      key, saying which rule refused it, and designs given as a text, as no name, with a name twice, not a name or a
      bench design's under the design, each before anything is simulated;
    * the record is a diagnostic of the sets of recordings, naming its posterior, its prior and each confirming
      posterior, which the store then keeps from being deleted under it, with the report's limits written into it;
    * a narrowed posterior, its round trained at two spontaneous recordings of 1.5 s in a region of two directions, is
      read at its round's design alone with the whole set alone, the other subsets listed not readable, drawn in
      training every time, said to be the round's share, the consent it was read under recorded, and no claim made;
      one whose round's recordings record x alone is read with x alone, and no claim is made of p;
      the prior's density there the region's, minus
      infinity outside it, less the log of the share of the prior the region keeps and of the share inside it within
      the guard, the set trainer's own two shares; and designs named for it, a confirming posterior for it and a
      narrowed confirming posterior each refused before anything is simulated.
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
from core.experiments import Recording
from core.refusals import Refusal
from core.SBI import (design_draws, identifiability, reparam, set_calibration, set_pass_rule, set_records, set_report,
                      set_rounds, set_training)
from core.SBI.design_draws import Designs
from tests._fixtures import (_prior_artifact, made_up_set_batch, one_variable_set_posterior,
                             two_variable_set_posterior)

_NAME = "HAIRBUNDLEGATINGSPRING3D"
_CPU = torch.device("cpu")
#: The sizes the processor's reports read at: three observations of forty draws each, from seed 5.
_SMALL = {"observations": 3, "n_samples": 40, "seed": 5}
#: The fields of a report's results but the spread, each by its name with the type of what
#: it holds, a list's by what its entries hold: a report with a threshold, a claim and a confirming posterior, some subset
#: of its designs never drawn.
_BEFORE_SPREADS = {
    "mode": "str", "what": "str", "seed": "int", "observations": "int", "n_samples": "int", "threshold": "float",
    "coordinates": {"logged": ["str"], "linear": ["str"]},
    "designs": [{"name": "str", "sha256": "str", "text": "str", "subsets": [
        {"variables": ["str"], "readable": "bool", "drawn_share": "float", "drawn_share_of": "str", "rarely_drawn": "bool",
         "parameters": [{"name": "str", "narrowing": "float", "holds": "bool", "coverage": [
             {"level": "float", "coverage": "float", "line": "float", "holds": "bool"}]}],
         "directions": [{"narrowing": "float", "loadings": [{"name": "str", "power": "float"}]}],
         "log_ratio": {"mean": "float", "standard_error": "float", "observations": "int", "left_out": "int"},
         "observations": {"simulated": "int", "read": "int", "left_out": "int", "time_scales_redrawn": "int"},
         "non_finite_draws": {"draws": "int", "observations": "int", "unranked": "int"}},
        {"variables": ["str"], "readable": "bool"}]}],
    "claims": [{"variable": "str", "parameter": "str", "status": "str", "unread": [], "by": [
        {"design": "str", "variables": ["str"], "narrowing": "float", "rarely_drawn": "bool"}]}],
    "not_judged": [{"variable": "str", "reason": "str"}],
    "confirming": [{"variable": "str", "posterior": "str", "designs": [
        {"name": "str", "sha256": "str", "text": "str", "parameters": [{"name": "str", "narrowing": "float"}]}]}],
    "limits": ["str"]}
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


@pytest.fixture(scope="module")
def held(cfg, tmp_path_factory):
    """The store, its prior, the posterior of x and p (``two``), one of x alone from the same prior (``one``) and one
    of x alone from another prior (``elsewhere``)."""
    store = ArtifactStore(tmp_path_factory.mktemp("set-report"))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    two, experiment = two_variable_set_posterior(store, cfg, prior, name="two")
    one = one_variable_set_posterior(store, cfg, prior, name="one")
    other = store.load_prior(cfg, _prior_artifact(store, cfg, name="q", seed=1).id)
    elsewhere = one_variable_set_posterior(store, cfg, other, name="elsewhere")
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


def _narrowed(cfg, posterior, prior, frames: int = 1500, variables=()):
    """``posterior`` read as a narrowed one: its round trained at two spontaneous recordings of ``frames`` frames, of
    the variables ``variables`` for a posterior of several (every one for none), in a
    region of its own z-scoring along the first two parameters, each between its prior draws' 15th and 85th
    percentiles, read under the consent to read a narrowed posterior."""
    n = len(cfg.params_dict) + len(cfg.rescale_params)
    draws = set_calibration.row_draws(cfg, posterior, prior)
    with rng.seeded(4, _CPU):
        latent = draws.latent.sample((20_000,)).double()
    q = torch.quantile(((latent - posterior.theta_mean) / posterior.theta_std)[:, :2],
                       torch.tensor([0.15, 0.85], dtype=torch.float64), dim=0)
    region = set_rounds.SetRegion(axes=torch.eye(n, dtype=torch.float64), lo=q[0], hi=q[1],
                                  theta_mean=posterior.theta_mean, theta_std=posterior.theta_std, level=0.999,
                                  n_directions=2, parent=posterior.id, observation_digest="ab" * 8,
                                  design=({"condition": None, "frames": frames},) * 2,
                                  prior_fingerprint=prior.fingerprint, variables=variables)
    return replace(posterior, region=region, accepted=["truncated"])


# ── the claims ───────────────────────────────────────────────────────────────────────────────────────────────────────
def test_y_is_needed_for_q_only_when_pairs_holding_y_alone_reach_the_threshold():
    """Of the pairs ``PAIRS``, at a threshold of 0.5: p is needed for k, which the pairs of x and p narrow to 0.3 and
    0.45 and those of x alone, both reading it, to 0.6 and 0.55; each pair of the claim says whether its design was
    drawn rarely in training with its variables (the largest design's, here), and no pair lacking p leaves k unread. No
    pair reaches 0.5 for tau. x, which only the pairs of p alone leave out, none of whose observations was read, cannot
    be judged."""
    claims, not_judged = set_report.needed_claims(PAIRS, ("x", "p"), ("k", "tau"), 0.5,
                                                  rarely={("largest", ("x", "p"))})
    assert claims == [{"variable": "p", "parameter": "k", "status": "unconfirmed",
                       "by": [{"design": "bench", "variables": ["x", "p"], "narrowing": 0.3, "rarely_drawn": False},
                              {"design": "largest", "variables": ["x", "p"], "narrowing": 0.45, "rarely_drawn": True}],
                       "unread": []}]
    assert not_judged == [{"variable": "x", "reason": "no readable pair leaves it out"}]


def test_a_pair_lacking_y_that_reaches_the_threshold_leaves_no_claim_and_one_holding_y_at_it_makes_one():
    """For k, the pair of x alone at the largest design reaches the threshold exactly, so no pair holding p alone does
    and there is no claim on k; for tau, the pair of x and p at the bench design narrows it to the threshold exactly,
    at it or below, and no pair of x alone does: p is needed for tau, by that pair alone."""
    pairs = {("bench", ("x", "p")): {"k": 0.3, "tau": 0.5}, ("bench", ("x",)): {"k": 0.6, "tau": 0.95},
             ("largest", ("x", "p")): {"k": 0.45, "tau": 0.8}, ("largest", ("x",)): {"k": 0.5, "tau": 0.7},
             ("bench", ("p",)): None, ("largest", ("p",)): None}
    claims, not_judged = set_report.needed_claims(pairs, ("x", "p"), ("k", "tau"), 0.5)
    assert claims == [{"variable": "p", "parameter": "tau", "status": "unconfirmed",
                       "by": [{"design": "bench", "variables": ["x", "p"], "narrowing": 0.5, "rarely_drawn": False}],
                       "unread": []}]
    assert not_judged == [{"variable": "x", "reason": "no readable pair leaves it out"}]


@pytest.mark.parametrize("unread", [None, math.nan], ids=["none", "nan"])
def test_a_lacking_pair_with_no_finite_narrowing_of_q_decides_nothing_for_q(unread):
    """A pair whose observations were read but whose every draw was not finite gives no narrowing (None, NaN before
    the record's plain numbers): lacking p, it decides nothing of a parameter it gives none of. With the pairs of x
    alone giving no narrowing of k, p is not claimed for k, however far the pairs holding it narrow it, and is listed
    as not judged for k alone; it is still judged on tau, which they give; with them giving none of either parameter,
    p cannot be judged, as no readable pair leaves it out, and nothing is claimed."""
    pairs = {("bench", ("x", "p")): {"k": 0.3, "tau": 0.4}, ("bench", ("x",)): {"k": unread, "tau": 0.7},
             ("largest", ("x", "p")): {"k": 0.4, "tau": 0.45}, ("largest", ("x",)): {"k": unread, "tau": 0.8},
             ("bench", ("p",)): None, ("largest", ("p",)): None}
    claims, not_judged = set_report.needed_claims(pairs, ("x", "p"), ("k", "tau"), 0.5)
    assert claims == [{"variable": "p", "parameter": "tau", "status": "unconfirmed",
                       "by": [{"design": "bench", "variables": ["x", "p"], "narrowing": 0.4, "rarely_drawn": False},
                              {"design": "largest", "variables": ["x", "p"], "narrowing": 0.45, "rarely_drawn": False}],
                       "unread": []}]
    assert not_judged == [{"variable": "x", "reason": "no readable pair leaves it out"},
                          {"variable": "p", "parameter": "k",
                           "reason": "no readable pair that leaves the variable out reads a narrowing of it"}]
    pairs[("bench", ("x",))] = pairs[("largest", ("x",))] = {"k": unread, "tau": unread}
    claims, not_judged = set_report.needed_claims(pairs, ("x", "p"), ("k", "tau"), 0.5)
    assert claims == []
    assert not_judged == [{"variable": "x", "reason": "no readable pair leaves it out"},
                          {"variable": "p", "reason": "no readable pair leaves it out"}]


def test_a_claim_names_the_pairs_lacking_its_variable_that_read_nothing_of_its_parameter():
    """p is claimed needed for k while the pair of x alone at the largest design reads k at 0.6, above the threshold of
    0.5: the claim names the pairs lacking p that read nothing of k, the bench design's (whose narrowing of k is not a
    number) and a third design's (none of whose observations was read), so that a reader sees the claim rests on fewer
    pairs than were read. Its confirmation keeps them, a copy of its own."""
    pairs = {("bench", ("x", "p")): {"k": 0.3, "tau": 0.9}, ("bench", ("x",)): {"k": math.nan, "tau": 0.95},
             ("largest", ("x", "p")): {"k": 0.45, "tau": 0.8}, ("largest", ("x",)): {"k": 0.6, "tau": 0.7},
             ("third", ("x", "p")): {"k": 0.7, "tau": 0.9}, ("third", ("x",)): None}
    claims, not_judged = set_report.needed_claims(pairs, ("x", "p"), ("k", "tau"), 0.5)
    assert claims == [{"variable": "p", "parameter": "k", "status": "unconfirmed",
                       "by": [{"design": "bench", "variables": ["x", "p"], "narrowing": 0.3, "rarely_drawn": False},
                              {"design": "largest", "variables": ["x", "p"], "narrowing": 0.45, "rarely_drawn": False}],
                       "unread": [{"design": "bench", "variables": ["x"]}, {"design": "third", "variables": ["x"]}]}]
    assert not_judged == [{"variable": "x", "reason": "no readable pair leaves it out"}]
    (done,) = set_report.confirmations(claims, {}, 0.5)
    assert done["unread"] == claims[0]["unread"] and done["unread"] is not claims[0]["unread"]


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


def test_the_designs_drawn_for_the_share_are_drawn_once_a_report(cfg, held, asked, monkeypatch):
    """A report at two designs, each read with x and p and with x alone, draws the 100,000 designs of the posterior's
    family once, in ten chunks, not once a subset; each subset read holds the share of its own design and variables
    that ``drawn_share`` reads of it alone, measured over the family's designs."""
    real, chunks = design_draws.draw_designs, []

    def counted(*args, **kwargs):
        chunks.append(args[1] if len(args) > 1 else kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(set_report.design_draws, "draw_designs", counted)
    loaded = set_report.report_sets(cfg, held.two, designs=("spontaneous-pair", "bench"), store=held.store, **_SMALL)
    assert chunks == [set_report.DESIGN_SHARE_CHUNK] * 10
    monkeypatch.setattr(set_report.design_draws, "draw_designs", real)
    for design in loaded.results["designs"]:
        experiment = set_pass_rule.read_design(cfg, held.two, design["name"])
        for variables in (("x", "p"), ("x",)):
            read = _subset(design, variables)
            designs = set_calibration.design_of(cfg, held.two, experiment, variables=variables)
            assert read["drawn_share"] == set_report.drawn_share(held.two, designs, seed=5), (design["name"], variables)
            assert read["drawn_share_of"] == "family"


def test_the_line_of_a_subset_read_says_when_its_log_ratio_left_differences_out():
    """The line said of a subset read gives its log ratio with its error; where some of its differences were not
    finite and left out, it says how many of them, and that the mean, over the finite ones alone, overstates the
    bound; where none was, it says nothing of them."""
    read = {"variables": ["x", "p"], "observations": {"read": 5}, "drawn_share": 0.25, "rarely_drawn": False,
            "log_ratio": {"mean": 1.5, "standard_error": 0.25, "observations": 3, "left_out": 2}}
    said = set_report._said("bench", read)
    assert "a log ratio of 1.5 +/- 0.25 nats" in said, said
    assert "2 of its 5 differences not finite, left out: the mean, over the finite ones alone, overstates the bound" \
        in said, said
    read["log_ratio"] = {"mean": 1.5, "standard_error": 0.25, "observations": 5, "left_out": 0}
    assert "not finite" not in set_report._said("bench", read)


class _LosingFlow:
    """A standard normal flow in each of the flow's coordinates, as ``_NormalFlow``, whose first draw of each batch
    for every observation is not a number."""

    def __init__(self, n: int):
        self.normal = _NormalFlow(n)

    def sample(self, shape, condition):
        out = self.normal.sample(shape, condition)
        out[0] = math.nan
        return out

    def loss(self, theta, condition):
        return self.normal.loss(theta, condition)


def test_the_flows_draws_that_are_not_finite_are_warned_of_at_each_subset_read(cfg, held, asked, caplog):
    """With a flow some of whose draws are not finite, each subset read at the spontaneous pair is warned of, naming
    the design and the variables read, with the count of draws lost the record holds."""
    n = len(cfg.params_dict) + len(cfg.rescale_params)
    posterior = replace(held.two, estimator=_LosingFlow(n))
    caplog.set_level("WARNING", logger="core")
    loaded = set_report.report_sets(cfg, posterior, designs=("spontaneous-pair",), store=held.store, **_SMALL)
    warned = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    for variables in (("x", "p"), ("x",)):
        lost = _subset(loaded.results["designs"][0], variables)["non_finite_draws"]
        assert lost["draws"] > 0, variables
        assert any(f"{lost['draws']:,} of the flow's draws at the design 'spontaneous-pair', reading "
                   f"{', '.join(variables)}," in one for one in warned), (variables, warned)


class _NormalFlow:
    """A flow of known density, a standard normal in each of the flow's coordinates whatever its condition, drawn from
    torch's generators."""

    def __init__(self, n: int):
        self.n = n

    def sample(self, shape, condition):
        (take,) = shape
        return torch.randn((take, int(condition.shape[0]), self.n))

    def loss(self, theta, condition):
        return 0.5 * (theta.to(torch.float64) ** 2).sum(dim=-1) + 0.5 * self.n * math.log(2 * math.pi)


def test_the_posteriors_log_density_is_the_flows_less_the_log_of_its_spread(monkeypatch):
    """The posterior's log density at a truth, in the latent coordinates: the flow's at the truth in its own
    coordinates (minus its loss), less the log of the posterior's spread summed over the parameters, read a few rows at
    a time: by hand for a standard normal flow and a spread of 2 and 3."""
    monkeypatch.setattr(set_report, "DENSITY_ROWS", 2)
    posterior = SimpleNamespace(estimator=_NormalFlow(2), theta_std=torch.tensor([2.0, 3.0], dtype=torch.float64))
    theta = torch.tensor([[0.5, -1.0], [0.0, 0.0], [2.0, 1.0], [-0.25, 0.75], [1.5, -2.0]])
    density = set_report._posterior_log_density(posterior, theta, torch.zeros((5, 3)))
    want = [-0.5 * (a * a + b * b) - math.log(2 * math.pi) - math.log(6.0) for a, b in theta.tolist()]
    assert density.dtype == torch.float64 and density.tolist() == pytest.approx(want, rel=0, abs=1e-12)


def test_the_reports_log_ratio_is_the_flows_density_less_the_priors_at_each_truth(cfg, held, monkeypatch):
    """With a flow of known density, a standard normal in its coordinates, and a posterior's mean and spread other than
    0 and 1, the report's log ratio at the spontaneous pair, with x and p and with x alone, is the hand's: at each
    observation's truth, the flow's log density at it less the log of the spread, less the prior's log density at the
    truth put back by the posterior's mean and spread, over the observations read."""
    n = len(cfg.params_dict) + len(cfg.rescale_params)
    posterior = replace(held.two, estimator=_NormalFlow(n),
                        theta_mean=torch.linspace(-0.3, 0.3, n, dtype=torch.float64),
                        theta_std=torch.linspace(0.5, 2.0, n, dtype=torch.float64))
    seen = []

    def simulate(c, p, prior, designs, *, count, name, seed, device):
        out = _simulated(c, p, prior, designs, count=count, name=name, seed=seed, device=device)
        seen.append((designs, out))
        return out

    monkeypatch.setattr(set_calibration, "simulated_observations", simulate)
    monkeypatch.setattr(set_calibration.torch.cuda, "is_available", lambda: True)
    loaded = set_report.report_sets(cfg, posterior, designs=("spontaneous-pair",), store=held.store, **_SMALL)
    draws = set_calibration.row_draws(cfg, posterior, held.prior)
    reads = loaded.results["designs"][0]["subsets"][:2]
    assert len(seen) == len(reads) == 2
    for (designs, simulated), read in zip(seen, reads):
        theta = simulated.rows.theta[simulated.readable].to(torch.float64)
        flow = (-0.5 * (theta ** 2).sum(dim=1) - 0.5 * n * math.log(2 * math.pi)
                - float(torch.log(posterior.theta_std).sum()))
        latent = theta * posterior.theta_std + posterior.theta_mean
        prior = set_report.prior_log_density(draws, designs, latent, device=_CPU)
        want = set_report.log_ratio(flow.numpy(), prior.numpy())
        assert want["observations"] == read["observations"]["read"] == 3 and want["left_out"] == 0
        assert read["log_ratio"]["observations"] == 3 and read["log_ratio"]["left_out"] == 0
        assert read["log_ratio"]["mean"] == pytest.approx(want["mean"], rel=1e-9, abs=1e-9), read["variables"]
        assert read["log_ratio"]["standard_error"] == pytest.approx(want["standard_error"], rel=1e-9, abs=1e-9)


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
        assert set(one) == {"variables", "readable", "drawn_share", "drawn_share_of", "rarely_drawn", "parameters",
                            "directions", "log_ratio", "observations", "non_finite_draws"}
        assert one["rarely_drawn"] == (one["drawn_share"] < set_report.RARELY) and one["drawn_share_of"] == "family"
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
        assert (design["sha256"], design["text"]) == (set_calibration.design_digest(experiment),
                                                      experiments.experiment_text(experiment))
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
    """A confirming posterior trained from another prior; of an experiment whose one channel is recorded otherwise
    (named v), so that neither of the posterior's variables is in it; of one with both variables taken out, no channel
    left; of one with none taken out; a second for the same variable; and one that cannot be read at the report's
    recordings, its own ranges ending before them: each refused under the confirming posterior's key, saying which rule
    refused it, before anything is simulated or written. A bench design's name is refused under the design."""
    (channel,) = held.one.experiment.channels
    otherwise = replace(held.one, experiment=replace(held.one.experiment, channels=(replace(channel, name="v"),)))
    both = replace(held.one, experiment=replace(held.one.experiment, channels=()))
    before = len(held.store.list("diagnostic"))
    for confirming, words in (((held.elsewhere,), "was trained from the prior"), ((otherwise,), "taken out"),
                              ((both,), "taken out"), ((held.two,), "taken out"),
                              ((held.one, held.one), "are both trained without")):
        with pytest.raises(Refusal) as refused:
            set_report.report_sets(cfg, held.two, designs=("spontaneous-pair",), threshold=0.5, confirming=confirming,
                                   store=held.store, **_SMALL)
        assert refused.value.field == "confirm", (confirming, refused.value.field, str(refused.value))
        assert words in str(refused.value), (words, str(refused.value))
    monkeypatch.setattr(set_report, "_left_out", lambda _posterior, _other: "p")
    shorter = replace(held.one, family=replace(held.one.family, length=experiments.Box(1.0, 5.0, "log")))
    with pytest.raises(Refusal) as refused:
        set_report.report_sets(cfg, held.two, designs=("spontaneous-pair",), threshold=0.5, confirming=(shorter,),
                               store=held.store, **_SMALL)
    assert refused.value.field == "confirm" and "Recording 1" in str(refused.value), str(refused.value)
    with pytest.raises(Refusal) as refused:
        set_report.report_sets(cfg, held.two, designs=("bench/bench_1",), store=held.store, **_SMALL)
    assert refused.value.field == "design", str(refused.value)
    assert asked == [] and len(held.store.list("diagnostic")) == before


def test_a_threshold_outside_0_to_1_is_refused_under_threshold(cfg, held, asked):
    """A threshold of 0, -0.1, 1.5, either infinity, not a number, or a truth value is refused under the threshold, and
    so is a confirming posterior named with no threshold, before anything is simulated; a threshold of 1 is taken."""
    for bad in (0, 0.0, -0.1, 1.5, math.inf, -math.inf, math.nan, True):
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


def test_designs_that_are_a_text_none_a_name_twice_or_not_a_name_are_refused_under_design(cfg, held, asked):
    """The designs given as a text, as no name, with a name twice, with a number or an empty text for a name, or with a
    name holding a backslash (a bench experiment's) are each refused under the design, saying why, before anything is
    simulated."""
    before = len(held.store.list("diagnostic"))
    for designs, words in (("spontaneous-pair", "got the text"), ((), "at least one experiment"),
                           (("bench", "spontaneous-pair", "bench"), "'bench' more than once"),
                           ((3,), "an experiment's name; got 3"), (("",), "an experiment's name; got ''"),
                           (("bench\\bench_1",), "a bench experiment's")):
        with pytest.raises(Refusal) as refused:
            set_report.report_sets(cfg, held.two, designs=designs, store=held.store, **_SMALL)
        assert refused.value.field == "design", (designs, refused.value.field)
        assert words in str(refused.value), (designs, str(refused.value))
    assert asked == [] and len(held.store.list("diagnostic")) == before


def test_the_report_record_is_a_sets_diagnostic_naming_its_posterior_prior_and_each_confirming_posterior(cfg, held,
                                                                                                        asked, caplog):
    """A report at the spontaneous pair with a threshold, confirmed by a posterior of x alone from the same prior: a
    diagnostic of the sets of recordings, variant "identifiability report", its results of the sets of recordings and
    so no earlier PRISM's record; its parents the posterior, its prior and the confirming posterior under
    "confirming_p", a key the store reads as a posterior's, so that the confirming posterior cannot be deleted while the
    report stands. The threshold is set between the narrowings with x and p and with x alone of a parameter x and p
    narrow further, read first with no threshold, so that a claim on p is made. The confirming posterior is read at the
    design's file of its own variables, at the same seed and sizes, and each claim's status is the confirmation's of
    the narrowing its own calibration reads there, each said in a line of its own. The principal directions are read
    from the draws' covariance against the prior's covariance at the design, the report's own, in that order."""
    one = one_variable_set_posterior(held.store, cfg, held.prior, name="one-confirming")
    first = set_report.report_sets(cfg, held.two, designs=("spontaneous-pair",), store=held.store, **_SMALL)
    (design,) = first.results["designs"]
    alone = {entry["name"]: entry["narrowing"] for entry in _subset(design, ("x",))["parameters"]}
    gaps = sorted((entry["narrowing"], alone[entry["name"]], entry["name"])
                  for entry in _subset(design, ("x", "p"))["parameters"]
                  if entry["narrowing"] is not None and alone[entry["name"]] is not None
                  and entry["narrowing"] < min(alone[entry["name"]], 1.0))
    assert gaps, "x and p narrow some parameter further than x alone, below 1"
    low, high, claimed = gaps[0]
    threshold = (low + min(high, 1.0)) / 2
    seen = []
    real = identifiability.generalised_directions

    def directions(posterior_cov, prior_cov, names):
        seen.append((posterior_cov, prior_cov))
        return real(posterior_cov, prior_cov, names)

    caplog.set_level("INFO", logger="core")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(set_report.identifiability, "generalised_directions", directions)
        loaded = set_report.report_sets(cfg, held.two, designs=("spontaneous-pair",), threshold=threshold,
                                        confirming=(one,), name="report", store=held.store, **_SMALL)
    said = [record.getMessage() for record in caplog.records if record.name == set_report.__name__]
    experiment = set_pass_rule.read_design(cfg, held.two, "spontaneous-pair")
    prior_cov = set_report._prior_covariance(cfg, set_calibration.row_draws(cfg, held.two, held.prior),
                                             set_calibration.design_of(cfg, held.two, experiment), seed=5)
    assert len(seen) == 2
    for posterior_cov, prior_given in seen:
        assert np.array_equal(prior_given, prior_cov)
        assert posterior_cov.shape == prior_cov.shape and np.allclose(posterior_cov, posterior_cov.T)
        assert not np.allclose(posterior_cov, prior_cov)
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
    narrowed = {entry["name"]: entry["narrowing"] for entry in calibration.results["parameters"]}
    claims = loaded.results["claims"]
    assert claimed in {claim["parameter"] for claim in claims}, (claimed, claims)
    unconfirmed = [{**claim, "status": "unconfirmed"} for claim in claims]
    assert claims == set_report.confirmations(unconfirmed, {"p": {"spontaneous-pair": narrowed}}, threshold)
    for claim in claims:
        assert claim["variable"] == "p"
        assert claim["status"] == ("not confirmed" if narrowed[claim["parameter"]] <= threshold else "confirmed")
        line = (f"the claim that p is needed for {claim['parameter']} (only pairs holding it reach {threshold:g}): "
                f"{claim['status']}")
        if claim["status"] == "not confirmed":
            line += " (a posterior trained without p reaches it at 'spontaneous-pair')"
        line = "[identifiability] " + line
        assert any(one == line + "." or one.startswith(line + "; ") for one in said), (line, said)
    settings = loaded.manifest.config
    assert (settings["threshold"], settings["confirming"], settings["designs"]) == (threshold, [one.id],
                                                                                    ["spontaneous-pair"])
    with pytest.raises(StoreError):
        held.store.delete("posterior", one.id)
    assert one.id in {row.id for row in held.store.list("posterior")}
    json.dumps(loaded.results, allow_nan=False)


def _fields(value):
    """The names ``value``, read back from its JSON, holds and the type of what each holds, a list's by the fields of its
    entries, each once."""
    if isinstance(value, dict):
        return {name: _fields(one) for name, one in value.items()}
    if isinstance(value, list):
        found = []
        for one in map(_fields, value):
            if one not in found:
                found.append(one)
        return found
    return type(value).__name__


def test_the_report_holds_each_parameters_prior_spread_and_every_other_number_of_it_is_as_before(cfg, held, asked,
                                                                                                 monkeypatch):
    """The report's coordinates hold each parameter's spread, the standard deviation of its coordinate over the truths
    the directions are solved against, beside which of them are read in their logs, as a map's record holds them. A
    report at two designs with a threshold a claim is made at, and the claim judged by a posterior of x alone, holds in
    all else what it held before: the same fields, and every number, to the bit, that of the same report read with the
    spreads taken out."""
    names, named = list(cfg.params_dict) + list(cfg.rescale_params), ("spontaneous-pair", "bench")

    def report(**asked_for) -> dict:
        read = set_report.report_sets(cfg, held.two, designs=named, store=held.store, **_SMALL, **asked_for)
        return json.loads(json.dumps(read.results))

    threads = torch.get_num_threads()
    torch.set_num_threads(1)                         # a sum's last bits follow the threads it is shared among
    try:
        narrowing = {variables: [{one["name"]: one["narrowing"] for one in _subset(design, variables)["parameters"]}
                                 for design in report()["designs"]] for variables in (("x", "p"), ("x",))}
        gaps = [(min(one[name] for one in narrowing["x", "p"]), min(1.0, *(one[name] for one in narrowing[("x",)])))
                for name in names]
        low, high = next((low, high) for low, high in gaps if low < high)
        claimed = {"threshold": (low + high) / 2, "confirming": (held.one,)}
        results = report(**claimed)
        designs = set_calibration.design_of(cfg, held.two, set_pass_rule.read_design(cfg, held.two, named[0]))
        prior_cov = set_report._prior_covariance(cfg, set_calibration.row_draws(cfg, held.two, held.prior), designs,
                                                 seed=5)
        monkeypatch.setattr(set_report, "_spreads", lambda *_args: {})
        without = report(**claimed)
    finally:
        torch.set_num_threads(threads)
    assert results["coordinates"].pop("spread") == {
        name: math.sqrt(prior_cov[at, at]) for at, name in enumerate(names)}
    assert without["coordinates"].pop("spread") == {} and results["claims"]
    assert _fields(results) == _BEFORE_SPREADS
    assert results == without


def test_a_design_whose_truths_have_another_spread_holds_its_own(cfg, held, asked, monkeypatch):
    """Where a design's longest recording has some time scales drawn again, its truths are spread otherwise than the
    first design's, and its directions are solved against them: that design holds its own spreads, and one whose truths
    are spread as the first design's are holds none."""
    real, t_scale = set_report._prior_covariance, len(cfg.params_dict) + int(cfg.rescale_idx["t_scale"])
    solved = []

    def covariance(*args, **kwargs):
        read = real(*args, **kwargs)
        if len(solved) == 1:
            read[t_scale] /= 2
            read[:, t_scale] /= 2
        solved.append(read)
        return read

    monkeypatch.setattr(set_report, "_prior_covariance", covariance)
    loaded = set_report.report_sets(cfg, held.two, designs=("spontaneous-pair", "largest", "bench"), store=held.store,
                                    **_SMALL)
    shared, (first, second, third) = loaded.results["coordinates"]["spread"], loaded.results["designs"]
    assert "spread" not in first and "spread" not in third
    assert second["spread"] == {**shared, "t_scale": pytest.approx(shared["t_scale"] / 2)}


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


# ── a narrowed posterior ─────────────────────────────────────────────────────────────────────────────────────────────
def test_a_narrowed_posteriors_prior_density_is_its_regions_less_the_logs_of_its_two_shares(cfg, held):
    """At a narrowed posterior's round's design, the prior's log density at a truth is the latent prior's inside the
    region and minus infinity outside, less the log of the share of the prior the region keeps and the log of the share
    of the rows inside it whose time scale keeps the round's longest recording inside the fine-step guard: the set
    trainer's own two shares (``RowDraws.region_shares``), measured on as many draws from a fixed seed. The guard
    stands in, past it every time scale above the median, so that the second share is well under 1."""
    narrowed = _narrowed(cfg, held.two, held.prior)
    draws = set_calibration.row_draws(cfg, narrowed, held.prior)
    assert draws.inside is not None
    with rng.seeded(3, _CPU):
        _nd, rescale = set_training.to_typed(draws.T(draws.latent.sample((4096,))), draws.names, draws.model_names)
    cut = float(rescale[:, draws.t_column].double().median())
    draws.past_the_guard = lambda t_scales, longest: t_scales.detach().to("cpu", torch.float32).double() > cut
    designs = set_calibration.design_of(cfg, narrowed, set_pass_rule.round_design(narrowed))
    assert designs.frames.tolist() == [[1500, 1500]]
    kept, share = draws.region_shares(_CPU, set_report.PRIOR_COVARIANCE_DRAWS)
    assert 0.2 < kept < 0.8 and 0.2 < share < 0.8, (kept, share)
    with rng.seeded(4, _CPU):
        latent = draws.latent.sample((64,))
    inside = set_training.inside_region(narrowed.region, latent)
    assert 0 < int(inside.sum()) < 64
    density = set_report.prior_log_density(draws, designs, latent, device=_CPU)
    assert density.dtype == torch.float64 and density.shape == (64,)
    assert bool((density[~inside] == -math.inf).all())
    expected = draws.inside.log_prob(latent).to(torch.float64) - math.log(kept) - math.log(share)
    assert torch.allclose(density[inside], expected[inside], rtol=0, atol=1e-4), (density, expected)


def test_a_narrowed_posterior_is_read_at_its_rounds_design_with_the_whole_set_alone(cfg, held, asked):
    """A narrowed posterior of x and p is read at its round's design alone, named "round", with x and p, at the
    calibration's own name and seed; x alone and p alone, which its round never drew, are listed not readable and
    nothing is simulated for them; its round drew that design every time, its share of designs drawn 1 and said to be
    the round's, not measured, and its record holds the consent it was read under; with no pair leaving a variable
    out, it makes no claim, every variable listed as not judged. Before anything is simulated: designs named for it
    are refused under the design; a confirming posterior named for it, saying it makes no claim to confirm, and a
    narrowed confirming posterior named for an amortized one, under the confirming posterior."""
    narrowed = _narrowed(cfg, held.two, held.prior)
    with pytest.raises(Refusal) as refused:
        set_report.report_sets(cfg, narrowed, designs=("spontaneous-pair",), store=held.store, **_SMALL)
    assert refused.value.field == "design" and "is narrowed" in str(refused.value), str(refused.value)
    with pytest.raises(Refusal) as refused:
        set_report.report_sets(cfg, narrowed, threshold=0.5, confirming=(held.one,), store=held.store, **_SMALL)
    assert refused.value.field == "confirm", str(refused.value)
    assert str(refused.value).startswith("The posterior 'two' is narrowed"), str(refused.value)
    assert "it makes no claim to confirm" in str(refused.value), str(refused.value)
    with pytest.raises(Refusal) as refused:
        set_report.report_sets(cfg, held.two, designs=("spontaneous-pair",), threshold=0.5,
                               confirming=(_narrowed(cfg, held.one, held.prior),), store=held.store, **_SMALL)
    assert refused.value.field == "confirm", str(refused.value)
    assert str(refused.value).startswith("The confirming posterior 'one' is narrowed"), str(refused.value)
    assert asked == []
    loaded = set_report.report_sets(cfg, narrowed, threshold=0.5, store=held.store, **_SMALL)
    (design,) = loaded.results["designs"]
    assert design["name"] == set_pass_rule.ROUND == "round"
    assert design["sha256"] == set_calibration.design_digest(set_pass_rule.round_design(narrowed))
    assert [one["variables"] for one in design["subsets"]] == [["x", "p"], ["x"], ["p"]]
    assert design["subsets"][1:] == [{"variables": ["x"], "readable": False}, {"variables": ["p"], "readable": False}]
    read = design["subsets"][0]
    assert read["readable"] is True and read["drawn_share"] == 1.0 and read["rarely_drawn"] is False
    assert read["drawn_share_of"] == "round"
    assert read["observations"]["simulated"] == 3
    assert asked == [(held.two.id, (True, True), set_calibration.CHECK, 5)]
    assert loaded.results["accepted"] == ["truncated"]
    assert loaded.manifest.config["designs"] == ["round"]
    assert loaded.results["not_judged"] == [{"variable": "x", "reason": "no readable pair leaves it out"},
                                            {"variable": "p", "reason": "no readable pair leaves it out"}]
    assert loaded.results["claims"] == []


def test_a_narrowed_posterior_of_position_alone_is_read_with_the_position_alone(cfg, held, asked):
    """A posterior of x and p narrowed around recordings of x alone is read at its round's design with x alone: x and p,
    and p alone, which its round never drew, are listed not readable and nothing is simulated for them, and its share of
    designs drawn is the round's, 1. No design was read with x and without it, so x is listed as not judged; nothing was
    read with p, and no claim is made of it or confirmed."""
    narrowed = _narrowed(cfg, held.two, held.prior, variables=("x",))
    with pytest.raises(Refusal) as refused:
        set_report.report_sets(cfg, narrowed, threshold=0.5, confirming=(held.one,), store=held.store, **_SMALL)
    assert refused.value.field == "confirm" and "it makes no claim to confirm" in str(refused.value), str(refused.value)
    assert asked == []
    loaded = set_report.report_sets(cfg, narrowed, threshold=0.5, store=held.store, **_SMALL)
    (design,) = loaded.results["designs"]
    assert design["name"] == "round"
    assert design["subsets"][0] == {"variables": ["x", "p"], "readable": False}
    assert design["subsets"][2] == {"variables": ["p"], "readable": False}
    read = design["subsets"][1]
    assert read["variables"] == ["x"] and read["readable"] is True and read["observations"]["read"] == 3
    assert (read["drawn_share"], read["drawn_share_of"], read["rarely_drawn"]) == (1.0, "round", False)
    assert len(read["parameters"]) == len(cfg.params_dict) + len(cfg.rescale_params)
    assert asked == [(held.two.id, (True, False), set_calibration.CHECK, 5)]
    assert loaded.results["claims"] == []
    assert loaded.results["not_judged"] == [{"variable": "x", "reason": "no readable pair leaves it out"}]
    json.dumps(loaded.results, allow_nan=False)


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
