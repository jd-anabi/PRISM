"""The pass rule of a set posterior (core/SBI/set_pass_rule.py): at each of its designs a calibration and a readable
predictive check, each writing its own record, and, at the spontaneous pair on a box of tier-1's twelve parameters, the
floor; read into one record of kind diagnostic that names each check's record.

WHAT THESE LOCK DOWN.
On the processor, the two checks standing in, each writing its record as the check writes its own:
    * a design passes only when its calibration's coverage holds and its predictive check passes, the four combinations
      each read, and the least coverage at 0.95 is the parameter's of least coverage there, with its line;
    * the floor is judged at the spontaneous pair alone, on a box of tier-1's twelve parameters (in any order, the
      temperature reported apart and no part of them) of an amortized posterior: a reading at the bar holds, one past
      it does not, and the bar is the module's named constant; at the bench design, or on a box lacking one of the
      twelve, it is reported and not judged;
    * the whole rule is stated only when every design of the posterior ran in the record: its three designs, in their
      order, for an amortized posterior; a design named alone is judged and the rule left unstated;
    * a rule read at any size smaller than its own is not full size, and its sizes are the checks' own full sizes;
    * a narrowed posterior is judged at its round's design alone, built from its region's recordings, and any design
      named for it is refused under the design before anything is checked;
    * each check writes its record, unnamed, in the order calibration then predictive check, design by design, all from
      one seed; the rule's record names the posterior, its prior and every check's record as its parents, under keys
      the store knows, so that no check it names is deleted under it; every refusal comes before any check runs;
    * a line names each check's record as it is written, before the next check runs, so that a rule that runs out of
      the card's memory at a later design leaves those written named;
    * each design is read from the file of the model's experiments named for it when it is of the posterior's variables
      and ranges, else from the one named after it that is, else made from the posterior's own experiment: a posterior
      of x alone reads the files it always read, whatever else is named after them, one of x and p their twins; a twin
      that cannot be read is skipped with a warning; an experiment that is none of the rule's three is read by its
      variables, and none, or two twins, refused under the design naming the files read;
    * a posterior of two variables is checked at each design with every subset of its variables its training drew,
      each check's record named under a key the store knows; a design passes only when it passes with every subset,
      the floor judged at the spontaneous pair with each, and the rule passes only when every design passes; one
      narrowed is checked with the variables its round's recordings record alone, one verdict.
On the card: a tiny pass rule of a fresh posterior at the spontaneous pair, 8 observations of 50 draws each and 2
predictive observations; one of a fresh posterior of two variables there, at the same sizes, with each subset its
training drew; and one of a tiny round's narrowed posterior, at the same sizes, judged at its round's design.

Everything is written to a store of the module's own; the models are registered from their files and taken out again.
"""
import itertools
import json
import logging
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from core import cli, config, experiments, registry, rng
from core.artifacts import Accept, ArtifactStore, render_lineage
from core.artifacts.store import _PARENT_KEYS, StoreError
from core.experiments import Box, Recording, read_experiment
from core.Helpers import file_manager
from core.refusals import Refusal
from core.SBI import (check_sets, design_draws, set_calibration, set_inference, set_pass_rule, set_predictive,
                      set_records, set_rounds, set_training, statistic_sets)
from core.SBI.set_encoder import flags_of
from core.SBI.set_inference import GivenRecording
from tests._fixtures import _prior_artifact, two_variable_set_posterior

_NAME = "HAIRBUNDLEGATINGSPRING3D"
_CPU = torch.device("cpu")
_GENERIC = (statistic_sets.choose("generic"),)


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
    """The typed 3D model over its own tier-1 box, the twelve parameters and the temperature T,
    on ``device``."""
    labels = config.VALID_LABELS[config.VALID_MODELS.index(_NAME)]
    hw = config.DeviceConfig(device=torch.device(device), dtype=torch.float32, batch_size=8)
    return cli.make_sim_config(_NAME, labels, registry.state_dep_drift(_NAME),
                               str(config.bounds_folder(_NAME) / "master_tier1.txt"), hw=hw)


@pytest.fixture(scope="module")
def cfg(models):
    return _config("cpu")


@pytest.fixture(scope="module")
def held(cfg, tmp_path_factory):
    """A set posterior of the hair bundle's development family, recordings of 1 to 10 s, reading the generic set without
    the learned part, its networks fresh, written with its prior in a store of its own."""
    store = ArtifactStore(tmp_path_factory.mktemp("set-pass-rule"))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    experiment = read_experiment(config.experiments_folder(_NAME) / "development.json")
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    n_params = len(cfg.params_dict) + len(cfg.rescale_params)
    shape = set_training.encoder_shape(experiment, _GENERIC, learned=False, n_params=n_params)
    with rng.seeded(5, _CPU):
        encoder, estimator = set_records.build_networks(shape, flags_of(_GENERIC), _CPU)
    encoder.seen_lo.fill_(-1e30)
    encoder.seen_hi.fill_(1e30)
    posterior = set_records.write_set_posterior(
        store, cfg, prior=prior, experiment=experiment, chosen=_GENERIC, learned=False, grid=grid, encoder=encoder,
        estimator=estimator, theta_mean=torch.zeros(n_params, dtype=torch.float64),
        theta_std=torch.ones(n_params, dtype=torch.float64), spread=None,
        training={"passes": 1, "stop": "max_passes", "batch_frames": 2 ** 17, "call_frames": 2 ** 19}, name="held")
    return SimpleNamespace(store=store, posterior=posterior, prior=prior, experiment=experiment)


@pytest.fixture(scope="module")
def two(cfg, held):
    """A set posterior of the hair bundle's development family of two variables, x kept in every design and p in half of
    them, recordings of 1 to 10 s, reading the generic set on each variable and the between set on the pair without the
    learned part, its networks fresh, written with the held posterior's prior to its store."""
    posterior, experiment = two_variable_set_posterior(held.store, cfg, held.prior, name="two")
    return SimpleNamespace(store=held.store, posterior=posterior, prior=held.prior, experiment=experiment)


def _narrowed_alike(held, variables=()):
    """The held posterior read as a narrowed one whose round was trained at a spontaneous recording of 1,000 frames and
    one of 10,000 under the experiment's tone, of the variables ``variables`` (every one for none): a region holding
    that design and those variables alone, nothing else of it read where it
    stands in, read under the consent to read a narrowed posterior."""
    (tone,) = held.experiment.conditions
    region = SimpleNamespace(design=({"condition": None, "frames": 1000},
                                     {"condition": set_inference.condition_record(tone), "frames": 10000}),
                             variables=tuple(variables))
    return replace(held.posterior, region=region, accepted=["truncated"])


# ── the two checks standing in ───────────────────────────────────────────────────────────────────────────────────────
class _Checks:
    """The calibration and the predictive check standing in on the processor, each writing its record, unnamed, as the
    check writes its own. ``failing`` names, design by design, a parameter whose every rank is 0, so that its coverage
    does not hold (every other's rank lies at the middle of its draws, which covers at every level); ``predictive``
    says, design by design, whether the predictive check passes (every observation flagged when not); ``spread`` the
    floor's reading at each design (0.5 for one not named) and ``names`` the parameters the calibration reads (the
    box's, in its order, when None). ``calls`` holds each call in its order: the check, the design and its keywords."""

    def __init__(self, held, *, failing=None, predictive=None, spread=None, names=None):
        # Each table is read by the design's name and the variables the check reads, as a tuple, first, and then by
        # the design's name alone.
        self.held = held
        self.failing, self.predictive, self.spread = dict(failing or {}), dict(predictive or {}), dict(spread or {})
        self.names = names
        self.calls = []

    def install(self, monkeypatch):
        monkeypatch.setattr(set_calibration, "calibrate_sets", self.calibrate)
        monkeypatch.setattr(set_predictive, "predictive_check_sets", self.check)
        monkeypatch.setattr(set_pass_rule.torch.cuda, "is_available", lambda: True)
        return self

    @staticmethod
    def _read(table: dict, design, kwargs: dict, default):
        variables = kwargs.get("variables")
        if variables is not None and (design.name, tuple(variables)) in table:
            return table[(design.name, tuple(variables))]
        return table.get(design.name, default)

    def calibrate(self, cfg, posterior, design, **kwargs):
        self.calls.append(("calibration", design, dict(kwargs)))
        observations, n_samples, seed = kwargs["observations"], kwargs["n_samples"], kwargs["seed"]
        names = list(self.names or (list(cfg.params_dict) + list(cfg.rescale_params)))
        ranks = torch.full((observations, len(names)), n_samples // 2, dtype=torch.int64)
        failing = self._read(self.failing, design, kwargs, None)
        if failing is not None:
            ranks[:, names.index(failing)] = 0
        spreads = torch.full((observations, len(names)), 0.5, dtype=torch.float64)
        results = {"mode": "sets", "check": "calibration",
                   "design": set_calibration.design_record(design), "seed": seed,
                   **set_calibration.calibration_results(names, ranks, spreads, n_samples=n_samples,
                                                         simulated=observations, redrawn=0,
                                                         redrawn_as=set_calibration.redrawn_key(posterior),
                                                         temperatures=cfg.assumed_params),
                   "in_distribution": set_calibration.in_distribution_shares([], posterior.spread is not None)}
        results["floor"]["spread"] = self._read(self.spread, design, kwargs, 0.5)
        if set_inference.narrowed_region(posterior) is not None:
            results["accepted"] = set_inference.accepted_of(posterior)
        store = kwargs["store"]
        with store.create("calibration", cfg, note=kwargs.get("note", "")) as w:
            file_manager.atomic_write_text(w.payload("results.json"), json.dumps(results, indent=2, allow_nan=False))
            w.parents = {"posterior": posterior.id, "prior": self.held.prior.id}
            w.config.update({"observations": observations, "n_samples": n_samples, "seed": seed})
            w.body = {"results": results}
        return store.load_calibration(w.id)

    def check(self, cfg, posterior, **kwargs):
        design = kwargs["design"]
        self.calls.append(("predictive", design, dict(kwargs)))
        observations, seed = kwargs["observations"], kwargs["seed"]
        passing = self._read(self.predictive, design, kwargs, True)
        variables = len(kwargs.get("variables") or ("x",))
        recordings = len(design.recordings) * variables
        tests = (set_predictive.count_tests(len(design.recordings)) if variables == 1
                 else set_predictive.count_tests(len(design.recordings), variables))
        draws = set_predictive.DRAWS_A_TEST * tests
        p = 0.5 if passing else 1 / (draws + 1)
        entries = [{"observation": number, "p_values": [[p] * 3] * recordings, "left_out": [[0] * 3] * recordings,
                    "read": [[draws] * 3] * recordings, "reachable": [[True] * 3] * recordings, "draws": draws,
                    "redrawn": 0, "past_the_guard": 0, "drawn_again": 0, "smallest": p, "corrected": p * tests,
                    "flagged": not passing} for number in range(1, observations + 1)]
        flagged = 0 if passing else observations
        results = {"mode": "sets", "check": "predictive",
                   "design": set_calibration.design_record(design),
                   "observation": None, "seed": seed, "draws": draws, "tests": tests, "level": set_predictive.LEVEL,
                   "statistics": {"names": list(set_predictive.STATISTICS),
                                  "spectrum_run": set_predictive.SPECTRUM_RUN,
                                  "amplitude_bins": set_predictive.AMPLITUDE_BINS,
                                  "increment_bins": set_predictive.INCREMENT_BINS, "span": set_predictive.SPAN,
                                  "lags": list(set_predictive.LAGS)},
                   "observations": {"simulated": observations, "read": observations, "left_out": 0,
                                    set_calibration.redrawn_key(posterior): 0},
                   "per_observation": entries, "flagged": flagged, "unreachable": 0,
                   "passes": flagged <= set_predictive.PASS_SHARE * observations, "references": None,
                   "figures": {"first": 1, "most_flagged": 1}}
        if set_inference.narrowed_region(posterior) is not None:
            results["accepted"] = set_inference.accepted_of(posterior)
        store = kwargs["store"]
        with store.create("calibration", cfg, note=kwargs.get("note", "")) as w:
            file_manager.atomic_write_text(w.payload("results.json"), json.dumps(results, indent=2, allow_nan=False))
            w.parents = {"posterior": posterior.id, "prior": self.held.prior.id}
            w.config.update({"observations": observations, "draws": draws, "seed": seed, "references": True})
            w.body = {"results": results}
        return store.load_calibration(w.id)


_SMALL = {"observations": 8, "n_samples": 50, "predictive_observations": 2, "seed": 3}


def _entry(rule, name: str) -> dict:
    (entry,) = [entry for entry in rule.results["designs"] if entry["name"] == name]
    return entry


# ── a design's verdict ───────────────────────────────────────────────────────────────────────────────────────────────
def test_a_design_passes_only_when_its_calibration_and_its_predictive_check_pass(cfg, held, monkeypatch):
    """At the bench design, where the floor is not judged, each of the four combinations of a calibration whose coverage
    holds or not and a predictive check that passes or not: the design passes only when both do. The least coverage at
    0.95 is the parameter's of least coverage there, with its line: ``lam``'s, whose every rank is 0, when its coverage
    does not hold. A design named alone leaves the whole rule unstated."""
    for coverage, predictive in itertools.product((True, False), repeat=2):
        checks = _Checks(held, failing={} if coverage else {"bench": "lam"},
                         predictive={"bench": predictive}).install(monkeypatch)
        rule = set_pass_rule.pass_rule_sets(cfg, held.posterior, design="bench", store=held.store, **_SMALL)
        (entry,) = rule.results["designs"]
        assert entry["name"] == "bench" and [call[0] for call in checks.calls] == ["calibration", "predictive"]
        assert (entry["coverage_holds"], entry["predictive_passes"]) == (coverage, predictive)
        assert entry["passes"] == (coverage and predictive), (coverage, predictive)
        assert entry["flagged"] == (0 if predictive else 2) and entry["predictive_read"] == 2
        assert entry["floor"]["judged"] is False and entry["floor"]["holds"] is None
        least = entry["least_coverage"]
        calibration = held.store.load_calibration(entry["calibration"]).results
        at = {parameter["name"]: next(one for one in parameter["coverage"] if one["level"] == 0.95)
              for parameter in calibration["parameters"]}
        if coverage:
            first = next(iter(at))
            assert (least["parameter"], least["coverage"]) == (first, 1.0), least
        else:
            assert (least["parameter"], least["coverage"]) == ("lam", 0.0), least
        assert least["level"] == 0.95 and least["line"] == at[least["parameter"]]["line"]
        assert rule.results["passes"] is None


def test_the_floor_is_judged_at_two_recordings_on_a_tier_1_box_alone(cfg, held, monkeypatch):
    """The floor is judged at the spontaneous pair on a box of tier-1's twelve parameters, here with the temperature T
    beside them, reported apart and no part of the twelve: a reading of 0.69 holds and the design passes; 0.6901 does
    not, and the design fails though both checks pass. The twelve in another order, without T, are judged too, the
    temperature None. At the bench design the floor is reported, not judged, whatever its reading, and so it is on a
    box lacking ``lam``. The bar is the module's named constant: raised, the reading past the old bar holds."""
    assert (set_pass_rule.FLOOR_DESIGN, set_pass_rule.FLOOR_BAR) == ("spontaneous-pair", 0.69)
    assert len(set_pass_rule.TIER_1) == len(set(set_pass_rule.TIER_1)) == 12 and "T" not in set_pass_rule.TIER_1
    assert set(set_pass_rule.TIER_1) | {"T"} == set(cfg.params_dict) | set(cfg.rescale_params)
    twelve = list(reversed(set_pass_rule.TIER_1))
    no_lam = [name for name in cfg.params_dict if name != "lam"] + list(cfg.rescale_params)
    for design, names, spread, judged, holds, temperature in (
            ("spontaneous-pair", None, 0.69, True, True, 0.5),
            ("spontaneous-pair", None, 0.6901, True, False, 0.5),
            ("spontaneous-pair", twelve, 0.69, True, True, None),
            ("bench", None, 0.9, False, None, 0.5),
            ("spontaneous-pair", no_lam, 0.9, False, None, 0.5)):
        _Checks(held, spread={design: spread}, names=names).install(monkeypatch)
        rule = set_pass_rule.pass_rule_sets(cfg, held.posterior, design=design, store=held.store, **_SMALL)
        (entry,) = rule.results["designs"]
        floor = entry["floor"]
        assert (floor["spread"], floor["judged"], floor["holds"]) == (spread, judged, holds), (design, names, floor)
        assert floor["bar"] == set_pass_rule.FLOOR_BAR and floor["temperature"] == temperature, floor
        assert entry["coverage_holds"] and entry["predictive_passes"]
        assert entry["passes"] == (holds is not False), (design, spread)
    monkeypatch.setattr(set_pass_rule, "FLOOR_BAR", 0.7)
    _Checks(held, spread={"spontaneous-pair": 0.6901}).install(monkeypatch)
    rule = set_pass_rule.pass_rule_sets(cfg, held.posterior, design="spontaneous-pair", store=held.store, **_SMALL)
    floor = _entry(rule, "spontaneous-pair")["floor"]
    assert (floor["bar"], floor["holds"]) == (0.7, True)


def test_the_whole_rule_is_stated_only_when_every_design_ran(cfg, held, monkeypatch):
    """With no design named, an amortized posterior is checked at the three designs, in their order, and the rule
    passes when every design does, failing when one does not (the largest design's predictive check failing here); a
    design named alone is checked alone, and the rule is left unstated, None, though that design passes. A name that is
    no design of the rule's is refused under the design before anything is checked."""
    checks = _Checks(held).install(monkeypatch)
    rule = set_pass_rule.pass_rule_sets(cfg, held.posterior, store=held.store, **_SMALL)
    assert [entry["name"] for entry in rule.results["designs"]] == list(set_pass_rule.DESIGNS)
    assert [(check, design.name) for check, design, _kwargs in checks.calls] == [
        (check, name) for name in set_pass_rule.DESIGNS for check in ("calibration", "predictive")]
    assert all(entry["passes"] for entry in rule.results["designs"]) and rule.results["passes"] is True
    _Checks(held, predictive={"largest": False}).install(monkeypatch)
    rule = set_pass_rule.pass_rule_sets(cfg, held.posterior, store=held.store, **_SMALL)
    assert [entry["passes"] for entry in rule.results["designs"]] == [True, True, False]
    assert rule.results["passes"] is False
    _Checks(held).install(monkeypatch)
    rule = set_pass_rule.pass_rule_sets(cfg, held.posterior, design="spontaneous-pair", store=held.store, **_SMALL)
    assert [entry["name"] for entry in rule.results["designs"]] == ["spontaneous-pair"]
    assert _entry(rule, "spontaneous-pair")["passes"] is True and rule.results["passes"] is None
    checks = _Checks(held).install(monkeypatch)
    before = len(held.store.list("calibration")), len(held.store.list("diagnostic"))
    for name in ("development", "bench/bench_1", ""):
        with pytest.raises(Refusal) as refused:
            set_pass_rule.pass_rule_sets(cfg, held.posterior, design=name, store=held.store, **_SMALL)
        assert refused.value.field == "design", (name, refused.value.field, str(refused.value))
        assert all(one in str(refused.value) for one in set_pass_rule.DESIGNS), str(refused.value)
    assert checks.calls == [] and (len(held.store.list("calibration")), len(held.store.list("diagnostic"))) == before


def test_a_rule_read_at_smaller_sizes_is_not_full_size(cfg, held, monkeypatch):
    """The rule's sizes are the checks' own full sizes, 1,000 observations of 1,000 draws for the calibration and 100
    observations for the predictive check, its defaults, handed to each check as they are: read at them, the record is
    full size; read with any one of them smaller, it is not."""
    assert (set_pass_rule.CALIBRATION_OBSERVATIONS, set_pass_rule.CALIBRATION_DRAWS,
            set_pass_rule.PREDICTIVE_OBSERVATIONS) == (set_calibration.OBSERVATIONS, set_calibration.N_SAMPLES,
                                                       set_predictive.OBSERVATIONS) == (1000, 1000, 100)
    import inspect
    defaults = {name: parameter.default
                for name, parameter in inspect.signature(set_pass_rule.pass_rule_sets).parameters.items()}
    assert (defaults["observations"], defaults["n_samples"], defaults["predictive_observations"], defaults["design"],
            defaults["seed"], defaults["device"]) == (1000, 1000, 100, None, None, "cuda")
    checks = _Checks(held).install(monkeypatch)
    rule = set_pass_rule.pass_rule_sets(cfg, held.posterior, design="bench", seed=3, store=held.store)
    assert rule.results["full_size"] is True
    (_c, _d, calibration), (_p, _e, predictive) = checks.calls
    assert (calibration["observations"], calibration["n_samples"], predictive["observations"]) == (1000, 1000, 100)
    for smaller in ({"observations": 999}, {"n_samples": 50}, {"predictive_observations": 2}):
        _Checks(held).install(monkeypatch)
        rule = set_pass_rule.pass_rule_sets(cfg, held.posterior, design="bench", seed=3, store=held.store, **smaller)
        assert rule.results["full_size"] is False, smaller
        assert {key: rule.settings[key] for key in smaller} == smaller


def test_a_narrowed_posterior_is_judged_at_its_rounds_design_alone(cfg, held, monkeypatch):
    """A narrowed posterior, its round trained at a spontaneous recording of 1 s and a tone of 10 s, is checked with no
    design named at that design alone, built from its region: the experiment's own, named for the round, its
    recordings the region's in their order and its conditions those they are under. The rule is stated by that design
    alone, the floor reported and not judged, and the record holds the consent the posterior was read under. Any design
    named for it, a design of the rule's among them, is refused under the design before anything is checked."""
    posterior = _narrowed_alike(held)
    checks = _Checks(held).install(monkeypatch)
    rule = set_pass_rule.pass_rule_sets(cfg, posterior, store=held.store, **_SMALL)
    (entry,) = rule.results["designs"]
    assert entry["name"] == set_pass_rule.ROUND == "round"
    designs = {design.name for _check, design, _kwargs in checks.calls}
    assert designs == {"round"} and [call[0] for call in checks.calls] == ["calibration", "predictive"]
    (_check, design, _kwargs) = checks.calls[0]
    assert [(recording.condition, recording.length) for recording in design.recordings] == [(None, 1.0),
                                                                                            ("tone", 10.0)]
    assert design.conditions == held.experiment.conditions and design.frame_interval == held.experiment.frame_interval
    assert entry["floor"]["judged"] is False and entry["floor"]["holds"] is None
    assert entry["passes"] is True and rule.results["passes"] is True
    assert rule.results["accepted"] == ["truncated"]
    checks = _Checks(held).install(monkeypatch)
    before = len(held.store.list("calibration")), len(held.store.list("diagnostic"))
    for name in set_pass_rule.DESIGNS + ("round",):
        with pytest.raises(Refusal) as refused:
            set_pass_rule.pass_rule_sets(cfg, posterior, design=name, store=held.store, **_SMALL)
        assert refused.value.field == "design" and "narrowed" in str(refused.value), str(refused.value)
    assert checks.calls == [] and (len(held.store.list("calibration")), len(held.store.list("diagnostic"))) == before


def test_each_check_writes_its_record_and_the_rule_names_them(cfg, held, monkeypatch):
    """With no design named, six check records are written, unnamed, a calibration and then a predictive check at each
    design, every check handed the same seed, the card and the rule's note; then the rule's record, of kind diagnostic,
    its body the four parts the store fixes, ``sets`` and ``pass rule``, its settings copied into its configuration, its
    results the rule's alone with a copy in results.json. Its parents are the posterior, the prior and each check's
    record, under keys the store knows as a calibration's: the store refuses to delete a check the rule names. A seed
    of None is drawn once, recorded, and handed to every check."""
    before = {kind: len(held.store.list(kind)) for kind in ("calibration", "diagnostic")}
    checks = _Checks(held).install(monkeypatch)
    rule = set_pass_rule.pass_rule_sets(cfg, held.posterior, name="the-rule", note="by hand", store=held.store,
                                        **_SMALL)
    assert {kind: len(held.store.list(kind)) - before[kind] for kind in before} == {"calibration": 6, "diagnostic": 1}
    for check, design, kwargs in checks.calls:
        assert (kwargs["seed"], kwargs["device"], kwargs["note"], kwargs.get("name", "")) == (3, "cuda", "by hand", "")
        assert kwargs["store"] is held.store
    manifest = rule.manifest
    assert (manifest.kind, manifest.name, manifest.note) == ("diagnostic", "the-rule", "by hand")
    assert set(manifest.body) == {"diagnostic", "variant", "settings", "results"}
    assert (rule.diagnostic, rule.variant) == ("sets", "pass rule")
    assert rule.settings == {"designs": list(set_pass_rule.DESIGNS), "observations": 8, "n_samples": 50,
                             "predictive_observations": 2, "seed": 3}
    assert {key: manifest.config[key] for key in rule.settings} == rule.settings
    results = rule.results
    assert json.loads((rule.path / "results.json").read_text(encoding="utf-8")) == results
    assert set(results) == {"mode", "what", "full_size", "seed", "designs", "never_driven", "passes"}
    assert results["never_driven"] == []
    assert (results["mode"], results["what"], results["full_size"], results["seed"]) == ("sets", "set pass rule",
                                                                                         False, 3)
    parents = {"posterior": held.posterior.id, "prior": held.prior.id}
    for entry in results["designs"]:
        calibration = held.store.load_calibration(entry["calibration"])
        predictive = held.store.load_calibration(entry["predictive"])
        assert (calibration.results["check"], predictive.results["check"]) == ("calibration", "predictive")
        assert calibration.results["design"] == predictive.results["design"] == {
            key: entry[key] for key in ("name", "sha256", "text")}
        assert entry["same_as"] is None
        assert calibration.name == predictive.name == ""
        parents[set_pass_rule.parent_key("calibration", entry["name"])] = calibration.id
        parents[set_pass_rule.parent_key("predictive", entry["name"])] = predictive.id
    assert manifest.parents == parents
    assert set(parents) - {"posterior", "prior"} <= set(_PARENT_KEYS["calibration"])
    assert {set_pass_rule.parent_key(check, name) for check in set_pass_rule.CHECKS
            for name in set_pass_rule.DESIGNS + (set_pass_rule.ROUND,)} == set(_PARENT_KEYS["calibration"])
    first = results["designs"][0]
    with pytest.raises(StoreError):
        held.store.delete("calibration", first["calibration"])
    assert held.store.load_calibration(first["calibration"]).id == first["calibration"]
    json.dumps(results, allow_nan=False)
    checks = _Checks(held).install(monkeypatch)
    rule = set_pass_rule.pass_rule_sets(cfg, held.posterior, design="bench", observations=8, n_samples=50,
                                        predictive_observations=2, store=held.store)
    seeds = {kwargs["seed"] for _check, _design, kwargs in checks.calls}
    assert seeds == {rule.results["seed"]} == {rule.settings["seed"]} and isinstance(rule.results["seed"], int)


def test_each_check_record_is_named_as_it_is_written(cfg, held, monkeypatch, caplog):
    """As each check writes its record, a line names it, its check, its design and its kind and id, before the next
    check runs: a card that runs out of memory at the last design's predictive check leaves every record written before
    it named, though the rule writes no record of its own."""
    checks = _Checks(held).install(monkeypatch)
    calibrate, check = checks.calibrate, checks.check
    before = {row.id for row in held.store.list("calibration")}
    named, order = [], []

    def written():
        return [row.id for row in held.store.list("calibration") if row.id not in before]

    def said():
        return " ".join(record.getMessage() for record in caplog.records if record.name == set_pass_rule.__name__)

    def calibrated(cfg_, posterior, design, **kwargs):
        named.append(all(f"calibration {ref}" in said() for ref in written()))
        made = calibrate(cfg_, posterior, design, **kwargs)
        order.append(made.id)
        return made

    def checked(cfg_, posterior, **kwargs):
        named.append(all(f"calibration {ref}" in said() for ref in written()))
        if kwargs["design"].name == set_pass_rule.DESIGNS[-1]:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")
        made = check(cfg_, posterior, **kwargs)
        order.append(made.id)
        return made

    monkeypatch.setattr(set_calibration, "calibrate_sets", calibrated)
    monkeypatch.setattr(set_predictive, "predictive_check_sets", checked)
    caplog.set_level(logging.INFO, logger="core")
    rules = len(held.store.list("diagnostic"))
    with pytest.raises(torch.cuda.OutOfMemoryError):
        set_pass_rule.pass_rule_sets(cfg, held.posterior, store=held.store, **_SMALL)
    assert len(held.store.list("diagnostic")) == rules
    assert sorted(order) == sorted(written()) and len(order) == 5 and named == [True] * 6, (order, named)
    lines = said()
    for (check_words, design), ref in zip(((words, name) for name in set_pass_rule.DESIGNS
                                           for words in ("calibration", "predictive check")), order):
        assert f"the {check_words} at the design '{design}' is written as calibration {ref}." in lines, (
            check_words, design, ref, lines)


def test_every_refusal_is_made_before_anything_is_checked(cfg, held, monkeypatch):
    """Too few observations, draws or predictive observations, each under its own key; a device that is not a card; a
    seed out of range; a name that is taken; a design the posterior cannot be checked at; a prior that cannot be read,
    under the posterior; and no card: each refused before either check runs or anything is written."""
    checks = _Checks(held).install(monkeypatch)
    taken = set_pass_rule.pass_rule_sets(cfg, held.posterior, design="bench", name="taken", store=held.store,
                                         **_SMALL)
    checks.calls.clear()
    before = len(held.store.list("calibration")), len(held.store.list("diagnostic"))
    unreadable = replace(held.posterior, manifest=replace(held.posterior.manifest,
                                                          parents={**held.posterior.manifest.parents,
                                                                   "prior": "nowhere"}))
    shorter = replace(held.posterior, family=replace(held.posterior.family, length=experiments.Box(1.0, 2.0, "log")))
    for knobs, posterior, field in ((dict(observations=0), held.posterior, "observations"),
                                    (dict(n_samples=0), held.posterior, "n_samples"),
                                    (dict(predictive_observations=0), held.posterior, "predictive_observations"),
                                    (dict(device="cpu"), held.posterior, "device"),
                                    (dict(seed=-1), held.posterior, "seed"),
                                    (dict(name=taken.name), held.posterior, "name"),
                                    ({}, shorter, "design"),
                                    ({}, unreadable, "posterior")):
        given = {**_SMALL, "design": "bench", **knobs}
        with pytest.raises(Refusal) as refused:
            set_pass_rule.pass_rule_sets(cfg, posterior, store=held.store, **given)
        assert refused.value.field == field, (knobs, refused.value.field, str(refused.value))
    monkeypatch.setattr(set_pass_rule.torch.cuda, "is_available", lambda: False)
    with pytest.raises(Refusal) as refused:
        set_pass_rule.pass_rule_sets(cfg, held.posterior, design="bench", store=held.store, **_SMALL)
    assert refused.value.field == "device"
    assert checks.calls == [] and (len(held.store.list("calibration")), len(held.store.list("diagnostic"))) == before


# ── the designs' twins and the subsets ───────────────────────────────────────────────────────────────────────────────
#: What an entry holds of a design's checks with one set of variables, as the rule has always written it; beside them
#: the design's own entry holds its text and the earlier design it is read as.
_ONE_VARIABLE_ENTRY = {"name", "sha256", "calibration", "predictive", "coverage_holds", "least_coverage", "floor",
                       "flagged", "predictive_read", "predictive_passes", "passes"}


def test_the_twin_of_each_design_is_the_file_whose_channels_are_the_posteriors(cfg, held, two, monkeypatch):
    """Of the model's experiments named for a design or named after it, the one whose channels, each its name, its
    expression, its scale and its offset, in their order, are the posterior's: a posterior of x alone reads the files it
    always read, ``spontaneous-pair.json``, ``bench.json`` and ``largest.json``, and one of x and p their twins,
    ``spontaneous-pair-two.json`` and the others. One of x recorded with another measurement noise reads the same
    recordings, made for it, so that a record's text states the noise that was simulated. The rule of a posterior of x
    alone hands each check the design read from that file, the variables x alone, and writes each design's entry as it
    always did, with the design's text."""
    folder = config.experiments_folder(_NAME)
    for design in set_pass_rule.DESIGNS:
        assert set_pass_rule.read_design(cfg, held.posterior, design) == read_experiment(folder / f"{design}.json")
        assert set_pass_rule.read_design(cfg, two.posterior, design) == read_experiment(folder / f"{design}-two.json")
    (x,) = held.posterior.experiment.channels
    noisy = replace(held.posterior, experiment=replace(held.posterior.experiment, channels=(replace(x, noise=3.0),)))
    made, bench = set_pass_rule.read_design(cfg, noisy, "bench"), read_experiment(folder / "bench.json")
    assert made.channels == noisy.experiment.channels and made != bench
    assert (made.conditions, made.recordings) == (bench.conditions, bench.recordings)
    checks = _Checks(held).install(monkeypatch)
    rule = set_pass_rule.pass_rule_sets(cfg, held.posterior, design="bench", store=held.store, **_SMALL)
    assert [(check, design.name, tuple(kwargs["variables"])) for check, design, kwargs in checks.calls] == [
        ("calibration", "bench", ("x",)), ("predictive", "bench", ("x",))]
    assert checks.calls[0][1] == read_experiment(folder / "bench.json")
    (entry,) = rule.results["designs"]
    assert set(entry) == _ONE_VARIABLE_ENTRY | {"text", "same_as"} and entry["name"] == "bench"
    assert set(rule.manifest.parents) == {"posterior", "prior", "calibration_bench", "predictive_bench"}


def test_a_design_with_no_twin_or_two_is_refused_naming_the_files(cfg, held, two, monkeypatch, tmp_path):
    """A folder of experiments holding no file for a design that is none of the rule's three whose variables are the
    posterior's, or two twins that are, is refused under the design, naming each file read: a posterior of x and p where
    ``usual.json`` records x alone; one of x alone where ``usual-two.json`` records x and p; one of x and p where
    ``usual-two.json`` and ``usual-copy.json`` both record them, naming both. Those three open by naming the design, and
    say that the observed variables are not the posterior's. A folder with no file named for the design at all is
    refused under the design, naming it, and so is one whose file named for it cannot be read, each in the reader's own
    words. One of the rule's three needs no file: the same files, named for the bench design, leave the posterior its
    set made from its own experiment, which the rule checks it at."""
    folder = config.experiments_folder(_NAME)
    texts = {name: (folder / f"{name}.json").read_text(encoding="utf-8") for name in ("bench", "bench-two")}
    monkeypatch.setattr(set_pass_rule.config, "experiments_folder", lambda model: tmp_path)

    def holding(files: dict, name: str):
        for one in tmp_path.iterdir():
            one.unlink()
        for ending, text in files.items():
            (tmp_path / f"{name}{ending}.json").write_text(text, encoding="utf-8")

    for files, posterior, named in (({"": texts["bench"]}, two.posterior, ["usual.json"]),
                                    ({"-two": texts["bench-two"]}, held.posterior, ["usual-two.json"]),
                                    ({"": texts["bench"], "-two": texts["bench-two"],
                                      "-copy": texts["bench-two"]}, two.posterior,
                                     ["usual-copy.json", "usual-two.json"]),
                                    ({}, held.posterior, ["usual"]),
                                    ({"": "{ not an experiment"}, held.posterior, ["usual.json"])):
        holding(files, "usual")
        with pytest.raises(Refusal) as refused:
            set_pass_rule.read_design(cfg, posterior, "usual")
        said = str(refused.value)
        assert refused.value.field == "design" and all(name in said for name in named), (files.keys(), said)
        mismatched = files.get("") == texts["bench"] or "-two" in files
        assert said.startswith("The design 'usual' is read from ") == mismatched, (files.keys(), said)
        assert ("whose observed variables are those the posterior " in said) == mismatched, (files.keys(), said)
        assert "channel" not in said, (files.keys(), said)
        holding(files, "bench")
        made = check_sets.made("bench", posterior.experiment)
        assert set_pass_rule.read_design(cfg, posterior, "bench") == made, files.keys()
        checks = _Checks(held).install(monkeypatch)
        set_pass_rule.pass_rule_sets(cfg, posterior, design="bench", store=held.store, **_SMALL)
        assert all(design == made for _check, design, _kwargs in checks.calls) and checks.calls, files.keys()


def test_a_design_whose_only_twin_cannot_be_read_is_refused_naming_it_with_why(cfg, held, two, monkeypatch, tmp_path):
    """A posterior of x and p whose one twin of a design is there and cannot be read, a comma lost from it, is told of
    that twin and of what is wrong in it, beside the files that were read and are not of its variables, and not only that
    of the files read none is: with the file named for the design there, and without it. Two that cannot be read are each
    named. With a twin that can be read among them nothing is refused."""
    folder = config.experiments_folder(_NAME)
    texts = {name: (folder / f"{name}.json").read_text(encoding="utf-8") for name in ("bench", "bench-two")}
    monkeypatch.setattr(set_pass_rule.config, "experiments_folder", lambda model: tmp_path)
    broken = texts["bench-two"].replace(",", "", 1)

    def refused_with(**files) -> str:
        for one in tmp_path.iterdir():
            one.unlink()
        for name, text in files.items():
            (tmp_path / f"{name}.json").write_text(text, encoding="utf-8")
        with pytest.raises(Refusal) as refused:
            set_pass_rule.read_design(cfg, two.posterior, "usual")
        assert refused.value.field == "design"
        return str(refused.value)

    def why(name: str) -> str:
        with pytest.raises(experiments.ExperimentRefusal) as unread:
            read_experiment(tmp_path / f"{name}.json")
        (problem,) = unread.value.problems
        return problem.message

    said = refused_with(**{"usual": texts["bench"], "usual-two": broken})
    assert "of the files read ('usual.json'), none is" in said, said
    assert "'usual-two.json', named after it, cannot be read" in said and why("usual-two").rstrip(".") in said, said
    said = refused_with(**{"usual-two": broken})
    assert "of the files read" not in said, said
    assert "'usual-two.json', named after it, cannot be read" in said and why("usual-two").rstrip(".") in said, said
    said = refused_with(**{"usual": texts["bench"], "usual-two": broken, "usual-again": "{ not an experiment"})
    assert all(f"'{name}.json', named after it, cannot be read" in said for name in ("usual-again", "usual-two")), said
    (tmp_path / "usual-third.json").write_text(texts["bench-two"], encoding="utf-8")
    assert set_pass_rule.read_design(cfg, two.posterior, "usual").name == "usual-third"


def test_the_file_named_for_a_design_is_read_first_and_a_twin_that_cannot_be_read_is_skipped(cfg, held, two,
                                                                                            monkeypatch, tmp_path,
                                                                                            caplog):
    """The file named for a design is read when its channels are the posterior's, whatever else is named after it: a
    posterior of x alone is checked at ``bench.json`` beside a ``bench-slow.json`` that records x alone too, and
    beside a ``bench-broken.json`` that cannot be read, which is then never read at all. Only when the file named for
    the design is not the posterior's are its twins read: a twin that cannot be read is skipped, a warning record
    naming it, and the one twin whose channels are the posterior's is read, so that a posterior of x and p is checked
    at ``bench-two.json`` beside ``bench-broken.json``."""
    folder = config.experiments_folder(_NAME)
    texts = {name: (folder / f"{name}.json").read_text(encoding="utf-8") for name in ("bench", "bench-two")}
    monkeypatch.setattr(set_pass_rule.config, "experiments_folder", lambda model: tmp_path)
    caplog.set_level(logging.INFO, logger="core")

    def holding(**files):
        for one in tmp_path.iterdir():
            one.unlink()
        for name, text in files.items():
            (tmp_path / f"{name}.json").write_text(text, encoding="utf-8")

    def warned():
        return [record.getMessage() for record in caplog.records
                if record.name in (set_pass_rule.__name__, check_sets.__name__) and record.levelno == logging.WARNING]

    broken = "{ not an experiment"
    for files, at, posterior, read, skipped in (
            ({"bench": texts["bench"], "bench-slow": texts["bench"], "bench-two": texts["bench-two"]}, held,
             held.posterior, "bench", False),
            ({"bench": texts["bench"], "bench-broken": broken, "bench-two": texts["bench-two"]}, held,
             held.posterior, "bench", False),
            ({"bench": texts["bench"], "bench-broken": broken, "bench-two": texts["bench-two"]}, two,
             two.posterior, "bench-two", True)):
        holding(**files)
        caplog.clear()
        checks = _Checks(at).install(monkeypatch)
        rule = set_pass_rule.pass_rule_sets(cfg, posterior, design="bench", store=at.store, **_SMALL)
        assert {design.name for _check, design, _kwargs in checks.calls} == {read}, (sorted(files), read)
        assert rule.results["designs"][0]["name"] == "bench"
        said = warned()
        if skipped:
            assert len(said) == 1 and "bench-broken.json" in said[0] and "bench" in said[0], said
        else:
            assert said == [], (sorted(files), said)


def test_a_posterior_of_two_variables_is_read_at_each_design_with_every_subset_its_training_drew(cfg, two,
                                                                                                  monkeypatch):
    """A posterior of x, kept in every design, and p, kept in half, is checked at each design, read from its twin, with
    each subset its training drew, x and p and then x alone: a calibration and then a predictive check for each, each
    handed its subset. Each design's entry names its twin, the subsets each with its own entry and records, and reads
    as the subset that decides it, here x and p, every subset passing. The rule's record names every check's record,
    x alone's under the key a posterior of one variable's would be, x and p's under its design and its variables, each
    a key the store knows as a calibration's: each record named is one the rule depends on, which cannot be deleted
    under it, and the rule's lineage follows every one."""
    checks = _Checks(two).install(monkeypatch)
    rule = set_pass_rule.pass_rule_sets(cfg, two.posterior, name="the-rule-of-two", store=two.store, **_SMALL)
    subsets = [("x", "p"), ("x",)]
    assert experiments.drawn_subsets(two.posterior.experiment) == tuple(subsets)
    assert [(check, design.name, tuple(kwargs["variables"])) for check, design, kwargs in checks.calls] == [
        (check, f"{name}-two", subset) for name in set_pass_rule.DESIGNS for subset in subsets
        for check in set_pass_rule.CHECKS]
    assert set_pass_rule.parent_key("calibration", "bench", ("x",)) == set_pass_rule.parent_key(
        "calibration", "bench") == "calibration_bench"
    assert set_pass_rule.parent_key("predictive", "bench", ("x", "p")) == "predictive_bench@x+p"
    results = rule.results
    assert results["passes"] is True and [entry["name"] for entry in results["designs"]] == list(set_pass_rule.DESIGNS)
    parents = {"posterior": two.posterior.id, "prior": two.prior.id}
    for entry in results["designs"]:
        name = entry["name"]
        assert entry["experiment"] == f"{name}-two" and entry["variables"] == ["x", "p"] and entry["passes"] is True
        assert [one["variables"] for one in entry["subsets"]] == [["x", "p"], ["x"]]
        assert {key: entry[key] for key in _ONE_VARIABLE_ENTRY} == {key: entry["subsets"][0][key]
                                                                   for key in _ONE_VARIABLE_ENTRY}
        for one in entry["subsets"]:
            assert one["floor"]["judged"] is (name == set_pass_rule.FLOOR_DESIGN), (name, one["variables"])
            calibration = two.store.load_calibration(one["calibration"])
            assert calibration.results["design"]["name"] == f"{name}-two"
            parents[set_pass_rule.parent_key("calibration", name, tuple(one["variables"]))] = one["calibration"]
            parents[set_pass_rule.parent_key("predictive", name, tuple(one["variables"]))] = one["predictive"]
    assert rule.manifest.parents == parents and len(parents) == 2 + 2 * 2 * 3
    lineage = render_lineage(two.store, "diagnostic", rule.id)
    assert "names no artifact kind" not in lineage, lineage
    for key, ref in parents.items():
        assert f"{key}={ref}" in lineage and f"[{ref}]  created " in lineage, key
        if key in ("posterior", "prior"):
            continue
        assert ("diagnostic", rule.id, rule.name) in two.store.dependents("calibration", ref), key
        with pytest.raises(StoreError):
            two.store.delete("calibration", ref)
    json.dumps(results, allow_nan=False)


@pytest.mark.parametrize("variables", [("x", "p"), ("x",)], ids=["both", "position-alone"])
def test_a_narrowed_posterior_of_two_variables_is_judged_with_its_rounds_variables_alone(cfg, two, monkeypatch,
                                                                                         variables):
    """A posterior of x and p narrowed around recordings of both, or of x alone, is judged at its round's design with
    those variables alone: one calibration and one predictive check, one subset in its entry, one verdict, each check's
    record named under a key the store knows."""
    posterior = _narrowed_alike(two, variables)
    checks = _Checks(two).install(monkeypatch)
    rule = set_pass_rule.pass_rule_sets(cfg, posterior, store=two.store, **_SMALL)
    assert [(check, design.name, tuple(kwargs["variables"])) for check, design, kwargs in checks.calls] == [
        ("calibration", "round", variables), ("predictive", "round", variables)]
    (entry,) = rule.results["designs"]
    assert entry["variables"] == list(variables) and [one["variables"] for one in entry["subsets"]] == [list(variables)]
    assert entry["passes"] is True and rule.results["passes"] is True and rule.results["accepted"] == ["truncated"]
    assert entry["floor"]["judged"] is False
    ending = "@x+p" if len(variables) == 2 else ""
    assert rule.manifest.parents == {"posterior": posterior.id, "prior": two.prior.id,
                                     f"calibration_round{ending}": entry["calibration"],
                                     f"predictive_round{ending}": entry["predictive"]}
    assert "names no artifact kind" not in render_lineage(two.store, "diagnostic", rule.id)
    _Checks(two, failing={("round", variables): "lam"}).install(monkeypatch)
    failed = set_pass_rule.pass_rule_sets(cfg, posterior, store=two.store, **_SMALL)
    assert failed.results["passes"] is False


def test_the_rule_passes_only_when_every_design_passes_with_every_subset(cfg, two, monkeypatch):
    """A design of a posterior of two variables passes only when it passes with every subset its training drew, and
    reads as the first subset that fails it: x alone's coverage not holding at the bench design fails that design, its
    entry x alone's; x and p's predictive check failing at the largest fails that one, its entry x and p's; the floor
    is judged at the spontaneous pair with each subset, so a reading past its bar with x alone fails that design though
    x and p's holds. The rule passes only when every design passes with every subset."""
    for failing, predictive, spread, failed, deciding in (
            ({}, {}, {}, None, None),
            ({("bench-two", ("x",)): "lam"}, {}, {}, "bench", ["x"]),
            ({}, {("largest-two", ("x", "p")): False}, {}, "largest", ["x", "p"]),
            ({}, {}, {("spontaneous-pair-two", ("x",)): 0.6901}, "spontaneous-pair", ["x"])):
        _Checks(two, failing=failing, predictive=predictive, spread=spread).install(monkeypatch)
        rule = set_pass_rule.pass_rule_sets(cfg, two.posterior, store=two.store, **_SMALL)
        results = rule.results
        assert results["passes"] is (failed is None), failed
        for entry in results["designs"]:
            if entry["name"] != failed:
                assert entry["passes"] is True and all(one["passes"] for one in entry["subsets"]), entry["name"]
                continue
            assert entry["passes"] is False and entry["variables"] == deciding, entry
            (one,) = [one for one in entry["subsets"] if one["variables"] == deciding]
            assert one["passes"] is False and entry["calibration"] == one["calibration"]
            assert [other["passes"] for other in entry["subsets"] if other is not one] == [True]
        floor = _entry(rule, set_pass_rule.FLOOR_DESIGN)
        assert [one["floor"]["holds"] for one in floor["subsets"]] == (
            [True, False] if failed == "spontaneous-pair" else [True, True])


# ── on the card ──────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_a_tiny_pass_rule_runs_on_the_card(held):
    """The fresh posterior read back on the card and judged at the spontaneous pair alone: 8 observations of 50 draws
    each for the calibration, 2 for the predictive check. Each check writes its record, and the rule's names them; the
    floor is judged on the tier-1 box, the design's verdict is its checks' and the floor's, the rule is left unstated,
    and the record is not full size."""
    card = _config("cuda")
    posterior = set_records.load_set_posterior(held.store, card, held.posterior.id)
    rule = set_pass_rule.pass_rule_sets(card, posterior, design="spontaneous-pair", observations=8, n_samples=50,
                                        predictive_observations=2, seed=3, store=held.store)
    results = rule.results
    assert (rule.diagnostic, rule.variant, results["what"]) == ("sets", "pass rule", "set pass rule")
    assert results["full_size"] is False and results["passes"] is None and results["seed"] == 3
    (entry,) = results["designs"]
    calibration = held.store.load_calibration(entry["calibration"]).results
    predictive = held.store.load_calibration(entry["predictive"]).results
    assert (calibration["observations"]["simulated"], calibration["n_samples"]) == (8, 50)
    assert predictive["observations"]["simulated"] == 2 and predictive["seed"] == calibration["seed"] == 3
    assert entry["coverage_holds"] == calibration["passes"] and entry["predictive_passes"] == predictive["passes"]
    assert entry["flagged"] == predictive["flagged"]
    floor = entry["floor"]
    assert floor["judged"] is True and floor["spread"] == calibration["floor"]["spread"]
    assert floor["holds"] == (floor["spread"] is not None and floor["spread"] <= set_pass_rule.FLOOR_BAR)
    assert entry["passes"] == (entry["coverage_holds"] and entry["predictive_passes"] and floor["holds"])
    assert rule.manifest.parents == {"posterior": posterior.id, "prior": held.prior.id,
                                     "calibration_spontaneous-pair": entry["calibration"],
                                     "predictive_spontaneous-pair": entry["predictive"]}
    json.dumps(results, allow_nan=False)


@pytest.mark.gpu
def test_a_tiny_pass_rule_of_two_variables_runs_on_the_card(two):
    """The fresh posterior of x and p read back on the card and judged at the spontaneous pair alone, read from its
    twin, with each subset its training drew, x and p and then x alone: 8 observations of 50 draws each for each
    calibration, 2 for each predictive check, whose tests are three a recording and variable read. Each check writes
    its record, holding the variables it read, and the rule's names them; the floor is judged on the tier-1 box with
    each subset, the design passes only when it passes with both, and the rule is left unstated."""
    card = _config("cuda")
    posterior = set_records.load_set_posterior(two.store, card, two.posterior.id)
    rule = set_pass_rule.pass_rule_sets(card, posterior, design="spontaneous-pair", observations=8, n_samples=50,
                                        predictive_observations=2, seed=3, store=two.store)
    results = rule.results
    assert results["full_size"] is False and results["passes"] is None and results["seed"] == 3
    (entry,) = results["designs"]
    assert (entry["name"], entry["experiment"]) == ("spontaneous-pair", "spontaneous-pair-two")
    assert [one["variables"] for one in entry["subsets"]] == [["x", "p"], ["x"]]
    parents = {"posterior": posterior.id, "prior": two.prior.id}
    for one in entry["subsets"]:
        calibration = two.store.load_calibration(one["calibration"])
        predictive = two.store.load_calibration(one["predictive"])
        assert calibration.manifest.config["variables"] == predictive.manifest.config["variables"] == one["variables"]
        assert (calibration.results["observations"]["simulated"], calibration.results["n_samples"]) == (8, 50)
        assert predictive.results["observations"]["simulated"] == 2
        assert predictive.results["tests"] == set_predictive.count_tests(2, len(one["variables"]))
        assert one["coverage_holds"] == calibration.results["passes"]
        assert one["predictive_passes"] == predictive.results["passes"]
        floor = one["floor"]
        assert floor["judged"] is True and floor["spread"] == calibration.results["floor"]["spread"]
        assert one["passes"] == (one["coverage_holds"] and one["predictive_passes"] and floor["holds"])
        parents[set_pass_rule.parent_key("calibration", "spontaneous-pair", tuple(one["variables"]))] = (
            one["calibration"])
        parents[set_pass_rule.parent_key("predictive", "spontaneous-pair", tuple(one["variables"]))] = (
            one["predictive"])
    assert entry["passes"] == all(one["passes"] for one in entry["subsets"])
    assert rule.manifest.parents == parents
    json.dumps(results, allow_nan=False)


def _a_narrowed_posterior(cfg, store):
    """A tiny training of the development family cut to recordings of 1 to 2 s (a pass of 64 rows, a validation of 32,
    two passes), a simulated observation at a design of a spontaneous recording and a tone of 1 s, and a round of two
    passes on it, all in ``store``: the round's posterior and the prior."""
    experiment = read_experiment(config.experiments_folder(_NAME) / "development.json")
    experiment = replace(experiment, recordings=tuple(replace(one, length=1.0) for one in experiment.recordings),
                         family=replace(experiment.family, length=Box(1.0, 2.0, "log")))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    tiny = dict(pass_rows=64, validation_rows=32, max_passes=2, batch_frames=2 ** 17, call_frames=2 ** 19)
    parent = set_training.train_sets(cfg, prior, experiment, seed=11, store=store, **tiny)
    card = _config("cuda")
    loaded = set_records.load_set_posterior(store, card, parent.id)
    (tone,) = experiment.conditions
    design = replace(experiment, name="design", recordings=(Recording(None, 1.0), Recording(tone.name, 1.0)))
    designs = set_calibration.design_of(card, loaded, design)
    simulated = set_calibration.simulated_observations(
        card, loaded, set_records.load_training_prior(store, card, prior.id), designs, count=1, name="observation",
        seed=5, device="cuda")
    traces = {}
    for group in simulated.batch.groups:
        raw = (group.traces[:, 0].double() * torch.exp(group.log_scale[:, 0].double())[:, None]
               + group.offset[:, 0].double()[:, None])
        traces.update(zip(group.slot.tolist(), raw))
    observed = []
    for slot, recording in enumerate(design.recordings):
        frames = int(traces[slot].shape[0])
        given = GivenRecording(f"simulated recording {slot + 1}", recording.condition, design.frame_interval)
        observed.append(set_inference.Observed(
            given=given, label=f"Recording {slot + 1}", trace=traces[slot],
            condition=None if recording.condition is None else tone, frames=frames,
            length=frames * design.frame_interval, file={"path": given.path, "sha256": None}))
    ref = set_inference.write_set_observation(store, card, design, observed, width=loaded.encoder.width,
                                              truth=simulated.physical[0].double())
    observation = set_inference.load_set_observation(store, card, ref)
    narrowed = set_rounds.round_sets(cfg, parent, prior, observation, seed=12, store=store, **tiny)
    return narrowed, prior


@pytest.mark.gpu
def test_a_tiny_pass_rule_of_a_narrowed_posterior_runs_on_the_card(cfg, tmp_path):
    """A tiny round's narrowed posterior read back on the card, with the consent, and judged with no design named: 8
    observations of 50 draws each for the calibration, 2 for the predictive check, at its round's design alone, whose
    recordings are the round's. Its one entry is at that design and names its two checks' records, which the rule's
    record names as its parents; the rule is stated, for every design the posterior has ran; the record is not full
    size; the floor is reported, not judged, and the record holds the consent it was read under."""
    store = ArtifactStore(tmp_path / "Artifacts")
    narrowed, prior = _a_narrowed_posterior(cfg, store)
    card = _config("cuda")
    posterior = set_records.load_set_posterior(store, card, narrowed.id, accept=Accept(truncated=True))
    rule = set_pass_rule.pass_rule_sets(card, posterior, observations=8, n_samples=50, predictive_observations=2,
                                        seed=3, store=store)
    results = rule.results
    (entry,) = results["designs"]
    assert entry["name"] == set_pass_rule.ROUND == "round"
    assert results["passes"] is not None and results["passes"] == entry["passes"]
    assert results["full_size"] is False and results["accepted"] == ["truncated"]
    assert entry["floor"]["judged"] is False and entry["floor"]["holds"] is None
    calibration = store.load_calibration(entry["calibration"]).results
    predictive = store.load_calibration(entry["predictive"]).results
    assert (calibration["observations"]["simulated"], calibration["n_samples"]) == (8, 50)
    assert predictive["observations"]["simulated"] == 2
    assert entry["coverage_holds"] == calibration["passes"] and entry["predictive_passes"] == predictive["passes"]
    assert rule.manifest.parents == {"posterior": posterior.id, "prior": prior.id,
                                     "calibration_round": entry["calibration"],
                                     "predictive_round": entry["predictive"]}
    json.dumps(results, allow_nan=False)
