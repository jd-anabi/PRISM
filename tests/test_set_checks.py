"""The step check at half the step and the use of each part of the input (core/SBI/set_checks.py), two checks of a set
posterior, each written as a record of kind diagnostic.

WHAT THESE LOCK DOWN.
On the processor:
    * the step check's classifier stops on its held-out part, a tenth of the half it is trained on, when the held-out
      loss has not improved for five epochs, keeping its best weights; on one set of representations split in two it
      is within three binomial errors of chance at least 19 times in 20 seeds, and it tells a shifted set apart;
    * the paired difference of two readings is over the observations both of whose readings are finite, the second
      less the first: its mean, its standard error and whether it lies beyond three of them, an observation either of
      whose readings is not finite left out and counted;
    * the step check, for the typed 3D model on its master box and a set posterior of its development family cut to
      recordings of 1 to 2 s, its networks fresh, its observations made up: the truths, the keys and the starts are
      drawn once, the guard read at half the step, and simulated at half the step and at the step; an observation none
      of whose recordings is finite at either step is left out and counted, and so is a log density that is not
      finite; the record holds what the module names, in its results;
    * the use of each part of the input, its rows and networks standing in: each part's mean, its loss as read and
      each part's rise; of an average, each member read on the same held-out and stand-in rows, drawn and simulated
      once, with its own means, its truths in its own coordinates, and its loss and rises recorded by its place and
      its id; of one training, the record it always held, which reads as the first member of an average reads;
    * each check refuses before anything is drawn: too few observations or rows, each with its own default, a device
      that is not a card, a seed out of range and a design outside the posterior's family;
    * a set posterior that chooses one set twice is written and read back, its two choices two parts named apart, each
      replaced changing only its own numbers where they are read;
    * of a posterior of two variables, the step check draws and simulates at the design's rows keeping the variables
      named, its settings holding them, a subset its training never drew refused before anything is drawn; and the
      input use draws its rows as the training draws them, each row keeping x and p or x alone, and names each
      variable's whole a part beside the parts of its own; of one narrowed around recordings of x alone, both checks
      keep x alone, and no part of p's, or of the pair's, is among those whose use is read.
On the card: a tiny step check and input use of the fresh posterior, 8 observations at a design of a spontaneous
recording and a tone, and 64 rows of each draw; and a tiny input use of an average of it and a second training, 64 rows
of each draw read by each member.

Everything is written to the suites' temp store or a store of the module's own; the models are registered from their
files and taken out again.
"""
import contextlib
import hashlib
import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import cli, config, experiments, registry, rng
from core.artifacts import ArtifactStore
from core.experiments import Box, Recording, read_experiment
from core.refusals import Refusal
from core.SBI import (design_draws, hybrid, set_average, set_calibration, set_checks, set_records, set_rounds,
                      set_training, statistic_sets)
from core.SBI.set_encoder import flags_of
from core.SBI.set_simulation import SetBatch, SetGroup
from tests._fixtures import _prior_artifact, made_up_set_batch, two_variable_set_posterior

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


def _experiment(lo: float = 1.0, hi: float = 2.0):
    """The typed 3D model's development experiment, x recorded with a measurement noise of 0.5 nm, its family's
    recordings ``lo`` to ``hi`` seconds long and its own recordings ``lo`` long."""
    experiment = read_experiment(config.experiments_folder(_NAME) / "development.json")
    (channel,) = experiment.channels
    return replace(experiment, channels=(replace(channel, noise=0.5),),
                   recordings=tuple(replace(recording, length=lo) for recording in experiment.recordings),
                   family=replace(experiment.family, length=Box(lo, hi, "log")))


def _design(experiment, *recordings):
    """A design of ``experiment``'s: its recordings ``recordings``, each its condition's name (None for a spontaneous
    one) and its length in seconds, its conditions those of the experiment's its recordings name."""
    named = {condition for condition, _length in recordings}
    kept = tuple(condition for condition in experiment.conditions if condition.name in named)
    return replace(experiment, name="design", conditions=kept,
                   recordings=tuple(Recording(condition, length) for condition, length in recordings))


@pytest.fixture(scope="module")
def held(cfg, tmp_path_factory):
    """A set posterior of the development family cut to recordings of 1 to 2 s, reading the generic set and the
    learned part, its networks fresh, written with its prior in a store of its own; its training block holds the
    frames of a batch and of a call."""
    store = ArtifactStore(tmp_path_factory.mktemp("set-checks"))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    experiment = _experiment()
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    n_params = len(cfg.params_dict) + len(cfg.rescale_params)
    shape = set_training.encoder_shape(experiment, _GENERIC, learned=True, n_params=n_params)
    with rng.seeded(5, _CPU):
        encoder, estimator = set_records.build_networks(shape, flags_of(_GENERIC), _CPU)
    encoder.seen_lo.fill_(-1e30)
    encoder.seen_hi.fill_(1e30)
    posterior = set_records.write_set_posterior(
        store, cfg, prior=prior, experiment=experiment, chosen=_GENERIC, learned=True, grid=grid, encoder=encoder,
        estimator=estimator, theta_mean=torch.zeros(n_params, dtype=torch.float64),
        theta_std=torch.ones(n_params, dtype=torch.float64), spread=None,
        training={"passes": 1, "stop": "max_passes", "batch_frames": 2 ** 17, "call_frames": 2 ** 19}, name="held")
    return SimpleNamespace(store=store, posterior=posterior, prior=prior, experiment=experiment)


@pytest.fixture(scope="module")
def two(cfg, tmp_path_factory):
    """A set posterior of the development family of two variables, x kept in every design and p in half of them, cut
    to recordings of 1 to 2 s, reading the generic set on each variable and the between set on the pair, its networks
    fresh, written with its prior in a store of its own."""
    store = ArtifactStore(tmp_path_factory.mktemp("set-checks-two"))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    posterior, experiment = two_variable_set_posterior(store, cfg, prior, lo=1.0, hi=2.0)
    return SimpleNamespace(store=store, posterior=posterior, prior=prior, experiment=experiment)


def _narrowed_to(cfg, two, variables):
    """The posterior of x and p read as a narrowed one whose round was trained at two spontaneous recordings of 1,500
    frames of the variables ``variables``, inside a region that holds every row."""
    n = len(cfg.params_dict) + len(cfg.rescale_params)
    region = set_rounds.SetRegion(axes=torch.eye(n, dtype=torch.float64), lo=[-1e6], hi=[1e6],
                                  theta_mean=two.posterior.theta_mean, theta_std=two.posterior.theta_std, level=0.999,
                                  n_directions=1, parent=two.posterior.id, observation_digest="ab" * 8,
                                  design=({"condition": None, "frames": 1500},) * 2,
                                  prior_fingerprint=two.prior.fingerprint, variables=variables)
    return replace(two.posterior, region=region, accepted=["truncated"])


# ── the classifier and the paired difference ─────────────────────────────────────────────────────────────────────────
def test_the_classifier_stops_on_its_held_out_part_and_is_at_chance_on_one_set_split_in_two():
    """One set of representations split in two, the first half read as at the step and the second as at half of it,
    400 pairs of 8 numbers: the classifier is trained on half the pairs, a tenth of that half held out (180 pairs
    fitted, 20 held out), and scored on the other half, both ways, 800 representations scored. Each way stops when its
    held-out loss has not improved for five epochs, its best weights kept: its epochs are its best epoch and five. Its
    accuracy is within three binomial errors of 0.5 at least 19 times in 20 seeds, the line it is past chance at
    0.5 + 3 sqrt(0.25 / 800); a set shifted by 1 in each number it tells apart, past chance."""
    within = 0
    for seed in range(20):
        drawn = torch.randn((800, 8), generator=torch.Generator().manual_seed(1_000 + seed))
        told = set_checks.told_apart(drawn[:400], drawn[400:], seed=seed)
        assert (told["pairs"], told["scored"], told["left_out"]) == (400, 800, 0)
        assert told["line"] == 0.5 + 3 * math.sqrt(0.25 / 800)
        assert told["accuracy"] == told["right"] / 800 and told["past_chance"] == (told["accuracy"] > told["line"])
        within += abs(told["accuracy"] - 0.5) <= 3 * math.sqrt(0.25 / 800)
        assert len(told["ways"]) == 2
        for way in told["ways"]:
            assert (way["fitted"], way["held_out"], way["scored"]) == (180, 20, 400), way
            assert way["stopped"] == "patience" and way["epochs"] == way["best_epoch"] + set_checks.PATIENCE, way
            assert way["best_epoch"] >= 1 and math.isfinite(way["held_out_loss"]), way
    assert within >= 19, within
    drawn = torch.randn((800, 8), generator=torch.Generator().manual_seed(999))
    told = set_checks.told_apart(drawn[:400], drawn[400:] + 1.0, seed=0)
    assert told["past_chance"] and told["accuracy"] > 0.75, told["accuracy"]
    with pytest.raises(ValueError):
        set_checks.told_apart(drawn[:3], drawn[400:403], seed=0)


def test_the_paired_difference_and_its_error_are_over_the_observations():
    """The second reading less the first, for each observation both of whose readings are finite: their count, the
    count left out, their mean, its standard error (their standard deviation over the square root of their count),
    the mean in those errors, and whether it lies beyond three of them. Two finite observations at least give an
    error; one gives none."""
    first = torch.tensor([1.0, 2.0, math.nan, 4.0, 5.0, -math.inf, 3.0], dtype=torch.float64)
    second = torch.tensor([1.5, 2.5, 3.0, 3.0, 6.0, 1.0, 3.5], dtype=torch.float64)
    got = set_checks.paired_difference(first, second)
    differences = np.array([0.5, 0.5, -1.0, 1.0, 0.5])
    error = differences.std(ddof=1) / math.sqrt(5)
    assert (got["observations"], got["left_out"]) == (5, 2)
    assert got["mean"] == pytest.approx(differences.mean(), rel=1e-12)
    assert got["standard_error"] == pytest.approx(error, rel=1e-12)
    assert got["errors"] == pytest.approx(differences.mean() / error, rel=1e-12) and got["beyond"] is False
    far = set_checks.paired_difference(first, second + 10.0)
    assert far["mean"] == pytest.approx(differences.mean() + 10.0, rel=1e-12) and far["beyond"] is True
    assert far["standard_error"] == pytest.approx(error, rel=1e-9)
    lone = set_checks.paired_difference(first[:1], second[:1])
    assert lone["observations"] == 1 and lone["mean"] == 0.5
    assert lone["standard_error"] is None and lone["errors"] is None and lone["beyond"] is None
    none = set_checks.paired_difference(first[2:3], second[2:3])
    assert none["observations"] == 0 and none["left_out"] == 1 and none["mean"] is None
    json.dumps([got, far, lone, none], allow_nan=False)


# ── the step check on the processor ──────────────────────────────────────────────────────────────────────────────────
def _made_up(posterior, drawn, step_divisor: int, unreadable: int) -> set_calibration.Simulated:
    """Observations of ``drawn`` simulated at ``step_divisor``, made up on the processor: two recordings of 1,500 frames
    each, finite but for the row ``unreadable``'s, both of whose recordings are not; each divisor's frames its own."""
    rows = drawn.rows
    generator = torch.Generator().manual_seed(20 + step_divisor)
    width = sum(len(one.columns) for one in posterior.sets)
    count = rows.count
    row = torch.arange(count).repeat_interleave(2)
    finite = row != unreadable
    statistics = torch.randn((2 * count, width), generator=generator)
    statistics[~finite] = math.nan
    group = SetGroup(frames=1500, row=row, slot=torch.tensor([0, 1] * count),
                     traces=torch.randn((2 * count, 1, 1500), generator=generator),
                     drive=torch.zeros((2 * count, 1, 1500)), statistics=statistics,
                     offset=torch.zeros((2 * count, 1)), log_scale=torch.zeros((2 * count, 1)),
                     kept=torch.ones((2 * count, 1), dtype=torch.bool), finite=finite)
    batch = SetBatch(groups=(group,), designs=rows.designs, rows=count)
    return set_calibration.Simulated(rows=rows, physical=torch.zeros((count, 1)), batch=batch,
                                     tags=design_draws.tag_features(rows.designs, posterior.family),
                                     readable=set_calibration.readable_rows(batch), redrawn=drawn.redrawn)


def test_a_step_check_leaves_out_and_counts_what_it_cannot_read(cfg, held, monkeypatch):
    """Eight observations at a design of two spontaneous recordings of 1.5 s, their truths, keys and starts drawn once,
    the guard read at half the step, then simulated at half the step and at the step (made up here): the second at
    half the step and the fifth at the step have no finite recording and are left out and counted; the seventh's log
    density at each step is not finite, and is left out of the paired difference and counted. The record, of kind
    diagnostic, its parents the posterior and the prior it was trained from, names the check the sets' step check,
    holds its settings and, in its results, what the module names: the design by its name and its file's digest, the
    seed, the divisor, the observations, the classifier's reading of the six read, and the paired difference of the
    five whose log densities are finite."""
    posterior = held.posterior
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    asked = []
    real_drawn = set_calibration.drawn_observations

    def drawn_observations(c, p, prior, designs, **kwargs):
        asked.append(("drawn", prior.id, kwargs["count"], kwargs["name"], kwargs["seed"], kwargs["step_divisor"]))
        return real_drawn(c, p, prior, designs, **{**kwargs, "device": _CPU})

    def simulated_at(c, p, drawn, *, device, step_divisor=1):
        asked.append(("simulated", step_divisor, str(device)))
        return _made_up(p, drawn, step_divisor, unreadable=1 if step_divisor == 2 else 4)

    real_loss = posterior.estimator.loss

    def loss(theta, condition):
        out = real_loss(theta, condition).clone()
        out[6] = math.nan
        return out

    monkeypatch.setattr(set_calibration, "drawn_observations", drawn_observations)
    monkeypatch.setattr(set_calibration, "simulated_at", simulated_at)
    monkeypatch.setattr(posterior.estimator, "loss", loss)
    monkeypatch.setattr(set_checks.torch.cuda, "is_available", lambda: True)
    loaded = set_checks.step_check_sets(cfg, posterior, design, observations=8, seed=5, store=held.store,
                                        name="stepped")
    assert asked == [("drawn", held.prior.id, 8, "step", 5, 2), ("simulated", 2, "cuda"), ("simulated", 1, "cuda")]
    manifest = loaded.manifest
    assert manifest.kind == "diagnostic" and manifest.name == "stepped"
    assert manifest.parents == {"posterior": posterior.id, "prior": held.prior.id}
    assert set(manifest.body) == {"diagnostic", "variant", "settings", "results"}
    assert (loaded.diagnostic, loaded.variant) == ("sets", "step")
    assert loaded.settings == {"design": "design", "observations": 8, "seed": 5, "variables": ["x"]}
    assert manifest.config["observations"] == 8 and manifest.config["seed"] == 5
    results = loaded.results
    text = experiments.experiment_text(design)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert set(results) == {"mode", "what", "design", "seed", "step_divisor", "observations", "recordings_not_finite",
                            "classifier", "log_density"}
    assert (results["mode"], results["what"], results["seed"], results["step_divisor"]) == ("sets", "set step", 5, 2)
    assert results["design"] == {"name": "design", "sha256": digest, "text": text}
    assert results["observations"] == {"simulated": 8, "read": 6, "left_out": 2, "time_scales_redrawn": 0,
                                       "time_scales_redrawn_at_the_step": 0}
    assert results["recordings_not_finite"] == {"step": 2, "half": 2}
    told = results["classifier"]
    assert (told["pairs"], told["scored"], told["left_out"]) == (6, 12, 0)
    assert told["line"] == pytest.approx(0.5 + 3 * math.sqrt(0.25 / 12))
    density = results["log_density"]
    assert (density["observations"], density["left_out"]) == (5, 1) and math.isfinite(density["mean"])
    assert json.loads((loaded.path / "results.json").read_text(encoding="utf-8")) == results
    json.dumps(results, allow_nan=False)


def test_the_step_check_takes_the_designs_subset(cfg, two, monkeypatch):
    """A posterior of two variables, x kept in every design and p in half of them, its step check at a design of two
    spontaneous recordings of 1.5 s with x alone named: its truths are drawn at the design's rows keeping x and hiding
    p, simulated there at both steps (made up here as the simulation reduces its own, p put to 0), and its settings,
    in the record and its configuration, hold the variables read, x alone. With none named, every row keeps both, and
    the settings hold both. p alone, which leaves out x, kept in every design of the family, is refused under the
    variables drawn before anything is drawn or written."""
    design = _design(two.experiment, (None, 1.5), (None, 1.5))
    asked, simulated = [], []
    real_drawn = set_calibration.drawn_observations

    def drawn_observations(c, p, prior, designs, **kwargs):
        asked.append(designs)
        return real_drawn(c, p, prior, designs, **{**kwargs, "device": _CPU})

    def simulated_at(c, p, drawn, *, device, step_divisor=1):
        batch = made_up_set_batch(p, drawn.rows.designs, torch.Generator().manual_seed(20 + step_divisor))
        simulated.append((step_divisor, drawn.rows.designs.kept.clone()))
        return set_calibration.Simulated(rows=drawn.rows, physical=set_calibration.physical_of(c, drawn.rows),
                                         batch=batch, tags=design_draws.tag_features(drawn.rows.designs, p.family),
                                         readable=set_calibration.readable_rows(batch), redrawn=drawn.redrawn)

    monkeypatch.setattr(set_calibration, "drawn_observations", drawn_observations)
    monkeypatch.setattr(set_calibration, "simulated_at", simulated_at)
    monkeypatch.setattr(set_checks.torch.cuda, "is_available", lambda: True)
    alone = _narrowed_to(cfg, two, ("x",))
    for posterior, given, kept, read in ((two.posterior, {"variables": ("x",)}, [True, False], ["x"]),
                                         (two.posterior, {}, [True, True], ["x", "p"]),
                                         (alone, {}, [True, False], ["x"])):
        asked.clear()
        simulated.clear()
        loaded = set_checks.step_check_sets(cfg, posterior, design, observations=4, seed=5, store=two.store,
                                            **given)
        (designs,) = asked
        assert designs.variables == ("x", "p") and designs.kept.tolist() == [kept], given
        assert [divisor for divisor, _kept in simulated] == [2, 1], given
        assert all(one.tolist() == [kept] * 4 for _divisor, one in simulated), given
        assert loaded.settings == {"design": "design", "observations": 4, "seed": 5, "variables": read}, given
        assert loaded.manifest.config["variables"] == read, given
    asked.clear()
    before = len(two.store.list("diagnostic"))
    with pytest.raises(Refusal) as refused:
        set_checks.step_check_sets(cfg, two.posterior, design, observations=4, seed=5, store=two.store,
                                   variables=("p",))
    assert refused.value.field == "variables_drawn", (refused.value.field, str(refused.value))
    with pytest.raises(Refusal) as refused:
        set_checks.step_check_sets(cfg, alone, design, observations=4, seed=5, store=two.store, variables=("x", "p"))
    assert refused.value.field == "variables" and "records x alone" in str(refused.value), str(refused.value)
    assert asked == [] and len(two.store.list("diagnostic")) == before


@pytest.mark.parametrize("narrowed", [False, True], ids=["amortized", "narrowed-to-x-alone"])
def test_input_use_names_each_variable_a_part(cfg, two, monkeypatch, narrowed):
    """A posterior of two variables, its input use's held-out and stand-in rows drawn as its training draws them, each
    row keeping x and, as the family's keep draws it, p or not, and simulated as made up on the processor as the
    simulation reduces its own: the record names, in the encoder's order, every part the encoder reads, each
    variable's whole (``variable:x``, ``variable:p``) beside its own parts, each with its rise, a finite number, over
    the rows read. The rows read keep x in every row and p in some and not in others. Narrowed around recordings of x
    alone, its rows keep x and hide p in every one, and the parts named are the encoder's but p's whole, p's own and the
    pair's, which no row reads."""
    posterior = _narrowed_to(cfg, two, ("x",)) if narrowed else two.posterior
    drawn = []
    real = set_training.Validation.drawn

    def drawn_rows(*args):
        validation = real(*args)
        drawn.append(validation)
        return validation

    generator = torch.Generator().manual_seed(3)

    def batches(_simulator, validation):
        for parts in validation.batches:
            for part_rows in parts:
                yield part_rows, made_up_set_batch(two.posterior, part_rows.designs, generator)

    monkeypatch.setattr(set_training.Validation, "drawn", staticmethod(drawn_rows))
    monkeypatch.setattr(set_checks.rng, "seeded", lambda *args: contextlib.nullcontext())
    monkeypatch.setattr(set_checks, "SetSimulator",
                        lambda *args, **kwargs: SimpleNamespace(statistics=SimpleNamespace(drop=lambda: None)))
    monkeypatch.setattr(set_checks, "_batches", batches)
    monkeypatch.setattr(set_checks.torch.cuda, "is_available", lambda: True)
    results = set_checks.input_use_sets(cfg, posterior, rows=32, seed=5, store=two.store).results
    names, every = [entry["part"] for entry in results["parts"]], list(two.posterior.encoder.parts)
    assert {"variable:x", "variable:p", "numbers:generic@x", "numbers:generic@p", "numbers:between@x-p",
            "offset_scale@p"} <= set(every), every
    hidden = {"variable:p", "numbers:generic@p", "numbers:between@x-p", "offset_scale@p"} if narrowed else set()
    assert names == [part for part in every if part not in hidden]
    assert every.index("variable:x") < every.index("variable:p")
    assert results["rows"]["read"] > 0
    for entry in results["parts"]:
        assert entry["rows"] + entry["left_out"] == results["rows"]["read"], entry
        assert entry["rise"] is not None and math.isfinite(entry["rise"]), entry
    kept = torch.cat([part_rows.designs.kept for validation in drawn for parts in validation.batches
                      for part_rows in parts])
    assert len(drawn) == 2 and bool(kept[:, 0].all()) and not bool(kept[:, 1].all())
    assert bool(kept[:, 1].any()) is not narrowed
    json.dumps(results, allow_nan=False)


def _narrowed_alike(posterior):
    """``posterior`` read as a narrowed one whose round was trained at two spontaneous recordings of 1,500 frames: a
    region holding that design alone, nothing else of it read where it stands in."""
    region = SimpleNamespace(design=({"condition": None, "frames": 1500},) * 2)
    return replace(posterior, region=region, accepted=["truncated"])


@pytest.mark.parametrize("narrowed", [False, True], ids=["amortized", "narrowed"])
def test_a_step_check_names_what_its_truths_drew_again(cfg, held, monkeypatch, narrowed):
    """The step check counts what its truths drew again past the guard at half the step under the name of what was
    drawn: a time scale alone for an amortized posterior (``time_scales_redrawn``), a whole row inside the region for a
    narrowed one (``rows_redrawn``), whose record holds the consent it was read under; and beside it, under that name
    at the step, how many of them the guard at the step would have drawn again too."""
    posterior = _narrowed_alike(held.posterior) if narrowed else held.posterior
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    real_drawn = set_calibration.drawn_observations

    def drawn_observations(c, p, prior, designs, **kwargs):
        # The truths drawn for the posterior that stands in, as the step check draws them; the counts set apart.
        return replace(real_drawn(c, held.posterior, prior, designs, **{**kwargs, "device": _CPU}), redrawn=5,
                       past_at_the_step=3)

    monkeypatch.setattr(set_calibration, "drawn_observations", drawn_observations)
    monkeypatch.setattr(set_calibration, "simulated_at",
                        lambda c, p, drawn, *, device, step_divisor=1: _made_up(p, drawn, step_divisor, unreadable=-1))
    monkeypatch.setattr(set_checks.torch.cuda, "is_available", lambda: True)
    results = set_checks.step_check_sets(cfg, posterior, design, observations=4, seed=5, store=held.store).results
    key = "rows_redrawn" if narrowed else "time_scales_redrawn"
    assert results["observations"][key] == 5 and results["observations"][f"{key}_at_the_step"] == 3
    assert set(results["observations"]) == {"simulated", "read", "left_out", key, f"{key}_at_the_step"}, \
        results["observations"]
    assert results.get("accepted") == (["truncated"] if narrowed else None)


class _Encoder:
    """An encoder standing in on the processor, of two parts, ``a`` of two numbers and ``b`` of one: each batch's sums
    of each part as ``sums`` holds them, the stand-in rows' in turn (``a`` reading 3 and 3 over them, ``b`` nothing,
    when none are given); a row's representation its batch's value, plus the sum of a part's mean where that part is
    replaced; and the rows read as the batch says. ``summed`` and ``read`` hold the batches it was handed, in their
    order."""
    parts = {"a": (2,), "b": (1,)}

    def __init__(self, sums=None):
        self.sums = list(sums) if sums is not None else [
            {"a": (torch.tensor([2.0, 4.0]), torch.tensor([1.0, 2.0])),
             "b": (torch.tensor([0.0]), torch.tensor([0.0]))},
            {"a": (torch.tensor([4.0, 2.0]), torch.tensor([1.0, 0.0])),
             "b": (torch.tensor([0.0]), torch.tensor([0.0]))}]
        self.replaced, self.summed, self.read = [], [], []

    def part_sums(self, batch, tags):
        self.summed.append(batch)
        return self.sums.pop(0)

    def __call__(self, batch, tags, replaced=None):
        self.read.append(batch)
        (group,) = batch.groups
        value = group.offset.double()
        if replaced:
            ((part, mean),) = replaced.items()
            self.replaced.append((part, mean.clone()))
            value = value + float(mean.sum())
        return value, group.log_scale[:, 0] > 0


class _Estimator:
    """A flow standing in: a row's loss its representation's one number, plus, with ``theta``, its truth's first
    coordinate as the flow is handed it."""

    def __init__(self, theta: bool = False):
        self.theta = theta

    def loss(self, theta, condition):
        return condition[:, 0] + theta[:, 0] if self.theta else condition[:, 0]


def _rows(values, read, finite) -> tuple:
    """A batch of one recording a row: each row's value carried in its offset, whether the encoder reads it in its log
    scale, and whether its recording is finite."""
    count = len(values)
    group = SetGroup(frames=4, row=torch.arange(count), slot=torch.zeros(count, dtype=torch.int64),
                     traces=torch.zeros((count, 1, 4)), drive=torch.zeros((count, 1, 4)),
                     statistics=torch.zeros((count, 1)), offset=torch.tensor(values, dtype=torch.float32)[:, None],
                     log_scale=torch.tensor([[1.0 if one else 0.0] for one in read]),
                     kept=torch.ones((count, 1), dtype=torch.bool), finite=torch.tensor(finite))
    return SimpleNamespace(theta=torch.zeros((count, 3)), designs=None), SetBatch(groups=(group,), designs=None,
                                                                                    rows=count)


@pytest.mark.parametrize("narrowed", [False, True], ids=["amortized", "narrowed"])
def test_the_input_use_reads_each_parts_rise_over_the_rows_read(cfg, held, monkeypatch, narrowed):
    """The use of each part of the input, its rows and its networks standing in on the processor: each part's mean is
    its sums over the stand-in rows' batches over its counts, 0 where none was counted (``a`` reads 3 and 3, ``b`` 0);
    the held-out rows read are those the encoder reads, one whose loss is not finite among them and the rest left out;
    the loss as read is the mean of the finite losses; each part's rise is the paired difference of the loss with it
    replaced by its mean less as read, over the rows both of whose losses are finite; and the recordings not finite are
    counted in each draw. What each draw drew again past the guard is named for what was drawn: time scales for an
    amortized posterior, whole rows for a narrowed one, whose record holds the consent it was read under."""
    encoder = _Encoder()
    posterior = replace(_narrowed_alike(held.posterior) if narrowed else held.posterior, encoder=encoder,
                        estimator=_Estimator())
    results, drawn = _input_use(cfg, held, monkeypatch, posterior)
    assert drawn == 2, "the held-out rows and the stand-in rows, each drawn once"
    assert [(part, mean.tolist()) for part, mean in encoder.replaced] == [("a", [3.0, 3.0]), ("b", [0.0])]
    key = "rows_redrawn" if narrowed else "time_scales_redrawn"
    assert results["rows"] == {"drawn": 4, "read": 3, "left_out": 1, key: {"held_out": 7, "stand_in": 9}}
    assert results["recordings_not_finite"] == {"held_out": 1, "stand_in": 0}
    assert results["loss"] == 1.5
    assert results["parts"] == [{"part": "a", "rise": 6.0, "standard_error": 0.0, "rows": 2, "left_out": 1},
                                {"part": "b", "rise": 0.0, "standard_error": 0.0, "rows": 2, "left_out": 1}]
    assert results.get("accepted") == (["truncated"] if narrowed else None)


def _input_use(cfg, held, monkeypatch, posterior) -> tuple[dict, int]:
    """``input_use_sets`` of ``posterior`` on rows standing in on the processor, its simulation and its device standing
    in too: one batch of four held-out rows (two the encoder reads, one it does not, and one read whose recording is
    not finite), drawn first, and two batches of two stand-in rows, drawn second, seed 5. Its results, and how many
    draws of rows it made."""
    held_out = SimpleNamespace(redrawn=7, batches=[_rows([1.0, 2.0, 99.0, math.nan], [True, True, False, True],
                                                         [True, True, True, False])])
    stand_in = SimpleNamespace(redrawn=9, batches=[_rows([0.0, 0.0], [True, True], [True, True])] * 2)
    validations = [held_out, stand_in]
    monkeypatch.setattr(set_calibration, "row_draws", lambda *args, **kwargs: None)
    monkeypatch.setattr(set_training.Validation, "drawn", staticmethod(lambda *args: validations.pop(0)))
    monkeypatch.setattr(set_checks.rng, "seeded", lambda *args: contextlib.nullcontext())
    monkeypatch.setattr(set_checks, "SetSimulator",
                        lambda *args, **kwargs: SimpleNamespace(statistics=SimpleNamespace(drop=lambda: None)))
    monkeypatch.setattr(set_checks, "_batches", lambda simulator, validation: iter(validation.batches))
    monkeypatch.setattr(set_checks.design_draws, "tag_features", lambda designs, family: torch.zeros((1, 1)))
    monkeypatch.setattr(set_checks.hybrid, "device_of", lambda module: _CPU)
    monkeypatch.setattr(set_checks.torch.cuda, "is_available", lambda: True)
    results = set_checks.input_use_sets(cfg, posterior, rows=4, seed=5, store=held.store).results
    return results, 2 - len(validations)


#: The stand-in sums of the second member of an average: ``a`` reads 10 over 2 and nothing in its second column, ``b``
#: 1 and then 3, once each.
_SECOND_SUMS = ({"a": (torch.tensor([10.0, 0.0]), torch.tensor([2.0, 0.0])),
                 "b": (torch.tensor([1.0]), torch.tensor([1.0]))},
                {"a": (torch.tensor([0.0, 0.0]), torch.tensor([0.0, 0.0])),
                 "b": (torch.tensor([3.0]), torch.tensor([1.0]))})


def _member(posterior, ref: str, encoder, mean: float, std: float):
    """``posterior`` read as a member of an average, by the id ``ref``: its encoder ``encoder`` and a flow standing in
    that reads its truths, z-scored by ``mean`` and ``std`` in each of the stand-in rows' three coordinates."""
    return replace(posterior, id=ref, name=f"member {ref[-1]}", encoder=encoder, estimator=_Estimator(theta=True),
                   theta_mean=torch.full((3,), mean, dtype=torch.float64),
                   theta_std=torch.full((3,), std, dtype=torch.float64))


def _averaged_alike(posterior, members):
    """``posterior`` read as an average of ``members``, in their order, the first's coordinates its own; its own
    encoder and flow, which join its members', are no part of what an input use reads."""
    return replace(posterior, members=tuple(members), encoder=SimpleNamespace(), estimator=SimpleNamespace(),
                   theta_mean=members[0].theta_mean, theta_std=members[0].theta_std)


def test_input_use_of_an_average_reports_each_member(cfg, held, monkeypatch):
    """An average of two trainings is checked on each member in one run, on the same held-out and stand-in rows, drawn
    once and simulated once, every batch read by each member in turn: each member's means are its own sums over the
    stand-in rows (the second's ``a`` reads 5 and nothing, its ``b`` 2); each reads the rows' truths in its own
    coordinates, the first's the average's own and the second's z-scored by its own mean and spread, so that its loss
    as read is its own, a half lower; and each part's rise is read on each member's own losses. The record holds each
    member by its place, from 1, and its id, with its loss and its parts' rises, and no loss or parts of the average's
    own; its rows and the recordings not finite are counted once."""
    first, second = _Encoder(), _Encoder(sums=_SECOND_SUMS)
    members = (_member(held.posterior, "20260102T000001", first, 0.0, 1.0),
               _member(held.posterior, "20260102T000002", second, 1.0, 2.0))
    results, drawn = _input_use(cfg, held, monkeypatch, _averaged_alike(held.posterior, members))
    assert drawn == 2, "the held-out rows and the stand-in rows, each drawn once for every member"
    assert [len(encoder.summed) for encoder in (first, second)] == [2, 2]
    assert all(one is other for one, other in zip(first.summed, second.summed)), "the same stand-in batches"
    assert len(first.read) == len(second.read) == 3 and all(
        one is other for one, other in zip(first.read, second.read)), "the same held-out batch, as read and replaced"
    assert [(part, mean.tolist()) for part, mean in first.replaced] == [("a", [3.0, 3.0]), ("b", [0.0])]
    assert [(part, mean.tolist()) for part, mean in second.replaced] == [("a", [5.0, 0.0]), ("b", [2.0])]
    assert set(results) == {"mode", "what", "seed", "rows", "recordings_not_finite", "members"}, sorted(results)
    assert results["rows"] == {"drawn": 4, "read": 3, "left_out": 1, "time_scales_redrawn": {"held_out": 7,
                                                                                             "stand_in": 9}}
    assert results["recordings_not_finite"] == {"held_out": 1, "stand_in": 0}
    assert results["members"] == [
        {"member": 1, "posterior": "20260102T000001", "loss": 1.5,
         "parts": [{"part": "a", "rise": 6.0, "standard_error": 0.0, "rows": 2, "left_out": 1},
                   {"part": "b", "rise": 0.0, "standard_error": 0.0, "rows": 2, "left_out": 1}]},
        {"member": 2, "posterior": "20260102T000002", "loss": 1.0,
         "parts": [{"part": "a", "rise": 5.0, "standard_error": 0.0, "rows": 2, "left_out": 1},
                   {"part": "b", "rise": 2.0, "standard_error": 0.0, "rows": 2, "left_out": 1}]}]
    json.dumps(results, allow_nan=False)


def test_input_use_of_one_training_is_checked_as_it_always_was(cfg, held, monkeypatch):
    """A posterior of one training is checked as it always was: its record holds its loss and each part's rise, and
    nothing of members, the very keys it always held. It reads the rows as the first member of an average of it and
    another training reads them, the first member's coordinates being the average's own: the same loss and the same
    rises, bit for bit."""
    one = _member(held.posterior, "20260102T000001", _Encoder(), 0.0, 1.0)
    alone, _drawn = _input_use(cfg, held, monkeypatch, one)
    assert set(alone) == {"mode", "what", "seed", "rows", "recordings_not_finite", "loss", "parts"}, sorted(alone)
    other = _member(held.posterior, "20260102T000002", _Encoder(sums=_SECOND_SUMS), 1.0, 2.0)
    averaged, _drawn = _input_use(cfg, held, monkeypatch,
                                  _averaged_alike(held.posterior, (replace(one, encoder=_Encoder()), other)))
    (first, _second) = averaged["members"]
    assert (first["loss"], first["parts"]) == (alone["loss"], alone["parts"])
    assert (averaged["rows"], averaged["recordings_not_finite"]) == (alone["rows"], alone["recordings_not_finite"])


def test_the_checks_refuse_before_anything_is_drawn(cfg, held, monkeypatch):
    """Too few observations (fewer than 4) or rows (fewer than 2), each refused with its own check's default, a device
    that is not a card, a seed out of range and a design outside the posterior's family are each refused under their
    own key before anything is drawn or written."""
    def drawn(*_args, **_kwargs):
        raise AssertionError("observations were drawn")

    monkeypatch.setattr(set_calibration, "drawn_observations", drawn)
    monkeypatch.setattr(set_calibration, "row_draws", drawn)
    monkeypatch.setattr(set_checks.torch.cuda, "is_available", lambda: True)
    design = _design(held.experiment, (None, 1.5), (None, 1.5))
    before = len(held.store.list("diagnostic"))
    for knobs, field, said in ((dict(observations=3), "observations", "(default 2000)"),
                               (dict(device="cpu"), "device", None), (dict(seed=-1), "seed", None),
                               (dict(design=_design(held.experiment, (None, 5.0))), "design", None)):
        given = {"design": design, **knobs}
        with pytest.raises(Refusal) as refused:
            set_checks.step_check_sets(cfg, held.posterior, given.pop("design"), store=held.store, **given)
        assert refused.value.field == field, (knobs, refused.value.field, str(refused.value))
        assert said is None or said in str(refused.value), str(refused.value)
    for knobs, field, said in ((dict(rows=1), "rows", "(default 8192)"), (dict(device="cpu"), "device", None),
                               (dict(seed=-1), "seed", None)):
        with pytest.raises(Refusal) as refused:
            set_checks.input_use_sets(cfg, held.posterior, store=held.store, **knobs)
        assert refused.value.field == field, (knobs, refused.value.field, str(refused.value))
        assert said is None or said in str(refused.value), str(refused.value)
    assert len(held.store.list("diagnostic")) == before


def test_a_posterior_choosing_one_set_twice_is_read_back_and_each_choice_replaced(cfg, tmp_path):
    """A set posterior that chooses the generic set twice, its first ten numbers and its next ten, as the trainer takes
    a set chosen again, without the learned part, its networks fresh: written, it is read back, and read back again,
    its encoder naming the two choices apart, ``numbers:generic`` and then ``numbers:generic#2``, each its own count.
    On observations made up at a design of two spontaneous recordings, each choice replaced in turn changes only its
    own numbers in what the element network is handed, and only where they are read."""
    store = ArtifactStore(tmp_path / "store")
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    experiment = _experiment()
    names = statistic_sets.SETS["generic"].names
    chosen = (statistic_sets.choose("generic", names[:10]), statistic_sets.choose("generic", names[10:20]))
    counts = tuple(len(one.columns) for one in chosen)
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    n_params = len(cfg.params_dict) + len(cfg.rescale_params)
    shape = set_training.encoder_shape(experiment, chosen, learned=False, n_params=n_params)
    with rng.seeded(7, _CPU):
        encoder, estimator = set_records.build_networks(shape, flags_of(chosen), _CPU)
    encoder.seen_lo.fill_(-1e30)
    encoder.seen_hi.fill_(1e30)
    written = set_records.write_set_posterior(
        store, cfg, prior=prior, experiment=experiment, chosen=chosen, learned=False, grid=grid, encoder=encoder,
        estimator=estimator, theta_mean=torch.zeros(n_params, dtype=torch.float64),
        theta_std=torch.ones(n_params, dtype=torch.float64), spread=None,
        training={"passes": 1, "stop": "max_passes", "batch_frames": 2 ** 17, "call_frames": 2 ** 19}, name="twice")
    posterior = set_records.load_set_posterior(store, cfg, written.id)
    for one in (written, posterior):
        assert list(one.encoder.parts) == ["numbers:generic", "numbers:generic#2", "offset_scale", "tag",
                                           "log_length"]
        assert (one.encoder.parts["numbers:generic"], one.encoder.parts["numbers:generic#2"]) == tuple(
            (count,) for count in counts)
    designs = set_calibration.design_of(cfg, posterior, _design(experiment, (None, 1.5), (None, 1.5)))
    drawn = set_calibration.drawn_observations(cfg, posterior, prior, designs, count=4, name="twice", seed=1,
                                               device=_CPU)
    simulated = _made_up(posterior, drawn, 1, unreadable=1)
    batch, tags = simulated.batch, simulated.tags
    width = sum(counts)
    (group,) = batch.groups
    reads = posterior.encoder.range_read(group)[1][:, :width] & group.finite[:, None]
    seen = []
    hook = posterior.encoder.element_network.register_forward_hook(
        lambda _module, args, _out: seen.append(args[0].detach().clone()))
    posterior.encoder(batch, tags)
    (base,) = seen
    for part, (lo, hi) in (("numbers:generic", (0, counts[0])), ("numbers:generic#2", (counts[0], width))):
        seen.clear()
        posterior.encoder(batch, tags, replaced={part: torch.full((hi - lo,), 0.4)})
        (got,) = seen
        changed = got != base
        assert not changed[:, :lo].any() and not changed[:, hi:].any(), part
        read = reads[:, lo:hi]
        assert bool(read.any()) and torch.equal(got[:, lo:hi][read], torch.full((int(read.sum()),), 0.4)), part
        assert torch.equal(got[:, lo:hi][~read], base[:, lo:hi][~read]), part
    hook.remove()


# ── on the card ──────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_a_tiny_step_check_and_input_use_run_on_the_card(held):
    """The fresh posterior read back on the card: a step check of 8 observations at a design of a spontaneous
    recording of 1.5 s and a tone of 2 s, and the use of each part of the input over 64 held-out rows, each part
    replaced by its mean over 64 rows more. Each writes its record: the step check's observations read and left out
    make 8, its paired difference over the observations read; the input use names every part the encoder reads, in its
    order, each with its rise, a finite number, its standard error and the rows it is read over."""
    card = _config("cuda")
    posterior = set_records.load_set_posterior(held.store, card, held.posterior.id)
    assert hybrid.device_of(posterior.encoder).type == "cuda"
    design = _design(held.experiment, (None, 1.5), ("tone", 2.0))
    stepped = set_checks.step_check_sets(card, posterior, design, observations=8, seed=3, store=held.store)
    results = stepped.results
    assert (stepped.diagnostic, stepped.variant, results["what"]) == ("sets", "step", "set step")
    observations = results["observations"]
    assert observations["read"] + observations["left_out"] == 8 and observations["read"] >= 4
    assert results["classifier"]["pairs"] + results["classifier"]["left_out"] == observations["read"]
    assert 0.0 <= results["classifier"]["accuracy"] <= 1.0
    assert results["log_density"]["observations"] + results["log_density"]["left_out"] == observations["read"]
    used = set_checks.input_use_sets(card, posterior, rows=64, seed=3, store=held.store)
    results = used.results
    assert (used.diagnostic, used.variant, results["what"]) == ("sets", "input use", "set input use")
    assert results["rows"]["drawn"] == 64 and results["rows"]["read"] + results["rows"]["left_out"] == 64
    assert math.isfinite(results["loss"])
    assert [entry["part"] for entry in results["parts"]] == list(posterior.encoder.parts)
    for entry in results["parts"]:
        assert entry["rows"] + entry["left_out"] == results["rows"]["read"], entry
        assert math.isfinite(entry["rise"]) and entry["standard_error"] >= 0.0, entry
    json.dumps([stepped.results, used.results], allow_nan=False)


@pytest.mark.gpu
def test_a_tiny_input_use_of_an_average_runs_on_the_card(cfg, held):
    """The fresh posterior and a second training of its design, its networks drawn from another seed and z-scored by
    a mean and a spread of its own, averaged, the average read back on the card: the use of each part of the input over
    64 held-out rows, each part replaced by its mean over 64 rows more, read by each member on the same rows. The
    record names each member by its place and its id, in the average's order, each with a finite loss and every part
    its encoder reads, in its order, each rise finite, its standard error and the rows it is read over."""
    n_params = len(cfg.params_dict) + len(cfg.rescale_params)
    experiment = held.experiment
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    shape = set_training.encoder_shape(experiment, _GENERIC, learned=True, n_params=n_params)
    with rng.seeded(6, _CPU):
        encoder, estimator = set_records.build_networks(shape, flags_of(_GENERIC), _CPU)
    encoder.seen_lo.fill_(-1e30)
    encoder.seen_hi.fill_(1e30)
    second = set_records.write_set_posterior(
        held.store, cfg, prior=held.prior, experiment=experiment, chosen=_GENERIC, learned=True, grid=grid,
        encoder=encoder, estimator=estimator, theta_mean=torch.linspace(0.4, -0.3, n_params, dtype=torch.float64),
        theta_std=torch.linspace(1.8, 0.6, n_params, dtype=torch.float64), spread=None,
        training={"passes": 1, "stop": "max_passes", "batch_frames": 2 ** 17, "call_frames": 2 ** 19},
        name="held-second")
    average = set_average.average_sets(cfg, [held.posterior.id, second.id], name="held-pair", store=held.store)
    card = _config("cuda")
    posterior = set_records.load_set_posterior(held.store, card, average.id)
    assert [member.id for member in posterior.members] == [held.posterior.id, second.id]
    used = set_checks.input_use_sets(card, posterior, rows=64, seed=3, store=held.store)
    results = used.results
    assert (used.diagnostic, used.variant, results["what"]) == ("sets", "input use", "set input use")
    assert "loss" not in results and "parts" not in results
    assert results["rows"]["drawn"] == 64 and results["rows"]["read"] + results["rows"]["left_out"] == 64
    assert [(entry["member"], entry["posterior"]) for entry in results["members"]] == [
        (1, held.posterior.id), (2, second.id)]
    for entry, member in zip(results["members"], posterior.members):
        assert math.isfinite(entry["loss"]), entry
        assert [part["part"] for part in entry["parts"]] == list(member.encoder.parts)
        for part in entry["parts"]:
            assert part["rows"] + part["left_out"] == results["rows"]["read"], part
            assert math.isfinite(part["rise"]) and part["standard_error"] >= 0.0, part
    json.dumps(results, allow_nan=False)
