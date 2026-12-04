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
    * each check refuses before anything is drawn: too few observations or rows, each with its own default, a device
      that is not a card, a seed out of range and a design outside the posterior's family;
    * a set posterior that chooses one set twice is written and read back, its two choices two parts named apart, each
      replaced changing only its own numbers where they are read.
On the card: a tiny step check and input use of the fresh posterior, 8 observations at a design of a spontaneous
recording and a tone, and 64 rows of each draw.

Everything is written to the suites' temp store or a store of the module's own; the models are registered from their
files and taken out again.
"""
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
from core.SBI import design_draws, hybrid, set_calibration, set_checks, set_records, set_training, statistic_sets
from core.SBI.set_encoder import flags_of
from core.SBI.set_simulation import SetBatch, SetGroup
from tests._fixtures import _prior_artifact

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
                     traces=torch.randn((2 * count, 1500), generator=generator), drive=torch.zeros((2 * count, 1, 1500)),
                     statistics=statistics, offset=torch.zeros(2 * count), log_scale=torch.zeros(2 * count),
                     finite=finite)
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
    assert loaded.settings == {"design": "design", "observations": 8, "seed": 5}
    assert manifest.config["observations"] == 8 and manifest.config["seed"] == 5
    results = loaded.results
    digest = hashlib.sha256(experiments.experiment_text(design).encode("utf-8")).hexdigest()
    assert set(results) == {"mode", "what", "design", "seed", "step_divisor", "observations", "recordings_not_finite",
                            "classifier", "log_density"}
    assert (results["mode"], results["what"], results["seed"], results["step_divisor"]) == ("sets", "set step", 5, 2)
    assert results["design"] == {"name": "design", "sha256": digest}
    assert results["observations"] == {"simulated": 8, "read": 6, "left_out": 2, "time_scales_redrawn": 0}
    assert results["recordings_not_finite"] == {"step": 2, "half": 2}
    told = results["classifier"]
    assert (told["pairs"], told["scored"], told["left_out"]) == (6, 12, 0)
    assert told["line"] == pytest.approx(0.5 + 3 * math.sqrt(0.25 / 12))
    density = results["log_density"]
    assert (density["observations"], density["left_out"]) == (5, 1) and math.isfinite(density["mean"])
    assert json.loads((loaded.path / "results.json").read_text(encoding="utf-8")) == results
    json.dumps(results, allow_nan=False)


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
