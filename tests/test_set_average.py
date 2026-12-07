"""An averaged set posterior (core/SBI/set_average.py): several set trainings of one design read as one posterior,
each draw from one member chosen at random with equal chance, its density the members' densities averaged, written as a
record of its own and read by its name.

WHAT THESE LOCK DOWN.
On the processor, for the typed 3D model on its master box and set posteriors of its development family cut to
recordings of 1 to 2 s, their networks fresh, each drawn from its own seed and z-scored by a mean and a spread of its
own:
    * an average is written with its members as parents, in the order given, beside the prior; its record names each
      member by its id, its name and its file of states' digest, with its z-scoring; its batch sizes are the members'
      least divided by their count; it holds no file of its own, and it reads back by its name, holding its members;
    * an inference with an average reads each recording through every member's encoder, and writes an observation whose
      width is the sum of the members' widths, which the observation's loader and the predictive check's reading take;
    * the first member's draws are its own, bit for bit; another member's are put in the first member's coordinates;
      each draw's member is chosen with equal chance, and the same seed gives the same draws;
    * the density is the members' densities averaged, each member's put in the first member's coordinates;
    * the encoder joins the members' representations in their order and keeps the first member's finite mask, and
      refuses to replace a part of its input;
    * a recording lies outside when any member's reading says so, and the reading kept is that member's;
    * every refusal is made under the posterior, before anything is written; loading an average whose member was
      deleted or changed is refused, naming the member; the store does not delete a member an average names;
    * the command line's ``sets average`` writes the record, and each refusal names --posterior;
    * a posterior of one training reads, draws and gives its density as it always did, holding no members.
On the card: two tiny trainings averaged, then calibrated, checked by the predictive check and by the step check at a
tiny design, each record's parent the average.

Everything is written to stores of these tests' own; the models are registered from their files and taken out again.
"""
import functools
import json
import math
import shutil
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import cli, config, registry, rng
from core.artifacts import ArtifactStore, provenance
from core.artifacts.store import StoreError
from core.experiments import Box, Recording, read_experiment
from core.refusals import Refusal
from core.SBI import (design_draws, hybrid, set_average, set_checks, set_inference, set_records, set_rounds,
                      set_training, statistic_sets)
from core.SBI.set_encoder import flags_of
from core.SBI.set_inference import GivenRecording
from tests._fixtures import _prior_artifact

_NAME = "HAIRBUNDLEGATINGSPRING3D"
_CPU = torch.device("cpu")
_GENERIC = (statistic_sets.choose("generic"),)
_INTERVAL = 0.001
_TONE = 31.64


# ── the model, its box, the experiment and the members ───────────────────────────────────────────────────────────────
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
    one) and its length in seconds."""
    named = {condition for condition, _length in recordings}
    return replace(experiment, name="design",
                   conditions=tuple(condition for condition in experiment.conditions if condition.name in named),
                   recordings=tuple(Recording(condition, length) for condition, length in recordings))


def _recording(folder: Path, name: str, frames: int, *, tone: bool = False, level: float = 3.0, seed: int = 0) -> Path:
    """A recording of ``frames`` frames 1 ms apart, written as ``name``.npy: a level of ``level`` nm, white noise of 0.5
    nm and, with ``tone``, a sinusoid of 2 nm at the experiment's tone."""
    t = np.arange(frames) * _INTERVAL
    trace = level + np.random.default_rng(seed).normal(0.0, 0.5, frames)
    if tone:
        trace = trace + 2.0 * np.sin(2 * np.pi * _TONE * t)
    path = folder / f"{name}.npy"
    np.save(path, trace)
    return path


def _params(cfg) -> int:
    return len(cfg.params_dict) + len(cfg.rescale_params)


def _written(store, cfg, prior, experiment, *, name: str, seed: int, theta_mean=None, theta_std=None,
             batch_frames: int = 2 ** 17, call_frames: int = 2 ** 19, chosen=_GENERIC, learned: bool = True,
             narrowing=None):
    """A set posterior written as the trainer writes one, its networks fresh, drawn from ``seed``, z-scored by
    ``theta_mean`` and ``theta_std``; its element spread flags nothing, and nor does the range its training read; with
    ``narrowing``, a narrowed one."""
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    n_params = _params(cfg)
    shape = set_training.encoder_shape(experiment, chosen, learned=learned, n_params=n_params)
    with rng.seeded(seed, _CPU):
        encoder, estimator = set_records.build_networks(shape, flags_of(chosen), _CPU)
    encoder.seen_lo.fill_(-1e30)
    encoder.seen_hi.fill_(1e30)
    width = shape["element_width"]
    spread = hybrid.Spread(mean=torch.zeros(width, dtype=torch.float64),
                           precision=torch.eye(width, dtype=torch.float64) * 1e-12, distance_threshold=1e30,
                           scaling=encoder.scaling, excursion_threshold=1e30)
    mean = torch.linspace(-0.5, 0.5, n_params, dtype=torch.float64) if theta_mean is None else theta_mean
    std = torch.linspace(0.5, 2.0, n_params, dtype=torch.float64) if theta_std is None else theta_std
    return set_records.write_set_posterior(
        store, cfg, prior=prior, experiment=experiment, chosen=chosen, learned=learned, grid=grid, encoder=encoder,
        estimator=estimator, theta_mean=mean, theta_std=std, spread=spread,
        training={"passes": 1, "stop": "max_passes", "batch_frames": batch_frames, "call_frames": call_frames},
        name=name, narrowing=narrowing)


def _pair(store, cfg, prior, experiment, names=("one", "two")):
    """Two members of different seeds and z-scorings, ``names``, the first z-scored as ``_written``'s default."""
    n = _params(cfg)
    first = _written(store, cfg, prior, experiment, name=names[0], seed=5)
    second = _written(store, cfg, prior, experiment, name=names[1], seed=6,
                      theta_mean=torch.linspace(0.4, -0.3, n, dtype=torch.float64),
                      theta_std=torch.linspace(1.8, 0.6, n, dtype=torch.float64), batch_frames=2 ** 18,
                      call_frames=2 ** 20)
    return first, second


@pytest.fixture(scope="module")
def held(cfg, tmp_path_factory):
    """Two members, ``a`` (batches of 2 ** 17 frames, calls of 2 ** 19) and ``b`` (2 ** 18 and 2 ** 20), of different
    seeds and z-scorings, their prior, their average ``avg``, two recordings of 1 s at levels of 3 and 12 nm, a
    spontaneous one and a tone, and an observation of them an inference with ``a`` wrote, in a store of their own."""
    store = ArtifactStore(tmp_path_factory.mktemp("set-average"))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    experiment = _experiment()
    a, b = _pair(store, cfg, prior, experiment, names=("a", "b"))
    avg = set_average.average_sets(cfg, ["a", "b"], name="avg", store=store)
    folder = tmp_path_factory.mktemp("set-average-recordings")
    given = [GivenRecording(str(_recording(folder, "quiet", 1000, seed=1)), None, _INTERVAL),
             GivenRecording(str(_recording(folder, "tone", 1000, tone=True, level=12.0, seed=2)), "tone", _INTERVAL)]
    inference = set_inference.infer_sets(cfg, a, experiment, given, n_samples=4, store=store)
    observation = set_inference.load_set_observation(store, cfg, inference.manifest.parents["observation"])
    return SimpleNamespace(store=store, prior=prior, experiment=experiment, a=a, b=b, avg=avg, given=given,
                           observation=observation)


@pytest.fixture(scope="module")
def trio(cfg, tmp_path_factory):
    """Three members z-scored 100 apart in every parameter, each of spread 1, and their average: a draw's member reads
    off its first number."""
    store = ArtifactStore(tmp_path_factory.mktemp("set-average-trio"))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    experiment = _experiment()
    n = _params(cfg)
    for k in range(3):
        _written(store, cfg, prior, experiment, name=f"far{k}", seed=20 + k,
                 theta_mean=torch.full((n,), 100.0 * k, dtype=torch.float64),
                 theta_std=torch.ones(n, dtype=torch.float64))
    return set_average.average_sets(cfg, ["far0", "far1", "far2"], name="trio", store=store)


def _reduced(cfg, posterior, experiment, given):
    """The recordings ``given`` checked and reduced as an inference reduces them: their batch and its tags."""
    observed = set_inference.checked(cfg, posterior, experiment, given)
    return set_inference.observed_batch(cfg, posterior, experiment, observed)


def _condition(rows: int, width: int, seed: int = 1) -> torch.Tensor:
    return torch.randn((rows, width), generator=torch.Generator().manual_seed(seed))


def _forced(index: int):
    """A stand-in for ``torch.randint`` that picks the member ``index`` for every draw."""
    def randint(high, size, *, device=None, **_kwargs):
        assert index < high
        return torch.full(tuple(size), index, dtype=torch.int64, device=device)
    return randint


def _slots(observation) -> list:
    """The design of an observation's recordings, as a region holds it."""
    return [{"condition": set_inference.condition_record(one.condition), "frames": one.frames}
            for one in observation.recordings]


# ── the record ───────────────────────────────────────────────────────────────────────────────────────────────────────
def test_an_average_is_written_with_its_members_as_parents_and_read_back_by_name(cfg, held):
    a, b, avg = held.a, held.b, held.avg
    m = avg.manifest
    # the members' order is in their keys' numbers: the manifest keeps its keys sorted
    assert m.parents == {"prior": held.prior.id, "member_1": a.id, "member_2": b.id}
    body = m.body
    members = body["training"]["averaged"]["members"]
    assert [(entry["id"], entry["name"]) for entry in members] == [(a.id, "a"), (b.id, "b")]
    assert [entry[set_records.PAYLOAD] for entry in members] == [a.manifest.payloads[set_records.PAYLOAD],
                                                                b.manifest.payloads[set_records.PAYLOAD]]
    assert [entry["theta_mean"] for entry in members] == [a.theta_mean.tolist(), b.theta_mean.tolist()]
    assert [entry["theta_std"] for entry in members] == [a.theta_std.tolist(), b.theta_std.tolist()]
    # the members' least divided by their count, floored: 2 ** 17 and 2 ** 18 give 2 ** 16 for two
    assert (body["training"]["batch_frames"], body["training"]["call_frames"]) == (2 ** 16, 2 ** 18)
    assert body["mode"] == "sets" and (body["amortized"], body["truncation"]) == (True, None)
    assert body["conditioning"] == a.manifest.body["conditioning"] == b.manifest.body["conditioning"]
    assert body["transform"] == a.manifest.body["transform"]
    assert m.fingerprints == a.manifest.fingerprints
    assert m.payloads == {}, "an average holds no file of states of its own"
    from core.artifacts.store import _PARENT_KEYS
    assert {f"member_{k}" for k in range(1, set_average.MAX_MEMBERS + 1)} <= set(_PARENT_KEYS["posterior"])
    loaded = set_records.load_set_posterior(held.store, cfg, "avg")
    assert loaded.id == avg.id and [member.id for member in loaded.members] == [a.id, b.id]
    assert all(member.members == () for member in loaded.members)
    assert loaded.encoder.width == a.encoder.width + b.encoder.width
    assert (loaded.encoder.learned, loaded.encoder.element_width) == (a.encoder.learned, a.encoder.element_width)
    assert torch.equal(loaded.theta_mean, a.theta_mean) and torch.equal(loaded.theta_std, a.theta_std)
    assert not torch.equal(a.theta_mean, b.theta_mean) and not torch.equal(a.theta_std, b.theta_std)
    assert loaded.family == a.family and loaded.experiment == a.experiment
    assert [one.names for one in loaded.sets] == [one.names for one in a.sets]
    assert torch.equal(loaded.spread.mean, loaded.members[0].spread.mean)
    assert loaded.region is None and loaded.accepted == []


def test_an_inference_with_an_average_writes_an_observation_the_predictive_check_reads(cfg, held):
    a, b, avg = held.a, held.b, held.avg
    inference = set_inference.infer_sets(cfg, avg, held.experiment, held.given, n_samples=8, store=held.store)
    assert inference.manifest.parents["posterior"] == avg.id
    samples = torch.load(inference.samples_path, weights_only=False)
    assert tuple(samples.shape) == (8, _params(cfg)) and bool(torch.isfinite(samples).all())
    ref = inference.manifest.parents["observation"]
    assert held.store.get("observation", ref).body["conditioning"]["width"] == a.encoder.width + b.encoder.width
    observation = set_inference.load_set_observation(held.store, cfg, ref)
    assert len(observation.recordings) == 2
    # the predictive check's reading of one observation: checked against the average, reduced and read
    experiment, observed = set_inference.recorded(cfg, avg, observation)
    batch, tags = set_inference.observed_batch(cfg, avg, experiment, observed)
    representation, finite = avg.encoder(batch, tags)
    assert tuple(representation.shape) == (1, a.encoder.width + b.encoder.width) and finite.tolist() == [True]


# ── the draws and the density ────────────────────────────────────────────────────────────────────────────────────────
def test_the_first_members_draws_are_untouched(held, monkeypatch):
    avg = held.avg
    first = avg.members[0]
    condition = _condition(3, avg.encoder.width)
    monkeypatch.setattr(torch, "randint", _forced(0))
    with rng.seeded(9, _CPU):
        drawn = avg.estimator.sample((50,), condition)
    with rng.seeded(9, _CPU):
        own = first.estimator.sample((50,), condition[:, :first.encoder.width])
    assert drawn.dtype == own.dtype and tuple(drawn.shape) == (50, 3, len(avg.theta_mean))
    assert torch.equal(drawn, own)


def test_another_members_draws_land_in_the_first_members_coordinates(held, monkeypatch):
    avg = held.avg
    first, second = avg.members
    width = first.encoder.width
    condition = _condition(3, avg.encoder.width, seed=2)
    monkeypatch.setattr(torch, "randint", _forced(1))
    with rng.seeded(9, _CPU):
        drawn = avg.estimator.sample((50,), condition)
    with rng.seeded(9, _CPU):
        mine = first.estimator.sample((50,), condition[:, :width])
        own = second.estimator.sample((50,), condition[:, width:])
    assert drawn.dtype == torch.float32 and not torch.equal(drawn, mine)
    put = drawn.double() * first.theta_std + first.theta_mean
    want = own.double() * second.theta_std + second.theta_mean
    # float32's relative tolerance, of the terms' size (a draw near the first member's mean is a difference)
    size = want.abs() + (drawn.double() * first.theta_std).abs() + first.theta_mean.abs()
    assert bool(((put - want).abs() <= 1e-5 * size).all()), float(((put - want).abs() / size).max())


def test_each_draw_picks_its_member_with_equal_chance(trio):
    count = 30_000
    condition = _condition(1, trio.encoder.width, seed=3)
    with rng.seeded(3, _CPU):
        drawn = trio.estimator.sample((count,), condition)[:, 0, :]
    with rng.seeded(3, _CPU):
        again = trio.estimator.sample((count,), condition)[:, 0, :]
    assert torch.equal(drawn, again), "the same seed gives the same draws"
    which = torch.round(drawn.double() / 100.0)
    member = which[:, 0].long()
    assert bool((which == which[:, :1]).all()), "a draw is one member's, in every parameter"
    assert set(member.unique().tolist()) <= {0, 1, 2}
    error = math.sqrt((1 / 3) * (2 / 3) / count)
    shares = [float((member == k).double().mean()) for k in range(3)]
    assert all(abs(share - 1 / 3) <= 4 * error for share in shares), shares


def test_the_density_is_the_members_densities_averaged(cfg, held):
    avg = held.avg
    first, second = avg.members
    width = first.encoder.width
    theta = _condition(6, _params(cfg), seed=4)
    condition = _condition(6, avg.encoder.width, seed=5)
    got = avg.estimator.loss(theta, condition)
    assert got.dtype == torch.float32 and tuple(got.shape) == (6,)
    terms = []
    for member, given in ((first, condition[:, :width]), (second, condition[:, width:])):
        z = (theta.double() * first.theta_std + first.theta_mean - member.theta_mean) / member.theta_std
        terms.append(-member.estimator.loss(z.float(), given).double()
                     + torch.log(first.theta_std / member.theta_std).sum())
    want = -(torch.logsumexp(torch.stack(terms), dim=0) - math.log(2))
    assert torch.allclose(got.double(), want, rtol=1e-4, atol=1e-4), (got, want)
    assert torch.equal(avg.estimator.log_prob(theta[None], condition)[0], -got)
    assert not torch.allclose(got, first.estimator.loss(theta, condition[:, :width]), rtol=1e-3, atol=1e-3)


# ── the encoder and the reading ──────────────────────────────────────────────────────────────────────────────────────
def test_the_encoder_reads_each_member_and_joins_them(cfg, held):
    avg = held.avg
    first, second = avg.members
    batch, tags = _reduced(cfg, avg, held.experiment, held.given)
    representation, finite = avg.encoder(batch, tags)
    mine, mine_finite = first.encoder(batch, tags)
    theirs, _theirs_finite = second.encoder(batch, tags)
    assert torch.equal(representation, torch.cat([mine, theirs], dim=1))
    assert torch.equal(finite, mine_finite)
    assert avg.encoder.width == int(representation.shape[1]) == first.encoder.width + second.encoder.width
    assert avg.encoder.widths == (first.encoder.width, second.encoder.width)
    assert not hasattr(avg.encoder, "parts")
    with pytest.raises(ValueError):
        avg.encoder(batch, tags, replaced={})


def test_a_recording_is_outside_when_any_member_says_so(cfg, held):
    """The average read afresh, so that its second member's range can be narrowed in memory: none flagged while no
    member flags one; with the second member's offset range ending between the two recordings' offsets, the one above
    is flagged, its reading the second member's, and the other keeps the first member's."""
    average = set_records.load_set_posterior(held.store, cfg, "avg")
    batch, tags = _reduced(cfg, average, held.experiment, held.given)
    assert not any(reading.outside for reading in set_inference.in_distribution(average, batch, tags))
    second = average.members[1].encoder
    column = second.n_numbers
    offsets = {}
    for group in batch.groups:
        inputs, _read = second.range_read(group)
        offsets.update(zip(group.slot.tolist(), inputs[:, column].tolist()))
    assert len(offsets) == 2
    low, high = sorted(offsets.values())
    second.seen_hi[column] = (low + high) / 2
    above = max(offsets, key=offsets.get)
    below = 1 - above
    readings = {reading.slot: reading for reading in set_inference.in_distribution(average, batch, tags)}
    assert readings[above].outside and [past.name for past in readings[above].past_range] == ["offset"]
    assert not readings[below].outside
    theirs = {reading.slot: reading for reading in set_inference.in_distribution(average.members[1], batch, tags)}
    mine = {reading.slot: reading for reading in set_inference.in_distribution(average.members[0], batch, tags)}
    assert readings[above] == theirs[above] and readings[below] == mine[below]
    assert not mine[above].outside


# ── the refusals ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _listed(store) -> list:
    return sorted(path.name for path in store.kind_dir("posterior").iterdir())


def _no_files(*_args, **_kwargs):
    raise AssertionError("a member's files were read before its record was refused")


class _Spent(Exception):
    """A round went past its checks to draw its region or to train."""


def _spent(*_args, **_kwargs):
    raise _Spent


def test_every_refusal_is_under_the_posterior_and_writes_nothing(cfg, held, monkeypatch):
    """One member; more than eight; a member named twice, by its name and its id; one not there; a narrowed member and
    an averaged one, each refused from its record before any member's files are read, and so is a count past eight;
    members of another experiment, of other statistic sets, of another encoder (one that reads no learned part), and of
    another prior; the use of each part of the input of an average, and a narrowing round from one. Each a refusal
    under the posterior, and nothing written."""
    store, prior, experiment = held.store, held.prior, held.experiment
    n = _params(cfg)
    region = set_rounds.SetRegion(
        axes=torch.eye(n, dtype=torch.float64), lo=torch.full((2,), -1.0, dtype=torch.float64),
        hi=torch.full((2,), 1.0, dtype=torch.float64), theta_mean=held.a.theta_mean, theta_std=held.a.theta_std,
        level=0.999, n_directions=2, parent=held.a.id, observation_digest=held.observation.digest,
        design=tuple(_slots(held.observation)), prior_fingerprint=prior.fingerprint)
    narrowing = set_training.Narrowing(region=region, designs=set_rounds.designs_at(region, held.a),
                                       observation=held.observation.id, record={"truth": None})
    _written(store, cfg, prior, experiment, name="narrowed", seed=8, narrowing=narrowing)
    _written(store, cfg, prior, _experiment(1.0, 1.5), name="shorter", seed=9)
    group = next(iter(statistic_sets.GENERIC.groups))
    _written(store, cfg, prior, experiment, name="fewer", seed=10, chosen=(statistic_sets.choose("generic", [group]),))
    _written(store, cfg, prior, experiment, name="unlearned", seed=11, learned=False)
    other = store.load_prior(cfg, _prior_artifact(store, cfg, name="q", seed=1).id)
    _written(store, cfg, other, experiment, name="elsewhere", seed=12)
    before = _listed(store)

    def refused(call, *said):
        with pytest.raises(Refusal) as error:
            call()
        assert error.value.field == "posterior", (error.value.field, str(error.value))
        for words in said:
            assert words in str(error.value), (words, str(error.value))
        assert _listed(store) == before, "something was written"

    average = functools.partial(set_average.average_sets, cfg, name="refused", store=store)
    refused(lambda: average(["a"]), "two")
    refused(lambda: average([]), "two")
    refused(lambda: average(["a", held.a.id]), "'a'", "twice")
    refused(lambda: average(["a", "nowhere"]), "nowhere")
    with monkeypatch.context() as patch:
        patch.setattr(set_records, "load_set_posterior", _no_files)
        refused(lambda: average(["a", "b"] * 4 + ["a"]), f"{set_average.MAX_MEMBERS}")
        refused(lambda: average(["a", "narrowed"]), "'narrowed'", "narrowed")
        refused(lambda: average(["a", "avg"]), "'avg'", "average")
    refused(lambda: average(["a", "shorter"]), "'shorter'", "experiment")
    refused(lambda: average(["a", "fewer"]), "'fewer'", "statistic sets")
    refused(lambda: average(["a", "unlearned"]), "'unlearned'", "learned part")
    refused(lambda: average(["a", "elsewhere"]), "'elsewhere'", "prior")
    refused(lambda: set_checks.input_use_sets(cfg, held.avg, seed=1, store=store), "'avg'", "input")
    with monkeypatch.context() as patch:
        patch.setattr(set_rounds, "region_of", _spent)
        patch.setattr(set_training, "trained_posterior", _spent)
        refused(lambda: set_rounds.round_sets(cfg, held.avg, prior, held.observation, seed=1, store=store), "'avg'",
                "narrow")


def test_an_average_whose_member_was_changed_or_deleted_is_refused_naming_it(cfg, tmp_path):
    """The second member's file of states replaced by the first's, its record made to agree, so that it reads alone:
    the average is refused, naming it, since what it averaged is gone. Then the first member's folder deleted by hand:
    refused, naming the first."""
    store = ArtifactStore(tmp_path / "store")
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    one, two = _pair(store, cfg, prior, _experiment())
    set_average.average_sets(cfg, ["one", "two"], name="avg", store=store)
    folder = store.path("posterior", two.id)
    shutil.copyfile(store.path("posterior", one.id) / set_records.PAYLOAD, folder / set_records.PAYLOAD)
    manifest = folder / "manifest.json"
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document["payloads"][set_records.PAYLOAD] = provenance.sha256_file(folder / set_records.PAYLOAD)
    manifest.write_text(json.dumps(document, indent=2), encoding="utf-8")
    assert set_records.load_set_posterior(store, cfg, "two").members == ()
    with pytest.raises(Refusal) as changed:
        set_records.load_set_posterior(store, cfg, "avg")
    assert changed.value.field == "posterior" and "'two'" in str(changed.value) and "changed" in str(changed.value)
    shutil.rmtree(store.path("posterior", one.id))
    with pytest.raises(Refusal) as deleted:
        set_records.load_set_posterior(store, cfg, "avg")
    assert deleted.value.field == "posterior" and "'one'" in str(deleted.value) and "deleted" in str(deleted.value)


def test_a_member_cannot_be_deleted_while_an_average_names_it(cfg, tmp_path):
    store = ArtifactStore(tmp_path / "store")
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    one, two = _pair(store, cfg, prior, _experiment())
    avg = set_average.average_sets(cfg, ["one", "two"], name="avg", store=store)
    for member in (one, two):
        with pytest.raises(StoreError) as refused:
            store.delete("posterior", member.name)
        assert "avg" in str(refused.value) and avg.id in str(refused.value), str(refused.value)
    assert store.dependents("posterior", two.id) == [("posterior", avg.id, "avg")]
    store.delete("posterior", "avg")
    store.delete("posterior", "two")
    assert [m.id for m in (store.get("posterior", "one"),)] == [one.id]


def test_sets_average_from_the_command_line(cfg, tmp_path, monkeypatch, capsys):
    from core.tool import main
    store = ArtifactStore(tmp_path / "store")
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    one, two = _pair(store, cfg, prior, _experiment())
    monkeypatch.setenv("PRISM_ARTIFACTS", str(store.root))
    argv = ["sets", "average", "--model", _NAME, "--bounds", str(config.bounds_folder(_NAME) / "master.txt"),
            "--device", "cpu"]
    capsys.readouterr()
    assert main([*argv, "--posterior", "one", "--posterior", two.id, "--name", "avg", "--note", "two seeds"]) == 0
    out = capsys.readouterr().out
    loaded = set_records.load_set_posterior(store, cfg, "avg")
    assert [member.id for member in loaded.members] == [one.id, two.id] and loaded.manifest.note == "two seeds"
    assert f"[prism] posterior avg__{loaded.id}" in out, out
    for given in (["--posterior", "one"], ["--posterior", "one", "--posterior", one.id],
                  ["--posterior", "one", "--posterior", "nowhere"], ["--posterior", "avg", "--posterior", "one"]):
        before = _listed(store)
        assert main([*argv, *given]) == 1, given
        refused = [line for line in capsys.readouterr().err.splitlines() if ": refused: " in line]
        assert len(refused) == 1 and refused[0].startswith("prism sets: refused: "), refused
        assert refused[0].endswith("(--posterior)"), refused
        assert _listed(store) == before
    assert main(argv) == 2, "--posterior is required"


def test_an_existing_posterior_loads_as_before(cfg, held):
    """A posterior of one training holds no members, and draws, reads and gives its density bit for bit as networks
    built from its record and its file of states give them."""
    loaded = set_records.load_set_posterior(held.store, cfg, "a")
    assert loaded.members == ()
    m = loaded.manifest
    payload = torch.load(held.store.path("posterior", loaded.id) / set_records.PAYLOAD, map_location="cpu",
                         weights_only=False)
    with torch.random.fork_rng(devices=[]):
        encoder, estimator = set_records.build_networks(m.body["conditioning"]["encoder"], flags_of(_GENERIC), _CPU,
                                                        sets=[("generic", len(_GENERIC[0].names))])
    encoder.load_state_dict(payload["encoder"])
    estimator.load_state_dict(payload["estimator"])
    encoder.eval()
    estimator.eval()
    assert torch.equal(loaded.theta_mean, payload["theta_mean"]) and torch.equal(loaded.theta_std, payload["theta_std"])
    condition = _condition(3, loaded.encoder.width, seed=6)
    with rng.seeded(7, _CPU):
        drawn = loaded.estimator.sample((40,), condition)
    with rng.seeded(7, _CPU):
        built = estimator.sample((40,), condition)
    assert torch.equal(drawn, built)
    theta = _condition(3, _params(cfg), seed=8)
    assert torch.equal(loaded.estimator.loss(theta, condition), estimator.loss(theta, condition))
    batch, tags = _reduced(cfg, loaded, held.experiment, held.given)
    with torch.no_grad():
        read, finite = loaded.encoder(batch, tags)
        again, again_finite = encoder(batch, tags)
    assert torch.equal(read, again) and torch.equal(finite, again_finite)


# ── on the card ──────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_an_average_is_calibrated_and_checked_on_the_card(cfg, store):
    """Two tiny trainings of the development family cut to recordings of 1 to 2 s (a pass of 64 rows, a validation of
    32, two passes), from two seeds, averaged on the card; a calibration of 8 observations of 50 draws, a predictive
    check of 2 observations and a step check of 8 at a design of a spontaneous recording of 1.5 s and a tone of 2 s,
    each record's parent the average."""
    from core.SBI import set_calibration, set_predictive
    experiment = _experiment(noise=0.5)
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    tiny = dict(pass_rows=64, validation_rows=32, max_passes=2, batch_frames=2 ** 17, call_frames=2 ** 19)
    began = time.monotonic()
    one = set_training.train_sets(cfg, prior, experiment, seed=11, name="one", store=store, **tiny)
    two = set_training.train_sets(cfg, prior, experiment, seed=12, name="two", store=store, **tiny)
    card = _config("cuda")
    avg = set_average.average_sets(card, ["one", "two"], name="avg", store=store)
    assert [member.id for member in avg.members] == [one.id, two.id]
    assert hybrid.device_of(avg.encoder).type == "cuda"
    assert avg.manifest.body["training"]["batch_frames"] == 2 ** 16
    design = _design(experiment, (None, 1.5), ("tone", 2.0))
    calibration = set_calibration.calibrate_sets(card, avg, design, observations=8, n_samples=50, seed=3, store=store)
    assert calibration.manifest.parents["posterior"] == avg.id
    check = set_predictive.predictive_check_sets(card, avg, design=design, observations=2, seed=3, store=store)
    assert check.manifest.parents["posterior"] == avg.id
    stepped = set_checks.step_check_sets(card, avg, design, observations=8, seed=3, store=store)
    assert stepped.manifest.parents["posterior"] == avg.id
    observations = stepped.results["observations"]
    assert observations["read"] + observations["left_out"] == 8 and observations["read"] >= 4
    assert time.monotonic() - began < 1800
