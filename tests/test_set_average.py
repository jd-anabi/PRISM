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
    * the average of trainings for an experiment of other frames than the configuration handed records that experiment's
      frame interval;
    * an inference with an average reads each recording through every member's encoder, and writes an observation whose
      width is the sum of the members' widths, which the observation's loader and the predictive check's reading take;
    * the first member's draws are its own, bit for bit; another member's are put in the first member's coordinates;
      each draw's member is chosen with equal chance, and the same seed gives the same draws;
    * the density is the members' densities averaged, each member's put in the first member's coordinates;
    * the encoder joins the members' representations in their order and keeps the first member's finite mask, and
      refuses to replace a part of its input;
    * a recording lies outside when any member's reading says so, and the reading kept is that member's;
    * every refusal is made under the posterior, before anything is written, each arm by its own message, and a
      refused average says nothing of its own; loading an average whose member was deleted or changed is refused,
      naming the member; the store does not delete a member an average names;
    * the trainings of one narrowing round, narrowed in one region, make a narrowed average only with the consent to
      read a narrowed posterior, which its record names, and it is read only with that consent; narrowed members of
      different regions, and narrowed beside amortized ones, are refused;
    * the command line's ``sets average`` writes the record, each refusal of its members names --posterior, and narrowed
      members are averaged only given --accept-truncated;
    * a posterior of one training reads, draws and gives its density as it always did, holding no members;
    * the fewest and the most trainings an average holds are one number each, which the engine, the window, a run
      plan and the store's keys read and the command line's help says in words;
    * an averaged training, the trainer's training standing in: one training is the trainer's own, handed every
      argument as given; several are trained in turn, each from its own seed (the seed given and those after it, or as
      many drawn distinct) under its own name and handed its place in the average, then averaged; a count of trainings
      outside 1 to 8 is refused before anything is read; the trainings' names and the average's are checked before the
      first, refused or left out as the call says; a stop carries the trainings finished and the kept training; a
      resume goes on from the kept training to the average, as a run never stopped, its count given or left as it is,
      and refuses another count, seed or name, a kept training of its own, a finished training gone or unreadable, and an experiment renamed or changed
      since a training finished; the lines say which training of
      how many; a stop between two trainings is continued after the last finished one to the same average, listed
      among the unfinished averages until it is written, and a continuation that cannot be made is refused; a
      training of a narrowing round of an average is listed, and an averaged training is refused its continuation and
      the resume of a kept training of its round, which go on as a round.
On the card: two tiny trainings averaged, then calibrated, checked by the predictive check and by the step check at a
tiny design, each record's parent the average; and two tiny trainings of one average stopped after the second's first
saved pass, resumed from its kept training to the average.

Everything is written to stores of these tests' own; the models are registered from their files and taken out again.
"""
import functools
import inspect
import json
import logging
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
from core.artifacts import Accept, ArtifactStore, provenance
from core.artifacts.store import StoreError
from core.experiments import Box, Recording, read_experiment
from core.refusals import Refusal
from core.SBI import (design_draws, hybrid, set_average, set_checks, set_fit_state, set_inference, set_records,
                      set_rounds, set_training, statistic_sets)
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
             narrowing=None, config=None, training=None):
    """A set posterior written as the trainer writes one, its networks fresh, drawn from ``seed``, z-scored by
    ``theta_mean`` and ``theta_std``; its element spread flags nothing, and nor does the range its training read; with
    ``narrowing``, a narrowed one; ``config`` added to its record's configuration and ``training`` to its training
    block."""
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
        training={"passes": 1, "stop": "max_passes", "batch_frames": batch_frames, "call_frames": call_frames,
                  **(training or {})},
        name=name, narrowing=narrowing, config=config)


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
    kept = {entry["copy"] for entry in m.inputs.values() if isinstance(entry, dict)}
    assert set(m.payloads) == kept, "an average holds no file of states of its own, only the files it was made from"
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


def test_the_average_of_trainings_at_other_frames_records_their_interval(cfg, tmp_path):
    """The average of two set posteriors of an experiment of a frame every 10 ms, written under a configuration of 1 ms,
    records its configuration at 10 ms, as its manifest is read back from the disk."""
    store = ArtifactStore(tmp_path)
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    _pair(store, cfg, prior, replace(_experiment(10.0, 20.0), frame_interval=0.01))
    assert cfg.dt_exp == 1.0
    made = set_average.average_sets(cfg, ["one", "two"], name="both", store=store)
    block = json.loads((store.path("posterior", made.id) / "manifest.json").read_text(encoding="utf-8"))["config"]
    assert (block["dt_exp"], block["dt_nd_min"], block["steady_idx"]) == (10.0, 0.25, 400)


def test_the_fewest_and_the_most_trainings_of_an_average_are_one_number_each():
    """The fewest and the most trainings an average holds are one number each, kept where nothing imports torch
    (``core.refusals``) so that the window and a plan read them without the engine: the engine's bounds, the window's,
    a plan's, the Training step's rule for its count, the saved view's words, the keys the store keeps an average's
    members under, and the words of the command line's help, each read from them or tied to them here."""
    from core import plans, refusals
    from core.artifacts import store as store_module
    from core.gui import set_readings, step_facts
    from core.gui.panels.inference import posterior_tab
    from core.tool import sets as tool_sets
    fewest, most = refusals.FEWEST_AVERAGED, refusals.MOST_TRAININGS
    assert (set_average.MIN_MEMBERS, set_average.MAX_MEMBERS) == (fewest, most)
    assert (set_readings.FEWEST_AVERAGED, set_readings.MOST_TRAININGS) == (fewest, most)
    assert plans.MOST_TRAININGS == most and step_facts.SET_FIT_RULES["trainings"] == (1, most)
    assert posterior_tab.AVERAGE_TEXT.startswith(f"Tick {fewest} to {most} "), posterior_tab.AVERAGE_TEXT
    members = [key for key in store_module._PARENT_KEYS["posterior"] if key.startswith("member_")]
    assert members == [f"member_{k}" for k in range(1, most + 1)], members
    # the command line's help says the bounds in words: a change of either number fails here until they are said anew
    words = {1: "one", 2: "two", 8: "eight"}
    source = inspect.getsource(tool_sets)
    assert f"one to {words[most]}" in source and f"{words[fewest]} to {words[most]}" in source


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
    """One member; more than eight; a member named twice, by its name and its id, both references named; one not
    there; a narrowed member beside an amortized one and an averaged one, each refused from its record before any
    member's files are read, and so is a count past eight; members of another experiment, of other statistic sets, of
    another encoder (one that reads no learned part), and of another prior. Each a refusal under the posterior, and
    nothing written. (A narrowing round of an average, refused before, now trains a narrowed training for each member,
    core/SBI/set_rounds.py; and the use of each part of the input of an average, refused before, now reads each
    member, tests/test_set_checks.py.)"""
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
    refused(lambda: average(["a", held.a.id]), "'a'", "twice", f"as 'a' and as '{held.a.id}'")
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


# ── an average of narrowed trainings ─────────────────────────────────────────────────────────────────────────────────
def _held_region(cfg, held, *, lo: float = -1.0, hi: float = 1.0):
    """A region along two directions of the first member's coordinates, around the held observation at its design."""
    n = _params(cfg)
    return set_rounds.SetRegion(
        axes=torch.eye(n, dtype=torch.float64), lo=torch.full((2,), lo, dtype=torch.float64),
        hi=torch.full((2,), hi, dtype=torch.float64), theta_mean=held.a.theta_mean, theta_std=held.a.theta_std,
        level=0.999, n_directions=2, parent=held.a.id, observation_digest=held.observation.digest,
        design=tuple(_slots(held.observation)), prior_fingerprint=held.prior.fingerprint)


def _narrowed(store, cfg, held, region, *, name: str, seed: int, observation: "str | None" = None, **given):
    """A training of a narrowing round in ``region``, written as the round's trainer writes one: its round's record the
    truth beside the share of the prior the region keeps and the share of that inside the fine-step guard; narrowed
    around the observation record ``observation`` (an id), the held one when None."""
    narrowing = set_training.Narrowing(region=region, designs=set_rounds.designs_at(region, held.a),
                                       observation=held.observation.id if observation is None else observation,
                                       record={"truth": None, "prior_kept": 0.5, "inside_guard": 1.0})
    return _written(store, cfg, held.prior, held.experiment, name=name, seed=seed, narrowing=narrowing, **given)


def test_narrowed_members_of_one_region_make_a_narrowed_average(cfg, held):
    """Two trainings of one narrowing round, narrowed in one region around one observation, are averaged into a
    narrowed average: not amortized, its truncation the region's record, its parents the prior, the members, the
    parent posterior and the observation, its fingerprints the first member's (the observation's digest among them),
    its training the members and the sizes as any average's beside the first member's round and consents. It is read
    back with its region and its members, each narrowed in it; every later reading without the consent to read a
    narrowed posterior is refused under that consent, naming the observation; and its region is the one its checks
    draw inside."""
    store, n = held.store, _params(cfg)
    region = _held_region(cfg, held)
    one = _narrowed(store, cfg, held, region, name="n1", seed=13)
    two = _narrowed(store, cfg, held, region, name="n2", seed=14,
                    theta_mean=torch.linspace(0.4, -0.3, n, dtype=torch.float64),
                    theta_std=torch.linspace(1.8, 0.6, n, dtype=torch.float64), batch_frames=2 ** 18)
    average = set_average.average_sets(cfg, ["n1", "n2"], name="navg", store=store, accept=Accept(truncated=True))
    manifest = average.manifest
    assert (manifest.body["amortized"], manifest.body["truncation"]) == (False, region.as_body())
    assert manifest.parents == {"prior": held.prior.id, "member_1": one.id, "member_2": two.id,
                                "parent_posterior": held.a.id, "observation": held.observation.id}
    assert manifest.fingerprints == one.manifest.fingerprints
    assert manifest.fingerprints["x_obs"] == held.observation.digest
    training = manifest.body["training"]
    assert [entry["id"] for entry in training["averaged"]["members"]] == [one.id, two.id]
    assert (training["batch_frames"], training["call_frames"]) == (2 ** 16, 2 ** 18)
    assert training["round"] == one.manifest.body["training"]["round"] == {"truth": None, "prior_kept": 0.5,
                                                                            "inside_guard": 1.0}
    assert training["accepted"] == one.manifest.body["training"]["accepted"]
    assert training["averaged"]["accepted"] == ["truncated"], "the consent the members were read under is named"
    assert average.region.digest() == region.digest() and average.accepted == ["truncated"]
    assert set_inference.narrowed_region(average) is average.region
    with pytest.raises(Refusal) as refused:
        set_records.load_set_posterior(store, cfg, "navg")
    assert refused.value.field == "accept_truncated" and held.observation.digest in str(refused.value)
    again = set_records.load_set_posterior(store, cfg, "navg", accept=Accept(truncated=True))
    assert [member.id for member in again.members] == [one.id, two.id]
    assert {member.region.digest() for member in again.members} == {region.digest()}
    assert torch.equal(again.theta_mean, one.theta_mean) and again.region.digest() == region.digest()


def test_members_of_different_regions_are_refused(cfg, held, monkeypatch):
    """Trainings narrowed in regions that differ, another box along their directions or a region drawn around another
    observation, are refused under the posterior from their records, before any member's files are read, the first
    that differs from the first member named; and so is a training narrowed in the same region around another record
    of the same recordings, both records named, since the average's record names one observation among its parents;
    nothing is written."""
    store = held.store
    region = _held_region(cfg, held)
    _narrowed(store, cfg, held, region, name="here", seed=15)
    _narrowed(store, cfg, held, region, name="here_too", seed=16)
    _narrowed(store, cfg, held, _held_region(cfg, held, lo=-2.0, hi=2.0), name="wider", seed=17)
    _narrowed(store, cfg, held, replace(region, observation_digest="f" * 16), name="around_another", seed=18)
    _narrowed(store, cfg, held, region, name="another_record", seed=28, observation="o" * 12)
    before = _listed(store)
    with monkeypatch.context() as patch:
        patch.setattr(set_records, "load_set_posterior", _no_files)
        for refs, named in ((["here", "here_too", "wider"], "'wider'"),
                            (["here", "around_another"], "'around_another'"), (["wider", "here"], "'here'")):
            with pytest.raises(Refusal) as refused:
                set_average.average_sets(cfg, refs, name="refused", store=store)
            said = str(refused.value)
            assert refused.value.field == "posterior" and named in said and "region" in said, said
        with pytest.raises(Refusal) as refused:
            set_average.average_sets(cfg, ["here", "another_record"], name="refused", store=store,
                                     accept=Accept(truncated=True))
        said = str(refused.value)
        assert refused.value.field == "posterior" and "'another_record'" in said and "'here'" in said, said
        assert "o" * 12 in said and held.observation.id in said and "one observation" in said, said
    assert _listed(store) == before, "something was written"


def test_narrowed_and_amortized_members_together_are_refused(cfg, held, monkeypatch):
    """A narrowed training beside amortized ones, and an amortized training beside narrowed ones, are refused under the
    posterior from their records, before any member's files are read, the first that differs from the first member
    named with what it is; nothing is written."""
    store = held.store
    _narrowed(store, cfg, held, _held_region(cfg, held), name="lone_narrowed", seed=19)
    before = _listed(store)
    with monkeypatch.context() as patch:
        patch.setattr(set_records, "load_set_posterior", _no_files)
        for refs, named, what in ((["a", "b", "lone_narrowed"], "'lone_narrowed'", "is narrowed"),
                                  (["lone_narrowed", "a"], "'a'", "is amortized")):
            with pytest.raises(Refusal) as refused:
                set_average.average_sets(cfg, refs, name="refused", store=store)
            said = str(refused.value)
            assert refused.value.field == "posterior" and named in said and what in said, said
    assert _listed(store) == before, "something was written"


def test_narrowed_members_are_averaged_only_with_the_consent_to_read_them(cfg, held, monkeypatch):
    """The trainings of one narrowing round are averaged only with the consent to read a narrowed posterior: without
    it, or with the consent to read another observation alone, they are refused under that consent, the key the set
    posterior loader refuses a narrowed posterior under, naming the observation their region was drawn around, from
    their records, before any member's files are read; nothing is written. Given it, the average is written, and its
    record names the consent its members were read under; an average of amortized members names none."""
    store = held.store
    region = _held_region(cfg, held)
    _narrowed(store, cfg, held, region, name="asked_1", seed=24)
    _narrowed(store, cfg, held, region, name="asked_2", seed=25)
    before = _listed(store)
    with monkeypatch.context() as patch:
        patch.setattr(set_records, "load_set_posterior", _no_files)
        for accept in (None, Accept(other_observation=True)):
            with pytest.raises(Refusal) as refused:
                set_average.average_sets(cfg, ["asked_1", "asked_2"], name="refused", store=store, accept=accept)
            said = str(refused.value)
            assert refused.value.field == "accept_truncated" and held.observation.digest in said, said
            assert "'asked_1'" in said and "--" not in said, said
    assert _listed(store) == before, "something was written"
    average = set_average.average_sets(cfg, ["asked_1", "asked_2"], name="asked", store=store,
                                       accept=Accept(truncated=True, other_observation=True))
    assert average.manifest.body["training"]["averaged"]["accepted"] == ["truncated"]
    assert "accepted" not in held.avg.manifest.body["training"]["averaged"]


#: Each arm of the holding of the members to one design, by the part of the second member's record changed (in its
#: conditioning, unless said), the change, and the words its refusal ends on after naming the two members.
_ARMS = {
    "the prior trained from": (("parents", "prior"), "20990101T000000",
                               "the prior it was trained from: 20990101T000000, and {prior}."),
    "the prior's record": (("prior",), {"id": "20990101T000000", "model": "elsewhere"},
                           "the prior it was trained from."),
    "experiment": (("experiment", "name"), "another",
                   "the experiment it was trained on (its frame interval, channels or family)."),
    "sets": (("sets",), [], "the statistic sets it reads."),
    "learned": (("learned",), False, "whether it reads the learned part."),
    "encoder": (("encoder", "width"), -1, "the encoder's shape."),
    "flow": (("flow",), {"transforms": -1}, "the flow's shape."),
    "simulator_version": (("simulator_version",), -1, "the simulator's version."),
    "record_clock": (("record_clock",), -1, "the record clock."),
    "step_divisor": (("step_divisor",), 2, "the step divisor."),
    "length_grid": (("length_grid",), [1], "the grid of lengths it drew from."),
    "width": (("width",), -1, "the representation's width."),
    "the rest of its conditioning": (("extra",), 1, "what its record says it was trained on (extra)."),
    "box": (("transform", "nd_lows"), [-1.0], "its box (the inferred parameters, their ends or the log box)."),
}
#: Each refusal of an average's reading, by the part of its record or a member's changed, and the words it holds.
_READINGS = {
    "parents": "as its member 2, and its parents name 20990101T000000 there: it was changed since it was written.",
    "conditioning": "whose record no longer says what the average's says it was trained on: it was changed since the "
                    "average was written.",
    "count": "averages 1 posteriors, and an average holds 2 to 8: it was changed since it was written.",
    "region": "narrowed in another region than the average's: it was changed since the average was written.",
}


def _edited(path: Path, edit) -> str:
    """The manifest at ``path`` changed by ``edit`` and written back; its text as it was."""
    kept = path.read_text(encoding="utf-8")
    document = json.loads(kept)
    edit(document)
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return kept


@pytest.mark.parametrize("arm", [*_ARMS, *(f"reading: {part}" for part in _READINGS)])
def test_each_refusal_of_an_average_stands_alone(cfg, held, tmp_path, arm):
    """Each arm of the holding of the members to one design, the second member's record changed in that part alone,
    refuses under the posterior by its own message, naming both members and that part: the prior it was trained from,
    each part of its conditioning in turn (the prior's record, the experiment, the statistic sets, the learned part,
    the encoder's and the flow's shapes, the simulator's version, the record clock, the step divisor, the grid of
    lengths, the width), the rest of its conditioning and its box. And each refusal of an average's reading, the
    record changed by hand in that part alone, by its own message, naming the member: a member its parents name
    otherwise, a member whose conditioning no longer agrees, a count of members outside two to eight, and, for a
    narrowed average, a member narrowed in another region than the average's."""
    if not arm.startswith("reading: "):
        (*where, key), value, words = _ARMS[arm]
        first, second = held.a.manifest, held.b.manifest
        changed = SimpleNamespace(id=second.id, name=second.name, parents=dict(second.parents),
                                  body=json.loads(json.dumps(second.body)))
        if where == ["parents"]:
            place = changed.parents
        elif where == ["transform"]:
            place = changed.body["transform"]
        else:
            place = changed.body["conditioning"]
            for part in where:
                place = place[part]
        place[key] = value
        with pytest.raises(Refusal) as refused:
            set_average._refuse_disagreeing([first, changed])
        said = (f"The posteriors averaged are trainings of one design, and 'b' differs from 'a' in "
                f"{words.format(prior=held.prior.id)}")
        assert (refused.value.field, str(refused.value)) == ("posterior", said)
        return
    part = arm.removeprefix("reading: ")
    store, prior = _store_and_prior(cfg, tmp_path)
    if part == "region":
        region = replace(_held_region(cfg, held), parent="20990101T000001")
        one, two = (_narrowed(store, cfg, held, region, name=name, seed=seed)
                    for name, seed in (("one", 5), ("two", 6)))
    else:
        one, two = _pair(store, cfg, prior, _experiment())
    average = set_average.average_sets(cfg, ["one", "two"], name="avg", store=store, accept=Accept(truncated=True))

    def cut(m):
        averaged = m["body"]["training"]["averaged"]
        averaged["members"] = averaged["members"][:1]

    if part == "parents":
        _edited(average.path / "manifest.json", lambda m: m["parents"].update(member_2="20990101T000000"))
    elif part == "count":
        _edited(average.path / "manifest.json", cut)
    elif part == "conditioning":
        _edited(two.path / "manifest.json", lambda m: m["body"]["conditioning"].update(extra=1))
    else:
        _edited(two.path / "manifest.json", lambda m: m["body"]["truncation"].update(lo=[-2.0, -2.0]))
    with pytest.raises(Refusal) as refused:
        set_records.load_set_posterior(store, cfg, "avg", accept=Accept(truncated=True))
    said = str(refused.value)
    assert refused.value.field == "posterior" and said.startswith("Posterior 'avg' "), said
    assert _READINGS[part] in said, said
    if part != "count":
        assert f"the posterior 'two' ({two.id})" in said, said


def test_a_refused_average_writes_no_line_of_its_own(cfg, tmp_path, monkeypatch, caplog):
    """An average refused, its members not trainings of one design or a member that cannot be read, says nothing of
    its own: its first line, naming the members, comes once they are read and held to one another."""
    store, prior = _store_and_prior(cfg, tmp_path)
    _written(store, cfg, prior, _experiment(), name="one", seed=5)
    _written(store, cfg, prior, _experiment(1.0, 1.5), name="shorter", seed=6)
    _written(store, cfg, prior, _experiment(), name="two", seed=7)
    caplog.set_level(logging.INFO, logger="core")
    with pytest.raises(Refusal):
        set_average.average_sets(cfg, ["one", "shorter"], name="avg", store=store)

    def unreadable(*_args, **_kwargs):
        raise Refusal("Posterior 'two' was changed since it was written.", field="posterior")

    with monkeypatch.context() as patch:
        patch.setattr(set_records, "load_set_posterior", unreadable)
        with pytest.raises(Refusal):
            set_average.average_sets(cfg, ["one", "two"], name="avg", store=store)
    assert [record.getMessage() for record in caplog.records if record.name == set_average.__name__] == []
    set_average.average_sets(cfg, ["one", "two"], name="avg", store=store)
    said = [record.getMessage() for record in caplog.records if record.name == set_average.__name__]
    assert said and said[0].startswith("[sets] an average of 2 set posteriors, 'one', 'two'"), said


def test_sets_average_from_the_command_line(cfg, held, tmp_path, monkeypatch, capsys):
    """``sets average`` writes the average of the posteriors named, in their order, and reports it; the trainings of a
    narrowing round it averages only given --accept-truncated, which it hands on as the other modes of sets do, the
    refusal without it naming that flag, and the record naming the consent; each refusal of the members names
    --posterior, and nothing is written."""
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
    assert "accepted" not in loaded.manifest.body["training"]["averaged"]
    region = _held_region(cfg, held)
    narrowed = [_narrowed(store, cfg, held, region, name=name, seed=seed) for name, seed in (("n1", 26), ("n2", 27))]
    before = _listed(store)
    assert main([*argv, "--posterior", "n1", "--posterior", "n2", "--name", "navg"]) == 1
    refused = [line for line in capsys.readouterr().err.splitlines() if ": refused: " in line]
    assert len(refused) == 1 and refused[0].endswith("(--accept-truncated)"), refused
    assert _listed(store) == before
    assert main([*argv, "--posterior", "n1", "--posterior", "n2", "--name", "navg", "--accept-truncated"]) == 0
    assert "[prism] posterior navg__" in capsys.readouterr().out
    average = set_records.load_set_posterior(store, cfg, "navg", accept=Accept(truncated=True))
    assert [member.id for member in average.members] == [member.id for member in narrowed]
    assert average.manifest.body["training"]["averaged"]["accepted"] == ["truncated"]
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
                                                        sets=[("numbers:generic", len(_GENERIC[0].names))])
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


# ── an averaged training ─────────────────────────────────────────────────────────────────────────────────────────────
def _Averaging(average, trainings, member, seeds, finished, names=None, asked=None):
    """A training's place in an average, as the trainer takes it; unless given, the trainings named after the average,
    as a run all of whose names were free names them, and the average asked for the name it is written under."""
    names = tuple(f"{average}_{k}" if average else "" for k in range(1, trainings + 1)) if names is None else names
    return set_training.Averaging(average, trainings, member, seeds, finished, names,
                                  average if asked is None else asked)


#: The kept training of an average the resume tests stand in for, by its id.
_KEPT = "20260101T000000"


def _store_and_prior(cfg, folder: Path):
    """A store of its own in ``folder`` and a prior written to it and read back."""
    store = ArtifactStore(folder / "store")
    return store, store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)


class _Trainer:
    """A stand-in for the set trainer's training (``set_training.trained_posterior``): every call's keywords recorded,
    and a set posterior written as ``_written`` writes one, under the name handed and from the seed handed, each knob
    resolved and held where the trainer's records hold it: its record's configuration the rows of a pass and of the
    validation, the most passes and the frames measured, the seed, the learned part's choice and the place in an average
    it was handed, and no wall-clock budget; its training block the rows and the passes again, and the budget in its
    recipe alone. At the call of the member ``stop_at`` a stop like a Ctrl-C comes before anything is written, carrying
    ``kept`` as its kept training when given."""

    def __init__(self, cfg, experiment, *, stop_at: "int | None" = None, kept=None):
        self.cfg, self.experiment, self.stop_at, self.kept, self.calls = cfg, experiment, stop_at, kept, []

    def __call__(self, _cfg, prior, _experiment, **kwargs):
        self.calls.append(kwargs)
        averaging = kwargs.get("averaging")
        if averaging is not None and averaging.member == self.stop_at:
            stop = KeyboardInterrupt()
            if self.kept is not None:
                stop.kept_fit = self.kept
            raise stop
        knobs = set_training.resolved_knobs(**{key: kwargs[key] for key in ("wall_s", "pass_rows",
                                                                            "validation_rows", "batch_frames",
                                                                            "call_frames", "max_passes")})
        sizes = {key: knobs[key] for key in ("pass_rows", "validation_rows", "max_passes")}
        config = {**sizes, "batch_frames": 2 ** 17, "call_frames": 2 ** 19, "seed": kwargs["seed"],
                  "learned": kwargs["learned"], **({} if averaging is None else {"averaging": averaging.as_config()})}
        recipe = set_training.SetRecipe(wall_s=knobs["wall_s"])
        training = {"recipe": {"lr": recipe.lr, "clip": recipe.clip, "halve_after": recipe.halve_after,
                               "stop_after": recipe.stop_after, "min_delta": recipe.min_delta, "wall_s": recipe.wall_s},
                    "seed": kwargs["seed"], "learned": kwargs["learned"], **sizes}
        return _written(kwargs["store"], self.cfg, prior, self.experiment, name=kwargs["name"], seed=kwargs["seed"],
                        config=config, training=training)

    def made(self) -> list:
        """Each call's seed, name and place in an average, in their order."""
        return [(call["seed"], call["name"], call.get("averaging")) for call in self.calls]


def _places(made) -> list:
    """``_Trainer.made``'s calls but the ids of the trainings finished before each, which another store names
    otherwise: each call's seed, its name, and its place's average, count, number, seeds, names and name asked for."""
    return [(seed, name, place.average, place.trainings, place.member, place.seeds, place.names, place.asked)
            for seed, name, place in made]


def _averaged(monkeypatch) -> list:
    """Every call of the average recorded, each going on to the average itself: its members and its keywords."""
    calls, average = [], set_average.average_sets

    def recorded(cfg, posteriors, **kwargs):
        calls.append((list(posteriors), kwargs))
        return average(cfg, posteriors, **kwargs)

    monkeypatch.setattr(set_average, "average_sets", recorded)
    return calls


def _handed(store, **given) -> dict:
    """The keywords an averaged training hands each member's training beside its seed, its name and its place: the
    call's, at ``train_averaged_sets``' defaults but those ``given``, its store, and no kept training to resume."""
    return {"sets": None, "learned": True, "wall_s": None, "pass_rows": None, "validation_rows": None,
            "batch_frames": None, "call_frames": None, "max_passes": None, "device": "cuda", "note": "",
            "if_name_taken": "refuse", "store": store, "resume_fit": None, **given}


def _said(caplog) -> list:
    return [record.getMessage() for record in caplog.records if record.getMessage().startswith("[sets]")]


def test_one_training_is_the_set_trainer_s_own(cfg, tmp_path, monkeypatch):
    """One training is the set trainer's own, ``train_sets``, handed every argument as given and nothing more: no place
    in an average, and nothing averaged. Its seed, when none is given, is drawn and handed on, a whole number below
    2^31, and every other argument at the trainer's own default."""
    store, prior = _store_and_prior(cfg, tmp_path)
    experiment = _experiment()
    defaults = {key: parameter.default for key, parameter in inspect.signature(set_training.train_sets).parameters.items()
                if parameter.kind is inspect.Parameter.KEYWORD_ONLY and key != "seed"}
    handed = []
    monkeypatch.setattr(set_training, "train_sets", lambda *args, **kwargs: handed.append((args, kwargs)) or "trained")
    monkeypatch.setattr(set_training, "trained_posterior", _spent)
    monkeypatch.setattr(set_average, "average_sets", _spent)
    given = dict(sets=(("generic", None), ("features", None)), learned=False, seed=4, wall_s=60.0, pass_rows=64,
                 validation_rows=32, batch_frames=2 ** 17, call_frames=2 ** 19, max_passes=2, device="cuda", name="one",
                 note="n", store=store, resume_fit=None, if_name_taken="unnamed")
    assert set_average.train_averaged_sets(cfg, prior, experiment, trainings=1, **given) == "trained"
    ((args, kwargs),) = handed
    assert args[1] is prior and args[2] is experiment and kwargs == given
    handed.clear()
    assert set_average.train_averaged_sets(cfg, prior, experiment, store=store) == "trained"
    ((_args, kwargs),) = handed
    assert {key: value for key, value in kwargs.items() if key != "seed"} == {**defaults, "store": store}
    assert type(kwargs["seed"]) is int and 0 <= kwargs["seed"] < 2 ** 31


def test_k_trainings_run_in_turn_each_from_its_own_seed_then_are_averaged(cfg, tmp_path, monkeypatch):
    """Three trainings from the seed 4 are trained in turn from the seeds 4, 5 and 6, as ``avg_1`` to ``avg_3``, each
    handed its place in the average, the trainings before it finished, and every other argument as given; then the three
    are averaged as ``avg``, in their order, with the call's note, the average holding them as its members."""
    store, prior = _store_and_prior(cfg, tmp_path)
    experiment = _experiment()
    trainer, averaged = _Trainer(cfg, experiment), _averaged(monkeypatch)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)
    monkeypatch.setattr(set_training, "train_sets", _spent)
    average = set_average.train_averaged_sets(cfg, prior, experiment, trainings=3, seed=4, pass_rows=64, name="avg",
                                              note="three", store=store)
    ids = [store.get("posterior", f"avg_{k}").id for k in (1, 2, 3)]
    seeds = (4, 5, 6)
    assert trainer.made() == [(4, "avg_1", _Averaging("avg", 3, 1, seeds, ())),
                              (5, "avg_2", _Averaging("avg", 3, 2, seeds, (ids[0],))),
                              (6, "avg_3", _Averaging("avg", 3, 3, seeds, (ids[0], ids[1])))]
    for call in trainer.calls:
        assert {key: value for key, value in call.items() if key not in ("seed", "name", "averaging")} == _handed(
            store, pass_rows=64, note="three")
    assert averaged == [(ids, {"name": "avg", "note": "three", "store": store, "if_name_taken": "refuse"})]
    assert average.name == "avg" and [member.id for member in average.members] == ids


def test_blank_seeds_are_drawn_distinct_and_recorded(cfg, tmp_path, monkeypatch):
    """With no seed given, four trainings take four seeds drawn distinct, each a whole number below 2^31: every member is
    handed them all, in its place, its own its training's seed, and each member's record holds them."""
    store, prior = _store_and_prior(cfg, tmp_path)
    experiment = _experiment()
    trainer = _Trainer(cfg, experiment)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)
    set_average.train_averaged_sets(cfg, prior, experiment, trainings=4, name="avg", store=store)
    seeds = trainer.calls[0]["averaging"].seeds
    assert len(set(seeds)) == 4 and all(type(seed) is int and 0 <= seed < 2 ** 31 for seed in seeds), seeds
    assert [seed for seed, _name, _place in trainer.made()] == list(seeds)
    assert all(place.seeds == seeds for _seed, _name, place in trainer.made())
    assert [store.get("posterior", f"avg_{k}").config["averaging"]["seeds"] for k in range(1, 5)] == [list(seeds)] * 4


class _Untouched:
    """A store nothing may be read from or written to."""

    def __getattr__(self, name):
        raise AssertionError(f"the store was touched ({name}) before the count of trainings was refused")


@pytest.mark.parametrize("trainings", [0, 9, True, 1.5, "3"])
def test_a_count_of_trainings_outside_one_to_eight_is_refused_before_anything_is_read(cfg, monkeypatch, trainings):
    """A count of trainings that is not a whole number from 1 to 8 is refused under the count, before any store, kept
    training, posterior or trainer is reached, whatever else is given."""
    for module, name in ((set_training, "train_sets"), (set_training, "trained_posterior"),
                         (set_average, "average_sets"), (set_fit_state, "kept_set_fit"),
                         (set_records, "load_set_posterior")):
        monkeypatch.setattr(module, name, _spent)
    with pytest.raises(Refusal) as refused:
        set_average.train_averaged_sets(cfg, None, None, trainings=trainings, seed=4, resume_fit=_KEPT,
                                        store=_Untouched())
    assert refused.value.field == "trainings", (refused.value.field, str(refused.value))
    assert "1" in str(refused.value) and "8" in str(refused.value) and repr(trainings) in str(refused.value)


def test_a_taken_member_name_is_refused_before_the_first_training(cfg, tmp_path, monkeypatch):
    """The name one of the trainings would take, here the second's, taken by another posterior: refused under the name
    before the first training, a taken name refused as the call's default says, and nothing trained."""
    store, prior = _store_and_prior(cfg, tmp_path)
    experiment = _experiment()
    _written(store, cfg, prior, experiment, name="avg_2", seed=1)
    trainer = _Trainer(cfg, experiment)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)
    monkeypatch.setattr(set_average, "average_sets", _spent)
    with pytest.raises(Refusal) as refused:
        set_average.train_averaged_sets(cfg, prior, experiment, trainings=3, seed=4, name="avg", store=store)
    assert refused.value.field == "name" and "'avg_2'" in str(refused.value), str(refused.value)
    assert trainer.calls == []


def test_a_taken_member_name_is_refused_or_unnamed_before_any_training(cfg, tmp_path, monkeypatch, caplog):
    """The trainings' names and the average's follow the call's choice for a taken name, each checked before any
    training: refused, the average's own name taken, under the name, nothing trained; or, asked to, each name taken
    left out and said, the others kept, the first and third trainings named, the second and the average unnamed, its
    place naming no average, and each training handed the choice for a name taken meanwhile."""
    store, prior = _store_and_prior(cfg, tmp_path)
    experiment = _experiment()
    _written(store, cfg, prior, experiment, name="avg", seed=1)
    _written(store, cfg, prior, experiment, name="avg_2", seed=2)
    trainer, averaged = _Trainer(cfg, experiment), _averaged(monkeypatch)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)
    with pytest.raises(Refusal) as refused:
        set_average.train_averaged_sets(cfg, prior, experiment, trainings=3, seed=4, name="avg", store=store)
    assert refused.value.field == "name" and "'avg'" in str(refused.value), str(refused.value)
    assert trainer.calls == [] and averaged == []
    caplog.set_level(logging.INFO, logger="core")
    average = set_average.train_averaged_sets(cfg, prior, experiment, trainings=3, seed=4, name="avg", store=store,
                                              if_name_taken="unnamed")
    assert [name for _seed, name, _place in trainer.made()] == ["avg_1", "", "avg_3"]
    assert {place.average for _seed, _name, place in trainer.made()} == {""}
    assert {(place.names, place.asked) for _seed, _name, place in trainer.made()} == {(("avg_1", "", "avg_3"), "avg")}
    assert {call["if_name_taken"] for call in trainer.calls} == {"unnamed"}
    assert averaged[0][1]["name"] == "" and average.name == ""
    said = _said(caplog)
    for taken in ("'avg_2'", "'avg'"):
        assert any(taken in line and "without a name" in line for line in said), (taken, said)


def test_a_stop_in_training_two_carries_the_finished_member_and_the_kept_training(cfg, tmp_path, monkeypatch):
    """A stop during the second of three trainings leaves the first finished, which the exception carries as
    ``finished``, beside the second's kept training as ``kept_fit``; nothing is averaged."""
    store, prior = _store_and_prior(cfg, tmp_path)
    experiment = _experiment()
    kept = SimpleNamespace(id=_KEPT)
    monkeypatch.setattr(set_training, "trained_posterior", _Trainer(cfg, experiment, stop_at=2, kept=kept))
    averaged = _averaged(monkeypatch)
    with pytest.raises(KeyboardInterrupt) as stop:
        set_average.train_averaged_sets(cfg, prior, experiment, trainings=3, seed=4, name="avg", store=store)
    assert stop.value.finished == (store.get("posterior", "avg_1").id,) and stop.value.kept_fit is kept
    assert averaged == [] and [row.name for row in store.list("posterior") if row.complete] == ["avg_1"]


def _kept_place(place, *, seed: int, name: str, id: str = _KEPT):
    """A kept training standing in for one the set fit state lists: its id, its record's configuration holding its
    place in an average (none when ``place`` is None), its seed among its settings and its posterior's name."""
    return SimpleNamespace(id=id, config={} if place is None else {"averaging": place.as_config()},
                           identity={"settings": {"seed": seed}}, posterior_name=name, region=None)


def _stopped_in_the_second(cfg, folder: Path, monkeypatch):
    """Three trainings of ``avg`` from the seed 4, stopped during the second, in a store of their own: the store, its
    prior, the experiment, the first's id and the second's place."""
    store, prior = _store_and_prior(cfg, folder)
    experiment = _experiment()
    stopped = _Trainer(cfg, experiment, stop_at=2, kept=SimpleNamespace(id=_KEPT))
    monkeypatch.setattr(set_training, "trained_posterior", stopped)
    with pytest.raises(KeyboardInterrupt):
        set_average.train_averaged_sets(cfg, prior, experiment, trainings=3, seed=4, name="avg", store=store)
    return store, prior, experiment, store.get("posterior", "avg_1").id, stopped.calls[1]["averaging"]


@pytest.mark.parametrize("count", [{"trainings": 3}, {}], ids=["the-count-given", "the-count-left-as-it-is"])
def test_a_resume_of_training_two_goes_on_to_three_and_the_average(cfg, tmp_path, monkeypatch, count):
    """Three trainings stopped during the second, resumed from its kept training with no seed given, and the count of
    trainings given or left as it is, which takes the count its place holds: the second resumed from it at its own
    seed, under its own name and in its place, the third trained after it, and the three averaged, the same seeds,
    names and order as a run never stopped."""
    store, prior, experiment, first, place = _stopped_in_the_second(cfg, tmp_path / "stopped", monkeypatch)
    assert place == _Averaging("avg", 3, 2, (4, 5, 6), (first,))
    kept = _kept_place(place, seed=5, name="avg_2")
    monkeypatch.setattr(set_fit_state, "kept_set_fit", lambda _store, ref: kept if ref == _KEPT else _spent())
    trainer, averaged = _Trainer(cfg, experiment), _averaged(monkeypatch)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)
    average = set_average.train_averaged_sets(cfg, prior, experiment, name="avg", resume_fit=_KEPT, store=store,
                                              **count)
    second, third = (store.get("posterior", name).id for name in ("avg_2", "avg_3"))
    assert [call["resume_fit"] for call in trainer.calls] == [_KEPT, None]
    assert trainer.made() == [(5, "avg_2", place), (6, "avg_3", _Averaging("avg", 3, 3, (4, 5, 6), (first, second)))]
    assert averaged[0][0] == [first, second, third] and [member.id for member in average.members] == [first, second,
                                                                                                         third]
    whole_store, whole_prior = _store_and_prior(cfg, tmp_path / "whole")
    whole = _Trainer(cfg, experiment)
    monkeypatch.setattr(set_training, "trained_posterior", whole)
    set_average.train_averaged_sets(cfg, whole_prior, experiment, trainings=3, seed=4, name="avg", store=whole_store)
    assert _places([(4, "avg_1", _Averaging("avg", 3, 1, (4, 5, 6), ())), *trainer.made()]) == _places(whole.made())


def test_a_resume_refuses_another_count_a_gone_member_or_another_seed(cfg, tmp_path, monkeypatch):
    """A kept training of the second of three, resumed: with a count of trainings other than three and other than one,
    the count left as it is, under the count, saying both; with a seed other than its own, under the seed; with a name other than the one its average was asked
    for, under the name; and, under the kept training, a kept training of its own resumed as one of three, and one
    whose finished first training no longer reads or is gone. Each before anything is trained."""
    store, prior, experiment, first, place = _stopped_in_the_second(cfg, tmp_path, monkeypatch)
    kept, alone = _kept_place(place, seed=5, name="avg_2"), _kept_place(None, seed=5, name="", id="20260101T000001")
    monkeypatch.setattr(set_fit_state, "kept_set_fit", lambda _store, ref: {kept.id: kept, alone.id: alone}[ref])
    trainer = _Trainer(cfg, experiment)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)
    monkeypatch.setattr(set_training, "train_sets", _spent)
    monkeypatch.setattr(set_average, "average_sets", _spent)

    def refused(field, *said, **given):
        with pytest.raises(Refusal) as error:
            set_average.train_averaged_sets(cfg, prior, experiment,
                                            **{"trainings": 3, "name": "avg", "resume_fit": _KEPT, "store": store,
                                               **given})
        assert error.value.field == field, (field, error.value.field, str(error.value))
        for words in said:
            assert words in str(error.value), (words, str(error.value))
        assert trainer.calls == []

    refused("trainings", "with 3 trainings, or with the count left as it is, not 2", trainings=2)
    refused("trainings", "with 3 trainings", "not 4", trainings=4)
    refused("seed", "seed 5", seed=9)
    refused("name", "'avg'", name="other")
    refused("resume_fit", alone.id, "of its own", resume_fit=alone.id)

    def unreadable(*_args, **_kwargs):
        raise Refusal("Posterior 'avg_1' was changed since it was written.", field="posterior")

    with monkeypatch.context() as patch:
        patch.setattr(set_records, "load_set_posterior", unreadable)
        refused("resume_fit", first, "changed")
    store.delete("posterior", "avg_1")
    refused("resume_fit", first, "no longer")


def test_a_resume_with_a_renamed_experiment_is_refused_before_any_training(cfg, tmp_path, monkeypatch):
    """A kept training of the second of three resumed with its experiment renamed, or with its file changed under the
    same name, is refused under the kept training before anything is trained or averaged, naming the training finished
    before it: that one was trained on the experiment as its file then was, and an average holds trainings of one
    experiment alone. The refusal says what differs: the name, the experiment's then and the one given, or, the name
    the same, that its file has changed since."""
    store, prior, experiment, first, place = _stopped_in_the_second(cfg, tmp_path, monkeypatch)
    kept = _kept_place(place, seed=5, name="avg_2")
    monkeypatch.setattr(set_fit_state, "kept_set_fit", lambda _store, ref: kept if ref == _KEPT else _spent())
    trainer = _Trainer(cfg, experiment)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)
    monkeypatch.setattr(set_average, "average_sets", _spent)
    for given, differs in ((replace(experiment, name="renamed"), f"the experiment '{experiment.name}', and 'renamed' is "
                                                                 f"given: "),
                           (replace(experiment, about="the same name, its file changed since"),
                            f"the experiment '{experiment.name}' as its file was then, and its file has changed since: ")):
        with pytest.raises(Refusal) as refused:
            set_average.train_averaged_sets(cfg, prior, given, trainings=3, resume_fit=_KEPT, store=store)
        said = str(refused.value)
        assert refused.value.field == "resume_fit" and f"the training {first} finished before it was trained on " \
                                                       f"{differs}" in said, said
        assert trainer.calls == []
    with pytest.raises(_Spent):
        set_average.train_averaged_sets(cfg, prior, experiment, trainings=3, resume_fit=_KEPT, store=store)
    assert [call["resume_fit"] for call in trainer.calls] == [_KEPT, None], "the experiment as it was resumes"


def test_the_lines_say_which_training_of_how_many(cfg, tmp_path, monkeypatch, caplog):
    """Before each training a line names its number, the count, the average and its seed, and before the average one
    says how many are averaged into it; an average with no name is said to be unnamed."""
    store, prior = _store_and_prior(cfg, tmp_path)
    experiment = _experiment()
    monkeypatch.setattr(set_training, "trained_posterior", _Trainer(cfg, experiment))
    caplog.set_level(logging.INFO, logger="core")
    lines = ("[sets] training ", "[sets] the 2 trainings")
    set_average.train_averaged_sets(cfg, prior, experiment, trainings=2, seed=4, name="avg", store=store)
    assert [line for line in _said(caplog) if line.startswith(lines)] == [
        "[sets] training 1 of 2 for the average 'avg', seed 4.", "[sets] training 2 of 2 for the average 'avg', seed 5.",
        "[sets] the 2 trainings are averaged into 'avg'."]
    caplog.clear()
    set_average.train_averaged_sets(cfg, prior, experiment, trainings=2, seed=7, store=store)
    assert [line for line in _said(caplog) if line.startswith(lines)] == [
        "[sets] training 1 of 2 for an unnamed average, seed 7.", "[sets] training 2 of 2 for an unnamed average, seed 8.",
        "[sets] the 2 trainings are averaged, the average unnamed."]


def test_continue_after_a_stop_between_trainings_reaches_the_same_average(cfg, tmp_path, monkeypatch):
    """A stop between the first and the second of three trainings keeps no training: the exception carries the first,
    finished, and no kept training, and the first is listed among the unfinished averages. Continuing after it, given
    nothing else, trains the second and the third from the average's seeds and under its names, and averages the
    three, the same seeds, names and order as a run never stopped; once the average is written, nothing is listed."""
    whole_store, whole_prior = _store_and_prior(cfg, tmp_path / "whole")
    experiment = _experiment()
    whole = _Trainer(cfg, experiment)
    monkeypatch.setattr(set_training, "trained_posterior", whole)
    never = set_average.train_averaged_sets(cfg, whole_prior, experiment, trainings=3, seed=4, name="avg",
                                            store=whole_store)
    store, prior = _store_and_prior(cfg, tmp_path / "stopped")
    stopped = _Trainer(cfg, experiment, stop_at=2)
    monkeypatch.setattr(set_training, "trained_posterior", stopped)
    with pytest.raises(KeyboardInterrupt) as stop:
        set_average.train_averaged_sets(cfg, prior, experiment, trainings=3, seed=4, name="avg", store=store)
    first = store.get("posterior", "avg_1").id
    assert stop.value.finished == (first,) and not hasattr(stop.value, "kept_fit")
    assert [m.id for m in set_average.unfinished_averages(store)] == [first]
    trainer = _Trainer(cfg, experiment)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)
    average = set_average.train_averaged_sets(cfg, prior, experiment, continue_after=first, store=store)
    assert [call["resume_fit"] for call in trainer.calls] == [None, None]
    assert _places(stopped.made()[:1] + trainer.made()) == _places(whole.made())
    assert trainer.calls[0]["averaging"].finished == (first,)
    assert average.name == never.name == "avg" and average.members[0].id == first
    seeds = [[store_.get("posterior", member.id).config["seed"] for member in made.members]
             for store_, made in ((store, average), (whole_store, never))]
    assert seeds == [[4, 5, 6], [4, 5, 6]]
    assert set_average.unfinished_averages(store) == []


@pytest.fixture(scope="module")
def unfinished(cfg, tmp_path_factory):
    """A store of averaged trainings, each stopped between two of its trainings and keeping none, each from the seed 4
    at the trainer's default sizes: ``avg``, the first of three finished; ``g``, the first two of three; ``h``, the first
    two of three, the first deleted since; ``done``, two trainings averaged; and ``alone``, a training of its own."""
    store, prior = _store_and_prior(cfg, tmp_path_factory.mktemp("unfinished"))
    experiment = _experiment()
    _written(store, cfg, prior, experiment, name="alone", seed=1)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(set_training, "trained_posterior", _Trainer(cfg, experiment))
        set_average.train_averaged_sets(cfg, prior, experiment, trainings=2, seed=4, name="done", store=store)
        for name, stop_at in (("avg", 2), ("g", 3), ("h", 3)):
            patch.setattr(set_training, "trained_posterior", _Trainer(cfg, experiment, stop_at=stop_at))
            with pytest.raises(KeyboardInterrupt):
                set_average.train_averaged_sets(cfg, prior, experiment, trainings=3, seed=4, name=name, store=store)
    store.delete("posterior", "h_1")
    ids = {name: store.get("posterior", name).id for name in ("avg_1", "g_1", "g_2", "h_2", "done_1", "alone")}
    return SimpleNamespace(store=store, prior=prior, experiment=experiment, ids=ids)


def test_unfinished_averages_lists_a_group_with_no_average(unfinished, monkeypatch):
    """The unfinished averages are, newest first, the newest finished training of each average not written: of ``g``,
    its second; of ``avg``, its first. Not a training of its own, nor a training of an average written, nor one whose
    earlier training is gone; and not one whose next training is kept, which is resumed instead."""
    ids = unfinished.ids
    assert [m.id for m in set_average.unfinished_averages(unfinished.store)] == [ids["g_2"], ids["avg_1"]]
    assert [set_average.continued_as(m) for m in set_average.unfinished_averages(unfinished.store)] == ["training"] * 2
    next_kept = _kept_place(_Averaging("avg", 3, 2, (4, 5, 6), (ids["avg_1"],)), seed=5, name="avg_2")
    monkeypatch.setattr(set_fit_state, "kept_set_fits", lambda _store: [next_kept])
    assert [m.id for m in set_average.unfinished_averages(unfinished.store)] == [ids["g_2"]]


def test_a_training_of_a_round_of_an_average_is_listed_and_goes_on_as_a_round_alone(cfg, held, tmp_path, monkeypatch):
    """The first training of a narrowing round of an average of three, finished, narrowed in the round's region and
    holding its place, its round stopped before the second: it is listed among the averages begun and not written, its
    record holding its region and naming its parent posterior and its observation, since its round is continued after
    it. An averaged training is refused it, continued after it or resumed from a kept training of its round, under the
    training continued after or the kept training, before anything is trained: a round's training goes on as a
    round."""
    store = ArtifactStore(tmp_path / "round")
    place = _Averaging("r", 3, 1, (21, 22, 23), ())
    region = _held_region(cfg, held)
    first = _narrowed(store, cfg, held, region, name="r_1", seed=21, config={"averaging": place.as_config()})
    (listed,) = set_average.unfinished_averages(store)
    assert listed.id == first.id and listed.body["truncation"] == region.as_body()
    assert (listed.parents["parent_posterior"], listed.parents["observation"]) == (held.a.id, held.observation.id)
    assert set_average.continued_as(listed) == "round"
    trainer = _Trainer(cfg, held.experiment)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)
    with pytest.raises(Refusal) as refused:
        set_average.train_averaged_sets(cfg, held.prior, held.experiment, continue_after="r_1", store=store)
    said = str(refused.value)
    assert refused.value.field == "continue_after" and "narrowing round" in said and "'r_1'" in said, said
    assert "as a round" in said and "--" not in said, said
    kept = _kept_place(_Averaging("r", 3, 2, (21, 22, 23), (first.id,)), seed=22, name="r_2")
    kept.region = region.as_body()
    monkeypatch.setattr(set_fit_state, "kept_set_fit", lambda _store, ref: kept)
    with pytest.raises(Refusal) as refused:
        set_average.train_averaged_sets(cfg, held.prior, held.experiment, trainings=3, resume_fit=_KEPT, store=store)
    said = str(refused.value)
    assert refused.value.field == "resume_fit" and "narrowing round" in said and _KEPT in said, said
    assert "as a round" in said and "--" not in said, said
    assert trainer.calls == []


@pytest.mark.parametrize("given, field, said", [
    (lambda ids: dict(continue_after=ids["avg_1"], resume_fit=_KEPT), "continue_after", "resume"),
    (lambda ids: dict(continue_after="nowhere"), "continue_after", "'nowhere'"),
    (lambda ids: dict(continue_after="alone"), "continue_after", "of its own"),
    (lambda ids: dict(continue_after="done_1"), "continue_after", "already"),
    (lambda ids: dict(continue_after="h_2"), "continue_after", "no longer"),
    (lambda ids: dict(continue_after="g_1"), "continue_after", "'g_2'"),
    (lambda ids: dict(continue_after="avg_1", kept=True), "continue_after", _KEPT),
    (lambda ids: dict(continue_after="avg_1", pass_rows=64), "continue_after", "64"),
    (lambda ids: dict(continue_after="avg_1", wall_s=60.0), "continue_after", "60"),
    (lambda ids: dict(continue_after="avg_1", experiment="changed"), "continue_after", "the experiment"),
    (lambda ids: dict(continue_after="avg_1", trainings=4), "trainings", "3"),
    (lambda ids: dict(continue_after="avg_1", seed=99), "seed", "seed 5"),
    (lambda ids: dict(continue_after="avg_1", name="other"), "name", "'avg'"),
], ids=["with-a-resume", "not-there", "of-its-own", "averaged-already", "an-earlier-one-gone", "a-later-one-finished",
        "the-next-one-kept", "other-settings", "another-budget", "another-experiment", "another-count",
        "another-seed", "another-name"])
def test_a_continuation_that_cannot_be_made_is_refused_before_anything_is_trained(cfg, unfinished, monkeypatch, given,
                                                                                 field, said):
    """Continuing after a training is refused under the finished training to continue after: given beside a kept
    training to resume; a posterior that is not there, one of its own, one of an average written, one whose earlier
    training is gone, one a later training of whose average is finished, one whose next training is kept, and given
    settings other than those it was trained with, the rows of a pass, the wall-clock budget its training's recipe
    holds, and an experiment of the same name whose file differs. And under its own key: a count other than its
    average's, a seed other than the next training's, a name other than the one its average was asked for. Each before
    anything is trained or written."""
    kwargs = given(unfinished.ids)
    experiment = unfinished.experiment
    if kwargs.pop("experiment", None) == "changed":
        experiment = replace(experiment, about="the same name, its file changed since")
    if kwargs.pop("kept", False):
        next_kept = _kept_place(_Averaging("avg", 3, 2, (4, 5, 6), (unfinished.ids["avg_1"],)), seed=5, name="avg_2")
        monkeypatch.setattr(set_fit_state, "kept_set_fits", lambda _store: [next_kept])
    trainer = _Trainer(cfg, unfinished.experiment)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)
    monkeypatch.setattr(set_training, "train_sets", _spent)
    monkeypatch.setattr(set_average, "average_sets", _spent)
    before = _listed(unfinished.store)
    with pytest.raises(Refusal) as refused:
        set_average.train_averaged_sets(cfg, unfinished.prior, experiment, store=unfinished.store, **kwargs)
    assert refused.value.field == field, (refused.value.field, str(refused.value))
    assert said in str(refused.value), str(refused.value)
    assert trainer.calls == [] and _listed(unfinished.store) == before


def test_a_failure_while_averaging_carries_every_finished_training(cfg, tmp_path, monkeypatch):
    """A failure while the trainings are averaged, every one finished, carries all three as ``finished``; the last is
    listed among the unfinished averages, and continued after it, nothing more is trained and the average alone is
    written, of the three in their order."""
    store, prior = _store_and_prior(cfg, tmp_path)
    experiment = _experiment()
    trainer = _Trainer(cfg, experiment)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)

    def failed(*_args, **_kwargs):
        raise RuntimeError("the average failed")

    with monkeypatch.context() as patch:
        patch.setattr(set_average, "average_sets", failed)
        with pytest.raises(RuntimeError) as failure:
            set_average.train_averaged_sets(cfg, prior, experiment, trainings=3, seed=4, name="avg", store=store)
    ids = tuple(store.get("posterior", f"avg_{k}").id for k in (1, 2, 3))
    assert failure.value.finished == ids
    assert [m.id for m in set_average.unfinished_averages(store)] == [ids[-1]]
    average = set_average.train_averaged_sets(cfg, prior, experiment, continue_after=ids[-1], store=store)
    assert len(trainer.calls) == 3 and average.name == "avg" and tuple(m.id for m in average.members) == ids


def test_a_name_left_out_is_left_out_again_after_a_stop(cfg, tmp_path, monkeypatch):
    """The average's name taken and, asked to, left out: each training's place records every training's name and the
    name asked for, so that a continuation after a stop between two trainings and a resume of a kept one, given no
    name, name the trainings left as a run never stopped names them, ``avg_2`` and ``avg_3``, and leave the average
    unnamed, as it does."""
    experiment = _experiment()

    def taken(folder: Path):
        store, prior = _store_and_prior(cfg, folder)
        _written(store, cfg, prior, experiment, name="avg", seed=1)
        return store, prior

    whole_store, whole_prior = taken(tmp_path / "whole")
    whole = _Trainer(cfg, experiment)
    monkeypatch.setattr(set_training, "trained_posterior", whole)
    never = set_average.train_averaged_sets(cfg, whole_prior, experiment, trainings=3, seed=4, name="avg",
                                            store=whole_store, if_name_taken="unnamed")
    assert [name for _seed, name, _place in whole.made()] == ["avg_1", "avg_2", "avg_3"] and never.name == ""
    assert {(place.average, place.names, place.asked) for _seed, _name, place in whole.made()} == {
        ("", ("avg_1", "avg_2", "avg_3"), "avg")}
    for kept in (None, SimpleNamespace(id=_KEPT)):
        store, prior = taken(tmp_path / ("continued" if kept is None else "resumed"))
        stopped = _Trainer(cfg, experiment, stop_at=2, kept=kept)
        monkeypatch.setattr(set_training, "trained_posterior", stopped)
        with pytest.raises(KeyboardInterrupt):
            set_average.train_averaged_sets(cfg, prior, experiment, trainings=3, seed=4, name="avg", store=store,
                                            if_name_taken="unnamed")
        trainer = _Trainer(cfg, experiment)
        monkeypatch.setattr(set_training, "trained_posterior", trainer)
        if kept is None:
            average = set_average.train_averaged_sets(cfg, prior, experiment, continue_after="avg_1", store=store)
        else:
            held = _kept_place(stopped.calls[1]["averaging"], seed=5, name="avg_2")
            monkeypatch.setattr(set_fit_state, "kept_set_fit", lambda _store, ref: held if ref == _KEPT else _spent())
            average = set_average.train_averaged_sets(cfg, prior, experiment, trainings=3, resume_fit=_KEPT,
                                                      store=store)
        assert _places(stopped.made()[:1] + trainer.made()) == _places(whole.made()), kept
        assert average.name == "" and [member.name for member in average.members] == ["avg_1", "avg_2", "avg_3"]


# ── on the card ──────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_a_tiny_average_of_two_trainings_stopped_and_resumed_on_the_card(cfg, store, monkeypatch):
    """Two tiny trainings of the development family cut to recordings of 1 to 2 s (a pass of 64 rows, a validation of
    32, two passes) for one average, from the seed 11, stopped like a Ctrl-C right after the second training's first
    pass is saved: the first finished, the second kept after one pass in its place, the exception carrying both. Resumed
    from the kept training, with no seed given, the second goes on from its kept pass to its second and the two are
    averaged, the average reading back with the two as its members and no kept training left; the whole under 30
    minutes."""
    experiment = _experiment(noise=0.5)
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    tiny = dict(pass_rows=64, validation_rows=32, max_passes=2, batch_frames=2 ** 17, call_frames=2 ** 19)
    save_pass = set_fit_state.SetFitSession.save_pass

    def stop_after_the_seconds_first(self, take):
        save_pass(self, take)
        if self.posterior_name == "avg_2" and self.passes == 1:
            raise KeyboardInterrupt

    began = time.monotonic()
    with monkeypatch.context() as patch:
        patch.setattr(set_fit_state.SetFitSession, "save_pass", stop_after_the_seconds_first)
        with pytest.raises(KeyboardInterrupt) as stop:
            set_average.train_averaged_sets(cfg, prior, experiment, trainings=2, seed=11, name="avg", store=store,
                                            **tiny)
    first = store.get("posterior", "avg_1")
    (kept,) = set_fit_state.kept_set_fits(store)
    assert stop.value.finished == (first.id,) and stop.value.kept_fit.id == kept.id and kept.passes == 1
    assert kept.config["averaging"] == _Averaging("avg", 2, 2, (11, 12), (first.id,)).as_config()
    average = set_average.train_averaged_sets(cfg, prior, experiment, trainings=2, name="avg", resume_fit=kept.id,
                                              store=store, **tiny)
    second = store.get("posterior", "avg_2")
    assert [member.id for member in average.members] == [first.id, second.id]
    assert (second.body["training"]["resumed_fit"], second.body["training"]["passes"]) == (True, 2)
    assert (second.config["seed"], second.config["averaging"]["member"]) == (12, 2)
    assert set_fit_state.kept_set_fits(store) == []
    assert [member.id for member in set_records.load_set_posterior(store, cfg, "avg").members] == [first.id, second.id]
    assert time.monotonic() - began < 1800


@pytest.mark.gpu
def test_continue_after_a_stop_between_trainings_on_the_card(cfg, store, monkeypatch):
    """Two tiny trainings of the development family cut to recordings of 1 to 2 s (a pass of 64 rows, a validation of
    32, one pass) for one average, from the seed 11, stopped like a Ctrl-C between the two, before the second begins:
    the first finished and no training kept. Continued after the first, on its record as the trainer wrote it, given no
    seed, the second is trained and the two averaged, the members, seeds and names of a run never stopped: ``avg_1``
    from the seed 11 and ``avg_2`` from the seed 12, averaged as ``avg``; the whole under 30 minutes."""
    experiment = _experiment(noise=0.5)
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    tiny = dict(pass_rows=64, validation_rows=32, max_passes=1, batch_frames=2 ** 17, call_frames=2 ** 19)
    trained = set_training.trained_posterior

    def stop_before_the_second(*args, **kwargs):
        if kwargs["averaging"].member == 2:
            raise KeyboardInterrupt
        return trained(*args, **kwargs)

    began = time.monotonic()
    with monkeypatch.context() as patch:
        patch.setattr(set_training, "trained_posterior", stop_before_the_second)
        with pytest.raises(KeyboardInterrupt) as stop:
            set_average.train_averaged_sets(cfg, prior, experiment, trainings=2, seed=11, name="avg", store=store,
                                            **tiny)
    first = store.get("posterior", "avg_1")
    assert stop.value.finished == (first.id,) and set_fit_state.kept_set_fits(store) == []
    assert [m.id for m in set_average.unfinished_averages(store)] == [first.id]
    average = set_average.train_averaged_sets(cfg, prior, experiment, continue_after=first.id, store=store, **tiny)
    second = store.get("posterior", "avg_2")
    assert average.name == "avg" and [member.id for member in average.members] == [first.id, second.id]
    assert [(m.name, m.config["seed"]) for m in (first, second)] == [("avg_1", 11), ("avg_2", 12)]
    assert second.config["averaging"] == _Averaging("avg", 2, 2, (11, 12), (first.id,)).as_config()
    assert set_average.unfinished_averages(store) == []
    assert time.monotonic() - began < 1800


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
