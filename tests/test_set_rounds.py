"""Narrowing rounds of a set posterior (core/SBI/set_rounds.py): the region along the parent's own principal axes, drawn
from unweighted draws of the parent at an observation, the round trained on rows drawn inside it at the observation's
design, and the narrowed posterior's record.

WHAT THESE LOCK DOWN.
On the processor, for the typed 3D model on its master box and a set posterior of its development family cut to
recordings of 1 to 2 s, its networks fresh:
    * the region's axes are its draws' principal axes in the parent's z-scored coordinates, in ascending variance, each
      column's largest entry positive, and its box the central interval of the level's mass along the first of them; a
      draw that is not finite is left out and counted; the draws are seeded from the observation's digest, so the same
      observation gives the same region and another gives another; a region drawn from a parent at an observation
      holds the observation's digest, its design and the parent;
    * a region is refused in another basis than the parent's it was measured in, and a kept round is refused a resume
      onto another region: another parent's z-scoring, another level, another observation;
    * a round refuses, before anything is drawn or trained, a level outside (0, 1), a count of directions outside 1 to
      the parameters, a parent of another prior, a narrowed parent around another observation, and a parent or an
      observation of another model; it warns below a level of 0.99; once its region is drawn, it refuses under the
      level, before anything is drawn to train on, a region that keeps none of the prior, one inside which too few
      draws run inside the fine-step guard, and one that keeps too little of the prior for its rows to be drawn;
    * a kept round is resumed only as a round, and a kept training of the family only as a training;
    * a narrowed set posterior's record holds that it is not amortized, the region's body, the observation's digest,
      the parent and the observation; it is read back only with the consent to read a narrowed posterior, which its
      reading records; a region whose parent is not the record's, or that cannot be read, is refused;
    * a round on a simulated observation records, direction by direction, whether the truth lies inside the region,
      and warns of a direction it lies outside; on a bench observation it records no truth;
    * a calibration, a predictive check, a step check and an input use of a narrowed posterior draw their truths
      inside the region at the round's design, at the step and at half of it; another design is refused under the
      design; a region they cannot draw from is refused under the posterior, a flag each of their modes takes;
    * a round of an averaged posterior, the trainer standing in, draws its one region from the average's draws, in the
      first member's coordinates, trains as many trainings as the average has members in it, each from its own seed
      under the round's name and its number, and averages them into a narrowed average under its own consent to read
      them, which the average's record names; a kept training of it resumes in its region and goes on to the average;
      one stopped between two trainings is listed, continued after its last finished training in the region that
      training's record holds to the average of a round never stopped, and refused a continuation that cannot be made;
      a narrowed average is narrowed again around its own observation alone; a round of a posterior of one training is
      the trainer's own, as it always was;
    * the region of a posterior of the position x and the open probability p names the variables its observation
      records, and that of a posterior of one variable names none, its record and its digest what they always were;
      every row of the round keeps exactly those variables, x alone among them; the narrowed posterior reads
      recordings of those variables alone, others refused under the key another design is refused under, naming both;
      its checks keep them when none are named; and a kept round goes on at them.
On the card: a tiny training, a simulated observation at its design, and a round of two passes on it; the round's
posterior reads back narrowed, the rows it trained on read back inside the region but for round-off at its edges. And
a round stopped after its first pass is saved, kept, and resumed in its region to its end. And an average of two tiny
trainings narrowed at a simulated observation, two passes a member, into a narrowed average of two members. And a
round of an average of two tiny trainings stopped between its two trainings and continued after the first, on real
records, to its narrowed average. And a tiny training of the position x and the open probability p narrowed around an
observation of x alone, where p is hidden in every row, and around one of both, each narrowed posterior read by every
check at its round's design with its round's variables; and a round of an average of two such trainings around the
observation of x alone stopped inside its second training and resumed to its end.

Everything is written to the suites' temp store; the models are registered from their files and taken out again.
"""
import argparse
import json
import logging
import math
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import cli, config, registry, rng
from core.artifacts import Accept, ArtifactStore, provenance
from core.experiments import Box, Recording, read_experiment
from core.refusals import Refusal
from core.SBI import (design_draws, hybrid, local_map, reparam, set_average, set_calibration, set_checks,
                      set_fit_state, set_inference, set_pass_rule, set_predictive, set_records, set_report, set_rounds,
                      set_simulation, set_training, statistic_sets, truncate)
from core.SBI.set_encoder import flags_of
from core.SBI.set_inference import GivenRecording
from core.tool import build_parser
from core.tool import fields as tool_fields
from tests._fixtures import _prior_artifact, two_variable_set_posterior

_NAME = "HAIRBUNDLEGATINGSPRING3D"
_CPU = torch.device("cpu")
_GENERIC = (statistic_sets.choose("generic"),)
_INTERVAL = 0.001
_TONE = 31.64


# ── the model, its box, the experiment, the parent and an observation ────────────────────────────────────────────────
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


def _recording(folder: Path, name: str, frames: int, *, tone: bool = False, seed: int = 0) -> Path:
    """A recording of ``frames`` frames 1 ms apart, written as ``name``.npy: a level of 3 nm, white noise of 0.5 nm
    and, with ``tone``, a sinusoid of 2 nm at the experiment's tone."""
    t = np.arange(frames) * _INTERVAL
    trace = 3.0 + np.random.default_rng(seed).normal(0.0, 0.5, frames)
    if tone:
        trace = trace + 2.0 * np.sin(2 * np.pi * _TONE * t)
    path = folder / f"{name}.npy"
    np.save(path, trace)
    return path


def _written(store, cfg, prior, experiment, *, name: str = "", narrowing=None, theta_mean=None, theta_std=None,
             seed: int = 5, config=None, training=None):
    """A set posterior written as the trainer writes one, its networks fresh, drawn from ``seed``; its element spread
    flags nothing, and nor does the range its training read; with ``narrowing``, a narrowed one; ``config`` added to its
    record's configuration and ``training`` to its training block."""
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    n_params = len(cfg.params_dict) + len(cfg.rescale_params)
    shape = set_training.encoder_shape(experiment, _GENERIC, learned=True, n_params=n_params)
    with rng.seeded(seed, _CPU):
        encoder, estimator = set_records.build_networks(shape, flags_of(_GENERIC), _CPU)
    encoder.seen_lo.fill_(-1e30)
    encoder.seen_hi.fill_(1e30)
    width = shape["element_width"]
    spread = hybrid.Spread(mean=torch.zeros(width, dtype=torch.float64),
                           precision=torch.eye(width, dtype=torch.float64) * 1e-12, distance_threshold=1e30,
                           scaling=encoder.scaling, excursion_threshold=1e30)
    mean = torch.linspace(-0.5, 0.5, n_params, dtype=torch.float64) if theta_mean is None else theta_mean
    std = torch.linspace(0.5, 2.0, n_params, dtype=torch.float64) if theta_std is None else theta_std
    return set_records.write_set_posterior(
        store, cfg, prior=prior, experiment=experiment, chosen=_GENERIC, learned=True, grid=grid, encoder=encoder,
        estimator=estimator, theta_mean=mean, theta_std=std, spread=spread,
        training={"passes": 1, "stop": "max_passes", "batch_frames": 2 ** 17, "call_frames": 2 ** 19,
                  **(training or {})},
        name=name, narrowing=narrowing, config=config)


@pytest.fixture(scope="module")
def held(cfg, tmp_path_factory):
    """A parent posterior, its prior, and an observation of two recordings of 1 s, a spontaneous one and a tone, that
    an inference with the parent wrote, in a store of their own."""
    store = ArtifactStore(tmp_path_factory.mktemp("set-rounds"))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    experiment = _experiment()
    parent = _written(store, cfg, prior, experiment, name="parent")
    folder = tmp_path_factory.mktemp("recordings")
    given = [GivenRecording(str(_recording(folder, "quiet", 1000, seed=1)), None, _INTERVAL),
             GivenRecording(str(_recording(folder, "tone", 1000, tone=True, seed=2)), "tone", _INTERVAL)]
    inference = set_inference.infer_sets(cfg, parent, experiment, given, n_samples=4, store=store)
    observation = set_inference.load_set_observation(store, cfg, inference.manifest.parents["observation"])
    return SimpleNamespace(store=store, prior=prior, experiment=experiment, parent=parent, observation=observation,
                           given=given, folder=folder)


def _slots(observation) -> list:
    """The design of an observation's recordings, as a region holds it."""
    return [{"condition": set_inference.condition_record(one.condition), "frames": one.frames}
            for one in observation.recordings]


def _region(cfg, *, parent, digest, design, lo, hi, axes=None, theta_mean=None, theta_std=None, level=0.999,
            fingerprint=None) -> "set_rounds.SetRegion":
    p = len(cfg.params_dict) + len(cfg.rescale_params)
    return set_rounds.SetRegion(
        axes=torch.eye(p, dtype=torch.float64) if axes is None else axes,
        lo=torch.as_tensor(lo, dtype=torch.float64), hi=torch.as_tensor(hi, dtype=torch.float64),
        theta_mean=(parent.theta_mean if theta_mean is None else theta_mean),
        theta_std=(parent.theta_std if theta_std is None else theta_std), level=level, n_directions=len(lo),
        parent=parent.id, observation_digest=digest, design=tuple(design), prior_fingerprint=fingerprint)


def _rotation(p: int, seed: int) -> torch.Tensor:
    """An orthonormal basis, each column's largest entry positive."""
    q, _ = torch.linalg.qr(torch.randn((p, p), generator=torch.Generator().manual_seed(seed), dtype=torch.float64))
    signs = torch.sign(q.gather(0, q.abs().argmax(dim=0, keepdim=True)))
    return q * signs


def _tight_region(cfg, held, k: int = 3) -> "set_rounds.SetRegion":
    """A region of the parent's coordinates along ``k`` axes of a rotation, each its prior's draws' central 70 %, around
    the held observation at its design: about a third of the prior inside."""
    p = len(cfg.params_dict) + len(cfg.rescale_params)
    draws = set_calibration.row_draws(cfg, held.parent, held.prior)
    with rng.seeded(4, _CPU):
        latent = draws.latent.sample((20_000,)).double()
    axes = _rotation(p, 8)
    coordinates = ((latent - held.parent.theta_mean) / held.parent.theta_std) @ axes
    q = torch.quantile(coordinates[:, :k], torch.tensor([0.15, 0.85], dtype=torch.float64), dim=0)
    return _region(cfg, parent=held.parent, digest=held.observation.digest, design=_slots(held.observation), lo=q[0],
                   hi=q[1], axes=axes, fingerprint=held.prior.fingerprint)


def _narrowed(cfg, held, region, *, name: str = ""):
    """A narrowed posterior of ``region``, its networks fresh, written as a round writes one."""
    narrowing = set_training.Narrowing(region=region, designs=set_rounds.designs_at(region, held.parent),
                                       observation=held.observation.id, record={"truth": None})
    return _written(held.store, cfg, held.prior, held.experiment, name=name, narrowing=narrowing)


def _kept_fit(cfg, held, store, region, *, parent=None, seed: int = 3, config=None, name: str = ""):
    """A set training kept in ``store`` after its first pass, as the set trainer keeps one, and its identity: a narrowing
    round's, its rows drawn inside ``region`` from ``parent`` (the held parent when None), or, given None, a training of
    the family's; trained from ``seed`` for the posterior ``name``, ``config`` its record's configuration."""
    parent = held.parent if parent is None else parent
    identity = set_training.fit_identity(cfg, held.prior, parent.experiment, sets=(("generic", None),),
                                         learned=True, seed=seed, batch_frames=4096, pass_rows=64, validation_rows=32,
                                         max_passes=2, **({} if region is None else {"region": region}))
    before = {kept.id for kept in set_fit_state.kept_set_fits(store)}
    session = set_fit_state.SetFitSession(
        store, identity={**{k: v for k, v in identity.items() if k != "settings"}, "kernel": {"sources": []}},
        region=None if region is None else region.as_body(), posterior_name=name, note="", cfg=cfg,
        config=dict(config or {}),
        parents={"prior": held.prior.id, **({} if region is None else {"parent_posterior": parent.id})},
        fingerprints={})
    session.save_pass(lambda: ({"passes": 1, "summary": {"validation_loss": [1.0]}},
                               {"settings": identity["settings"], "network": "0" * 16, "started": time.time()}))
    session.stopped(KeyboardInterrupt())
    (kept,) = [kept for kept in set_fit_state.kept_set_fits(store) if kept.id not in before]
    return kept, identity


class _Spent(Exception):
    """A round went past its checks to draw its region or to train."""


@pytest.fixture
def nothing_spent(monkeypatch):
    """A round that draws its region or trains fails the test."""
    def spent(*_args, **_kwargs):
        raise _Spent

    monkeypatch.setattr(set_rounds, "region_of", spent)
    monkeypatch.setattr(set_training, "trained_posterior", spent)


# ── the region ───────────────────────────────────────────────────────────────────────────────────────────────────────
class _Flow:
    """A flow stand-in: draws of a known covariance, from torch's generators, as (n, 1, parameters)."""

    def __init__(self, axes: torch.Tensor, spreads: torch.Tensor):
        self.axes, self.spreads = axes, spreads

    def sample(self, shape, condition):
        (n,) = shape
        drawn = torch.randn((n, self.axes.shape[0]), dtype=torch.float64) * self.spreads
        return (drawn @ self.axes.T)[:, None, :].to(torch.float32)


def test_the_axes_are_the_draws_principal_axes_in_the_parents_coordinates(cfg, held):
    """Draws of a known covariance, spreads 0.1 to 1.3 along a known rotation: the region's axes are that rotation's
    columns in ascending variance, each column's largest entry positive, and its box along the first k of them the
    draws' central interval of the level's mass there; the rest is left full width. A draw that is not finite is left
    out and counted, and changes nothing else. The draws are seeded from the observation's digest: the same digest gives
    the same draws and region, another digest other ones, and torch's generators are put back. Drawn from the parent at
    the held observation, the region holds the observation's digest, its design, the parent and its z-scoring, and the
    same observation gives the same region."""
    p = len(cfg.params_dict) + len(cfg.rescale_params)
    rotation = _rotation(p, 3)
    spreads = torch.linspace(1.3, 0.1, p, dtype=torch.float64)
    flow = _Flow(rotation, spreads)
    held_state = torch.get_rng_state()
    one = set_rounds.drawn_at(flow, torch.zeros((1, 4)), "ab" * 8, level=0.999, n_directions=5, n_samples=20_000)
    again = set_rounds.drawn_at(flow, torch.zeros((1, 4)), "ab" * 8, level=0.999, n_directions=5, n_samples=20_000)
    other = set_rounds.drawn_at(flow, torch.zeros((1, 4)), "cd" * 8, level=0.999, n_directions=5, n_samples=20_000)
    assert torch.equal(torch.get_rng_state(), held_state), "torch's generators are put back"
    assert one.dtype == torch.float64 and tuple(one.shape) == (20_000, p)
    assert torch.equal(one, again) and not torch.equal(one, other)
    spoiled = torch.cat([one, torch.full((3, p), math.nan, dtype=torch.float64)])
    spoiled[-1, 0] = 1.0
    spoiled[-2, 1] = math.inf
    region = set_rounds.principal_region(spoiled, level=0.999, n_directions=5, theta_mean=held.parent.theta_mean,
                                         theta_std=held.parent.theta_std, parent=held.parent.id,
                                         observation_digest="ab" * 8, design=_slots(held.observation),
                                         prior_fingerprint=held.prior.fingerprint)
    assert region.left_out == 3
    # ascending variance: the rotation's columns in reverse, its spreads running from 1.3 down to 0.1
    want = torch.flip(rotation, dims=[1])
    want = want * torch.sign(want.gather(0, want.abs().argmax(dim=0, keepdim=True)))
    assert region.axes.dtype == torch.float64 and tuple(region.axes.shape) == (p, p)
    assert torch.allclose(region.axes[:, :5], want[:, :5], atol=0.05), (region.axes[:, :5] - want[:, :5]).abs().max()
    largest = region.axes.gather(0, region.axes.abs().argmax(dim=0, keepdim=True))
    assert bool((largest > 0).all())
    assert torch.allclose(region.axes.T @ region.axes, torch.eye(p, dtype=torch.float64), atol=1e-10)
    coordinates = one @ region.axes
    tail = (1.0 - 0.999) / 2.0
    q = torch.quantile(coordinates[:, :5], torch.tensor([tail, 1.0 - tail], dtype=torch.float64), dim=0)
    assert torch.equal(region.lo, q[0]) and torch.equal(region.hi, q[1])
    assert (region.level, region.n_directions, region.parent, region.observation_digest) == (
        0.999, 5, held.parent.id, "ab" * 8)
    # the box along the best-constrained directions: about 0.1 to 0.5 each, so about 3.3 of them wide
    assert torch.allclose(region.hi - region.lo, 2 * 3.29 * torch.flip(spreads, [0])[:5], rtol=0.1)
    # left full width along the rest: a point far along the last axis is inside
    far = held.parent.theta_mean + held.parent.theta_std * (50.0 * region.axes[:, -1])
    assert bool(region.contains(far[None])[0])
    assert not bool(region.contains((held.parent.theta_mean + held.parent.theta_std * 50.0 * region.axes[:, 0])[None])[0])
    nan = held.parent.theta_mean.clone()
    nan[0] = math.nan
    assert not bool(region.contains(nan[None])[0]), "a point that is not finite is never inside"

    drawn = set_rounds.region_of(cfg, held.parent, held.observation, level=0.999, n_directions=4, n_samples=2_000)
    twice = set_rounds.region_of(cfg, held.parent, held.observation, level=0.999, n_directions=4, n_samples=2_000)
    assert drawn.digest() == twice.digest() and len(drawn.digest()) == 16
    assert (drawn.parent, drawn.observation_digest, list(drawn.design)) == (
        held.parent.id, held.observation.digest, _slots(held.observation))
    assert torch.equal(drawn.theta_mean, held.parent.theta_mean) and torch.equal(drawn.theta_std, held.parent.theta_std)
    assert drawn.prior_fingerprint == held.prior.fingerprint == held.parent.manifest.fingerprints["gmm"]
    assert tuple(drawn.lo.shape) == tuple(drawn.hi.shape) == (4,) and bool((drawn.lo < drawn.hi).all())
    assert set_rounds.SetRegion.from_body(json.loads(json.dumps(drawn.as_body()))).digest() == drawn.digest()


def test_a_region_is_refused_in_another_basis(cfg, held, nothing_spent):
    """A region is enforced only in the basis it was measured in: the parent it was drawn from, by its id and its
    z-scoring, bit for bit. A kept round resumes in the region its rows were drawn in, read from its record, and is
    refused, before anything is drawn or trained, a resume from a parent of another z-scoring (under the posterior),
    at another level (under the level), or around another observation (under the observation)."""
    region = _tight_region(cfg, held)
    region.check_basis(held.parent)
    for changed in (replace(held.parent, theta_mean=held.parent.theta_mean + 1e-12),
                    replace(held.parent, theta_std=held.parent.theta_std * 2),
                    replace(held.parent, id="20990101T000000")):
        with pytest.raises(Refusal) as refused:
            region.check_basis(changed)
        assert refused.value.field == "posterior", str(refused.value)
    store = ArtifactStore(Path(held.folder) / "kept-rounds")
    kept, identity = _kept_fit(cfg, held, store, region)
    assert identity["settings"]["region"] == region.digest()
    assert kept.region == region.as_body()
    changed = replace(held.parent, theta_mean=held.parent.theta_mean * 1.5)
    other = replace(held.observation, digest="f" * 16)
    for parent, observation, level, field in ((changed, held.observation, 0.999, "posterior"),
                                              (held.parent, held.observation, 0.995, "hpd_level"),
                                              (held.parent, other, 0.999, "observation")):
        with pytest.raises(Refusal) as refused:
            set_rounds.round_sets(cfg, parent, held.prior, observation, hpd_level=level, n_directions=3, seed=3,
                                  resume_fit=kept.id, store=store)
        assert refused.value.field == field, (field, refused.value.field, str(refused.value))
    assert [row for row in store.list("posterior")] == []


# ── the round's checks ───────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("given, field", [
    (dict(hpd_level=0.0), "hpd_level"), (dict(hpd_level=1.0), "hpd_level"), (dict(hpd_level=1.5), "hpd_level"),
    (dict(hpd_level=math.nan), "hpd_level"), (dict(n_directions=0), "n_directions"),
    (dict(n_directions=99), "n_directions"), (dict(n_directions=2.5), "n_directions"),
    (dict(prior="another"), "prior"), (dict(parent="another model"), "posterior"),
    (dict(observation="another model"), "observation"), (dict(parent="narrowed elsewhere"), "observation"),
    (dict(device="cpu"), "device"),
], ids=["level-0", "level-1", "level-above-1", "level-nan", "directions-0", "directions-past-the-parameters",
        "directions-not-whole", "another-prior", "parent-of-another-model", "observation-of-another-model",
        "narrowed-parent-around-another-observation", "not-a-card"])
def test_round_sets_refuses_bad_levels_and_direction_counts_before_any_spend(cfg, held, nothing_spent, given, field):
    """A level outside (0, 1), a count of directions outside 1 to the parameters, a parent trained from another prior, a
    narrowed parent drawn around another observation, a parent or an observation of another model, and a device that
    is not a card, are each refused under their own key before the region is drawn or anything trained, and nothing is
    written."""
    parent, prior, observation = held.parent, held.prior, held.observation
    knobs = {key: value for key, value in given.items() if key in ("hpd_level", "n_directions", "device")}
    if given.get("prior") == "another":
        prior = held.store.load_prior(cfg, _prior_artifact(held.store, cfg, name="another", seed=4).id)
    if given.get("parent") == "another model":
        parent = replace(parent, manifest=replace(parent.manifest, config={**parent.manifest.config,
                                                                          "model": "NADROWSKI"}))
    if given.get("parent") == "narrowed elsewhere":
        region = _region(cfg, parent=parent, digest="e" * 16, design=_slots(observation), lo=[-1.0], hi=[1.0])
        parent = replace(parent, region=region, accepted=["truncated"])
    if given.get("observation") == "another model":
        observation = replace(observation, manifest=replace(observation.manifest,
                                                            config={**observation.manifest.config,
                                                                    "model": "NADROWSKI"}))
    before = len(list(held.store.list("posterior")))
    with pytest.raises(Refusal) as refused:
        set_rounds.round_sets(cfg, parent, prior, observation, **{"seed": 3, "store": held.store, **knobs})
    assert refused.value.field == field, (refused.value.field, str(refused.value))
    assert len(list(held.store.list("posterior"))) == before


def test_round_sets_warns_below_0_99(cfg, held, nothing_spent, caplog):
    """A level below 0.99 is warned about, once, naming the level, and the round goes on to draw its region; at 0.99 and
    above it says nothing."""
    caplog.set_level(logging.INFO, logger="core")
    for level, warned in ((0.98, True), (0.99, False), (0.999, False)):
        caplog.clear()
        with pytest.raises(_Spent):
            set_rounds.round_sets(cfg, held.parent, held.prior, held.observation, hpd_level=level, seed=3,
                                  store=held.store)
        said = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
        if warned:
            assert len(said) == 1 and f"{level:g}" in said[0] and "0.99" in said[0], said
        else:
            assert said == [], said


def _spent(*_args, **_kwargs):
    raise _Spent


@pytest.mark.parametrize("shares, said", [
    ((0.0, 0.0), "None of 65,536 draws"), ((0.5, 0.001), "fine-step guard"), ((2e-5, 1.0), "1,000 rounds of"),
    ((1e-4, 1.0), None),
], ids=["keeps-none", "few-inside-the-guard", "too-little-to-draw-its-rows", "enough"])
def test_a_round_refuses_a_region_it_cannot_draw_its_rows_from_before_any_spend(cfg, held, monkeypatch, shares, said):
    """Once its region is drawn, a round refuses under the level, before its training is identified or anything drawn
    to train on: a region that keeps none of the prior; one inside which so few draws let the design's longest
    recording run inside the fine-step guard that a row of a pass or of the validation might be drawn the most rounds
    over with none inside; and one that keeps so little of the prior that the most rounds of the most draws a round of
    the rejection makes are expected to hold fewer rows than the round z-scores its coordinates over, at 2e-5 of the
    prior. At 1e-4 of the prior, every row inside the guard, it goes on to train."""
    region = _tight_region(cfg, held)
    monkeypatch.setattr(set_rounds, "region_of", lambda *args, **kwargs: region)
    monkeypatch.setattr(set_training.RowDraws, "region_shares", lambda self, device, draws=None: shares)
    monkeypatch.setattr(set_training, "fit_identity", _spent)
    monkeypatch.setattr(set_training, "_Training", _spent)
    before = len(held.store.list("posterior"))
    if said is None:
        with pytest.raises(_Spent):
            set_rounds.round_sets(cfg, held.parent, held.prior, held.observation, seed=3, store=held.store)
        return
    with pytest.raises(Refusal) as refused:
        set_rounds.round_sets(cfg, held.parent, held.prior, held.observation, seed=3, store=held.store)
    assert refused.value.field == "hpd_level" and said in str(refused.value), str(refused.value)
    assert len(held.store.list("posterior")) == before


def test_a_kept_round_resumes_only_as_a_round_and_a_kept_training_only_as_one(cfg, held, monkeypatch, tmp_path):
    """A kept narrowing round given to the set trainer as a training to resume is refused under the kept training, and
    so is a kept training of the family given to a round, which holds no region its rows were drawn in: each before
    anything is drawn or trained, nothing written."""
    monkeypatch.setattr(set_rounds, "region_of", _spent)
    monkeypatch.setattr(set_training, "_Training", _spent)
    rounds = ArtifactStore(tmp_path / "kept-round")
    kept, _identity = _kept_fit(cfg, held, rounds, _tight_region(cfg, held))
    with pytest.raises(Refusal) as refused:
        set_training.train_sets(cfg, held.prior, held.parent.experiment, seed=3, batch_frames=4096, pass_rows=64,
                                validation_rows=32, max_passes=2, store=rounds, resume_fit=kept.id)
    assert refused.value.field == "resume_fit" and "narrowing round" in str(refused.value), str(refused.value)
    trainings = ArtifactStore(tmp_path / "kept-training")
    kept, _identity = _kept_fit(cfg, held, trainings, None)
    with pytest.raises(Refusal) as refused:
        set_rounds.round_sets(cfg, held.parent, held.prior, held.observation, seed=3, store=trainings,
                              resume_fit=kept.id)
    assert refused.value.field == "resume_fit" and "no region" in str(refused.value), str(refused.value)
    assert rounds.list("posterior") == [] and trainings.list("posterior") == []


# ── the record ───────────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_narrowed_set_posterior_loads_only_with_accept_truncated(cfg, held):
    """A narrowed posterior's record holds that it is not amortized, the region's body (its axes, its box, the parent's
    z-scoring, the observation's digest, the design and the parent), the parent and the observation among its parents
    and the observation's digest among its fingerprints, and the round's record in its training. Its reading is
    refused without the consent to read a narrowed posterior, under that consent, in words that name no control, and
    with it the posterior reads back with its region, the consent recorded. A region whose parent is not the record's,
    and a region that cannot be read, are refused under the posterior."""
    region = _tight_region(cfg, held)
    written = _narrowed(cfg, held, region, name="narrowed")
    body = written.manifest.body
    assert (body["amortized"], body["truncation"]) == (False, region.as_body())
    assert written.manifest.parents == {"prior": held.prior.id, "parent_posterior": held.parent.id,
                                        "observation": held.observation.id}
    assert written.manifest.fingerprints["x_obs"] == held.observation.digest
    assert body["training"]["round"] == {"truth": None}
    assert written.region.digest() == region.digest() and written.accepted == ["truncated"]
    with pytest.raises(Refusal) as refused:
        set_records.load_set_posterior(held.store, cfg, "narrowed")
    said = str(refused.value)
    assert refused.value.field == "accept_truncated", said
    assert "--" not in said and held.observation.digest in said, said
    loaded = set_records.load_set_posterior(held.store, cfg, "narrowed", accept=Accept(truncated=True))
    assert loaded.region.digest() == region.digest() and loaded.accepted == ["truncated"]
    assert torch.equal(loaded.region.axes, region.axes) and torch.equal(loaded.region.theta_mean, region.theta_mean)
    plain = set_records.load_set_posterior(held.store, cfg, held.parent.id, accept=Accept(truncated=True))
    assert plain.region is None and plain.accepted == [], "an amortized posterior is read as it always was"
    path = written.path / "manifest.json"
    kept = path.read_text(encoding="utf-8")
    # another posterior's id: an id is its record's second, so the observation's may be the parent's own
    for edit, said in ((lambda m: m["parents"].update(parent_posterior="20000101T000000"), "parent"),
                       (lambda m: m["body"]["truncation"].pop("axes"), "region")):
        manifest = json.loads(kept)
        edit(manifest)
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(Refusal) as refused:
            set_records.load_set_posterior(held.store, cfg, written.id, accept=Accept(truncated=True))
        assert refused.value.field == "posterior" and said in str(refused.value), str(refused.value)
    path.write_text(kept, encoding="utf-8")


# ── a posterior of several variables ─────────────────────────────────────────────────────────────────────────────────
#: The variables an observation of the posterior of x and p records, by its name in ``held_two``.
_RECORDS = {"alone": ("x",), "both": ("x", "p")}


@pytest.fixture(scope="module")
def held_two(cfg, tmp_path_factory):
    """A parent posterior of the position x, kept in every design, and the open probability p, kept in half, its prior,
    and two observations of it at one design, a spontaneous recording and a tone of 1 s each, that an inference with the
    parent wrote: ``alone`` records x, ``both`` x and p. In a store of their own."""
    store = ArtifactStore(tmp_path_factory.mktemp("set-rounds-two"))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    parent, experiment = two_variable_set_posterior(store, cfg, prior, lo=1.0, hi=2.0, learned=True)
    folder = tmp_path_factory.mktemp("recordings-two")
    held = SimpleNamespace(store=store, prior=prior, parent=parent, experiment=experiment, folder=folder, given={},
                           observation={})
    for name, variables in _RECORDS.items():
        given = []
        for at, condition in enumerate((None, "tone"), start=1):
            path = _recording(folder, f"{name}-{at}", 1000, tone=condition is not None, seed=at)
            if len(variables) == 2:
                p = 0.5 + np.random.default_rng(10 + at).normal(0.0, 0.05, 1000)
                np.save(path, np.column_stack([np.load(path), p]))
            given.append(GivenRecording(str(path), condition, _INTERVAL))
        inference = set_inference.infer_sets(cfg, parent, experiment, given, variables=variables, n_samples=4,
                                             store=store)
        held.given[name] = given
        held.observation[name] = set_inference.load_set_observation(store, cfg,
                                                                    inference.manifest.parents["observation"])
    return held


def _narrowed_two(cfg, held_two, which: str, *, name: str = ""):
    """The parent of x and p narrowed around its observation ``which``, its region drawn from it and its networks fresh,
    written as a round writes one."""
    observation = held_two.observation[which]
    region = set_rounds.region_of(cfg, held_two.parent, observation, level=0.999, n_directions=2, n_samples=2_000)
    narrowing = set_training.Narrowing(region=region, designs=set_rounds.designs_at(region, held_two.parent),
                                       observation=observation.id, record={"truth": None})
    posterior, _experiment = two_variable_set_posterior(held_two.store, cfg, held_two.prior, lo=1.0, hi=2.0,
                                                        learned=True, name=name, narrowing=narrowing)
    return posterior


@pytest.fixture(scope="module")
def narrowed_two(cfg, held_two):
    """The parent of x and p narrowed around each of its two observations, by the observation's name."""
    return {which: _narrowed_two(cfg, held_two, which) for which in _RECORDS}


def test_a_region_names_the_variables_its_observation_records_for_a_posterior_of_several(cfg, held, held_two):
    """The region of a posterior of x and p names, in its record, the variables the observation it was drawn around
    records, x alone or both, and reads back with them; a region of a posterior of one variable names none, its record
    holding the keys it always held and its digest what it always was. A record whose variables are none, a text, or one
    twice is no region."""
    for which, variables in _RECORDS.items():
        region = set_rounds.region_of(cfg, held_two.parent, held_two.observation[which], level=0.999, n_directions=2,
                                      n_samples=2_000)
        body = json.loads(json.dumps(region.as_body()))
        assert region.variables == variables and body["variables"] == list(variables)
        again = set_rounds.SetRegion.from_body(body)
        assert again.variables == variables and again.digest() == region.digest()
        assert replace(region, variables=()).digest() != region.digest()
        for broken in ([], "x", ["x", "x"], [1]):
            with pytest.raises((TypeError, ValueError)):
                set_rounds.SetRegion.from_body({**body, "variables": broken})
    one = set_rounds.region_of(cfg, held.parent, held.observation, level=0.999, n_directions=2, n_samples=2_000)
    assert one.variables == () and "variables" not in one.as_body()
    assert set_rounds.SetRegion.from_body(one.as_body()).variables == ()
    fixed = set_rounds.SetRegion(
        axes=torch.eye(3, dtype=torch.float64), lo=[-1.0, -0.5], hi=[1.0, 0.25], theta_mean=[0.0, 0.125, -2.0],
        theta_std=[1.0, 0.5, 4.0], level=0.999, n_directions=2, parent="20260101T000000", observation_digest="ab" * 8,
        design=[{"condition": None, "frames": 1000}, {"condition": None, "frames": 2000}], prior_fingerprint="cd" * 8,
        left_out=3, drawn=20_000)
    assert fixed.digest() == "8aea87dc056478f8"


@pytest.mark.parametrize("which", list(_RECORDS))
def test_every_row_of_a_round_keeps_its_observations_variables(cfg, held_two, narrowed_two, which):
    """Every row a round of a posterior of x and p draws is at its observation's design with exactly the variables its
    recordings record: both, or x alone with p hidden in every row, though the family keeps p in half of its designs.
    Its checks' truths are drawn at the same design, and its rows inside its region."""
    narrowed = narrowed_two[which]
    kept = [name in _RECORDS[which] for name in ("x", "p")]
    designs = set_rounds.designs_at(narrowed.region, held_two.parent)
    assert designs.kept.tolist() == [kept] and designs.frames.tolist() == [[1000, 1000]]
    draws = set_calibration.row_draws(cfg, narrowed, held_two.prior)
    with rng.seeded(6, _CPU):
        rows = draws.chunk(torch.Generator().manual_seed(1))
    assert rows.designs.kept.tolist() == [kept] * set_training.CHUNK_ROWS
    assert bool(narrowed.region.contains(rows.theta.double() * narrowed.theta_std + narrowed.theta_mean).all())


def _said_of_other_variables(refused, field: str, held: str, given: str) -> None:
    """The refusal ``refused`` is under ``field`` and names the round's variables and those given, in words."""
    message = str(refused.value)
    assert refused.value.field == field, (refused.value.field, message)
    assert f"records {held}" in message and f"record {given}" in message and "--" not in message, message


@pytest.mark.parametrize("which, other", [("alone", "both"), ("both", "alone")])
def test_a_narrowed_posterior_of_several_variables_reads_its_rounds_variables_alone(cfg, held_two, narrowed_two, which,
                                                                                    other):
    """A posterior of x and p narrowed around an observation of x alone reads recordings of x alone, and one narrowed
    around an observation of both reads both: its round's own recordings are read, and recordings of the other
    variables at the same design are refused whatever is accepted, naming the variables of both, under what is to be
    changed: the variables named for an inference or a check, and the observation of a predictive check and of a further
    round, which records its own."""
    narrowed, said = narrowed_two[which], {"alone": "x alone", "both": "x and p"}
    given = held_two.given[which]
    inference = set_inference.infer_sets(cfg, narrowed, held_two.experiment, given, variables=_RECORDS[which],
                                         n_samples=4, store=held_two.store)
    assert inference.results["accepted"] == ["truncated"]
    anything = Accept(truncated=True, other_observation=True)
    with pytest.raises(Refusal) as refused:
        set_inference.infer_sets(cfg, narrowed, held_two.experiment, held_two.given[other],
                                 variables=_RECORDS[other], n_samples=4, store=held_two.store, accept=anything)
    _said_of_other_variables(refused, "variables", said[which], said[other])
    design = _design(held_two.experiment, (None, 1.0), ("tone", 1.0))
    with pytest.raises(Refusal) as refused:
        set_calibration.design_of(cfg, narrowed, design, variables=_RECORDS[other])
    _said_of_other_variables(refused, "variables", said[which], said[other])
    with pytest.raises(Refusal) as refused:
        set_predictive.predictive_check_sets(cfg, narrowed, observation=held_two.observation[other],
                                             store=held_two.store, seed=1, accept=anything)
    _said_of_other_variables(refused, "observation", said[which], said[other])
    renamed = replace(held_two.observation[other], digest=narrowed.region.observation_digest)
    with pytest.raises(Refusal) as refused:
        set_rounds.round_sets(cfg, narrowed, held_two.prior, renamed, n_directions=2, seed=3, store=held_two.store)
    _said_of_other_variables(refused, "observation", said[which], said[other])


@pytest.mark.parametrize("which", list(_RECORDS))
def test_a_check_of_a_narrowed_posterior_keeps_its_rounds_variables_when_none_are_named(cfg, held_two, narrowed_two,
                                                                                        which):
    """A design a narrowed posterior of x and p is checked at keeps its round's variables when none are named, x alone
    for a round around an observation of x alone: a check asks for no variables its rows never held. The parent, which
    is not narrowed, keeps every one."""
    design = _design(held_two.experiment, (None, 1.0), ("tone", 1.0))
    kept = [name in _RECORDS[which] for name in ("x", "p")]
    narrowed = narrowed_two[which]
    assert set_calibration.design_of(cfg, narrowed, design).kept.tolist() == [kept]
    assert set_calibration.design_of(cfg, narrowed, design, variables=_RECORDS[which]).kept.tolist() == [kept]
    assert set_inference.subsets_read(narrowed) == (_RECORDS[which],)
    assert set_calibration.design_of(cfg, held_two.parent, design).kept.tolist() == [[True, True]]
    assert set_inference.subsets_read(held_two.parent) == (("x", "p"), ("x",))


@pytest.mark.parametrize("which", list(_RECORDS))
def test_a_round_of_a_posterior_of_several_variables_trains_at_its_observations_variables(cfg, held_two, monkeypatch,
                                                                                          which):
    """A narrowing round of a posterior of x and p goes on to its training, handed its region, which names the variables
    the observation records, and the one design its rows are drawn at, which keeps them alone. Kept and given again, it
    goes on in the region its record holds, at the same design; an observation of other variables of the same digest is
    refused under the observation, before anything is trained."""
    observation, handed = held_two.observation[which], []
    monkeypatch.setattr(set_training, "trained_posterior", lambda *args, **kwargs: handed.append(kwargs) or "trained")
    monkeypatch.setattr(set_training.RowDraws, "region_shares", lambda self, device, draws=None: (0.5, 1.0))
    knobs = dict(n_directions=2, seed=3, store=held_two.store)
    assert set_rounds.round_sets(cfg, held_two.parent, held_two.prior, observation, **knobs) == "trained"
    (kwargs,) = handed
    region, kept = kwargs["narrowing"].region, [name in _RECORDS[which] for name in ("x", "p")]
    assert region.variables == _RECORDS[which] and region.observation_digest == observation.digest
    assert kwargs["narrowing"].designs.kept.tolist() == [kept]
    monkeypatch.setattr(set_rounds, "region_of", _spent)
    monkeypatch.setattr(set_fit_state, "kept_set_fit",
                        lambda _store, ref: SimpleNamespace(id=ref, region=region.as_body(), config={}))
    set_rounds.round_sets(cfg, held_two.parent, held_two.prior, observation, resume_fit="kept", **knobs)
    assert handed[1]["narrowing"].region.digest() == region.digest()
    assert handed[1]["narrowing"].designs.kept.tolist() == [kept]
    other = replace(held_two.observation["both" if which == "alone" else "alone"], digest=observation.digest)
    with pytest.raises(Refusal) as refused:
        set_rounds.round_sets(cfg, held_two.parent, held_two.prior, other, resume_fit="kept", **knobs)
    said = {"alone": "x alone", "both": "x and p"}
    assert refused.value.field == "observation" and said["alone"] in str(refused.value), str(refused.value)
    assert said["both"] in str(refused.value) and len(handed) == 2, str(refused.value)


# ── the truth ────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_round_reports_whether_the_truth_lies_inside_each_direction(cfg, held, monkeypatch, caplog):
    """A round on a simulated observation reads its truth, puts it in the parent's coordinates, and records, for each
    truncated direction, its box, the truth's place along it and whether it lies inside; a direction it lies outside is
    warned about by its number, and the round goes on, the record handed to its training. On a bench observation, which
    has no truth, no truth is recorded and nothing is warned."""
    observed = set_inference.checked(cfg, held.parent, held.experiment, held.given)
    truth = torch.tensor([value for value, _ in cfg.params_dict.values()]
                         + [value for value, _ in cfg.rescale_params.values()], dtype=torch.float64)
    simulated = set_inference.write_set_observation(held.store, cfg, held.experiment, observed,
                                                    width=held.parent.encoder.width, truth=truth)
    observation = set_inference.load_set_observation(held.store, cfg, simulated)
    assert observation.manifest.body["source"]["kind"] == "simulated"
    assert observation.digest == held.observation.digest
    log_params = list(held.parent.manifest.body["transform"]["log_params"])
    T = reparam.build_inferred_bijection(cfg, log_params=log_params)
    latent = T.inv(truth.to(torch.float32)[None]).double()
    u = (((latent - held.parent.theta_mean) / held.parent.theta_std) @ _rotation(len(truth), 5))[0]
    region = _region(cfg, parent=held.parent, digest=observation.digest, design=_slots(observation),
                     lo=[float(u[0]) - 1.0, float(u[1]) + 0.5], hi=[float(u[0]) + 1.0, float(u[1]) + 1.5],
                     axes=_rotation(len(truth), 5), fingerprint=held.prior.fingerprint)
    handed = []

    def trained(*args, **kwargs):
        handed.append(kwargs)
        return SimpleNamespace(id="round")

    monkeypatch.setattr(set_rounds, "region_of", lambda *a, **k: region)
    monkeypatch.setattr(set_training, "trained_posterior", trained)
    caplog.set_level(logging.INFO, logger="core")
    assert set_rounds.round_sets(cfg, held.parent, held.prior, observation, n_directions=2, seed=3,
                                 store=held.store).id == "round"
    (kwargs,) = handed
    narrowing = kwargs["narrowing"]
    assert narrowing.region is region and narrowing.observation == observation.id
    truth_record = narrowing.record["truth"]
    assert [(entry["direction"], entry["inside"]) for entry in truth_record] == [(0, True), (1, False)]
    for entry, lo, hi in zip(truth_record, region.lo.tolist(), region.hi.tolist()):
        assert (entry["lo"], entry["hi"]) == (lo, hi)
        assert entry["value"] == pytest.approx(float(u[entry["direction"]]), abs=1e-4)
    assert narrowing.accepted == ()
    assert (kwargs["seed"], kwargs["resume_fit"]) == (3, None)
    assert [frames for frames in narrowing.designs.frames[0].tolist()] == [1000, 1000]
    warned = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warned) == 1 and "direction 1" in warned[0] and "truth" in warned[0], warned

    handed.clear()
    caplog.clear()
    monkeypatch.setattr(set_rounds, "region_of",
                        lambda *a, **k: replace(region, observation_digest=held.observation.digest))
    set_rounds.round_sets(cfg, held.parent, held.prior, held.observation, n_directions=2, seed=3, store=held.store)
    assert handed[0]["narrowing"].record["truth"] is None
    assert [record for record in caplog.records if record.levelno >= logging.WARNING] == []


def test_a_round_reports_whether_a_simulated_cells_truth_lies_inside_its_region(cfg, held, monkeypatch):
    """An observation of a cell simulated at a design, written as the cell's inference writes it (its recordings files
    of its own record, its source holding the cell's file, the design and the seed beside the truth), is read back as a
    simulated one, and a round on it records where its truth lies along each direction narrowed: inside the region
    drawn around it."""
    observed = set_inference.checked(cfg, held.parent, held.experiment, held.given)
    truth = torch.tensor([value for value, _ in cfg.params_dict.values()]
                         + [value for value, _ in cfg.rescale_params.values()], dtype=torch.float64)
    cell = provenance.file_ref(config.cells_folder(_NAME) / "master_entrained.txt", relative_to=config.RESOURCES_ROOT)
    design = set_calibration.design_record(held.experiment)
    written = set_inference.write_set_observation(held.store, cfg, held.experiment, observed,
                                                  width=held.parent.encoder.width, truth=truth, own_files=True,
                                                  cell=cell, design=design, seed=9)
    observation = set_inference.load_set_observation(held.store, cfg, written)
    source = observation.manifest.body["source"]
    assert (source["kind"], source["cell"], source["design"], source["seed"]) == ("simulated", cell, design, 9)
    assert [one["path"] for one in source["recordings"]] == ["recording-1.npy", "recording-2.npy"]
    for number, recording in enumerate(observation.recordings, start=1):
        assert torch.equal(torch.from_numpy(np.load(observation.path / f"recording-{number}.npy")), recording.trace)
    log_params = list(held.parent.manifest.body["transform"]["log_params"])
    latent = reparam.build_inferred_bijection(cfg, log_params=log_params).inv(truth.to(torch.float32)[None]).double()
    u = ((latent - held.parent.theta_mean) / held.parent.theta_std)[0]
    region = _region(cfg, parent=held.parent, digest=observation.digest, design=_slots(observation),
                     lo=[float(u[0]) - 1.0, float(u[1]) - 1.0], hi=[float(u[0]) + 1.0, float(u[1]) + 1.0],
                     fingerprint=held.prior.fingerprint)
    handed = []
    monkeypatch.setattr(set_rounds, "region_of", lambda *a, **k: region)
    monkeypatch.setattr(set_training, "trained_posterior",
                        lambda *a, **k: handed.append(k) or SimpleNamespace(id="round"))
    set_rounds.round_sets(cfg, held.parent, held.prior, observation, n_directions=2, seed=3, store=held.store)
    truth_record = handed[0]["narrowing"].record["truth"]
    assert [(entry["direction"], entry["inside"]) for entry in truth_record] == [(0, True), (1, True)]
    for entry in truth_record:
        assert entry["value"] == pytest.approx(float(u[entry["direction"]]), abs=1e-4)


# ── the checks of a narrowed posterior ───────────────────────────────────────────────────────────────────────────────
def test_a_calibration_of_a_narrowed_posterior_draws_its_truths_inside_the_region(cfg, held):
    """A narrowed posterior's checks draw their truths as its round drew its rows: from the prior restricted to its
    region, at its round's design. The calibration's and the predictive check's truths at the step, the step check's at
    half of it, and the input use's rows, drawn at no design given, all lie inside the region, at the round's design,
    and many of the prior's draws would not; the design the round was trained at is the one a check reads, and another
    is refused under the design, naming the recording, before anything is drawn."""
    region = _tight_region(cfg, held)
    narrowed = _narrowed(cfg, held, region)
    design = _design(held.experiment, (None, 1.0), ("tone", 1.0))
    designs = set_calibration.design_of(cfg, narrowed, design)
    assert designs.frames.tolist() == [[1000, 1000]]
    for divisor in (1, 2):
        drawn = set_calibration.drawn_observations(cfg, narrowed, held.prior, designs, count=96, name="calibration",
                                                   seed=3, device=_CPU, step_divisor=divisor)
        latent = drawn.rows.theta.double() * narrowed.theta_std + narrowed.theta_mean
        assert bool(region.contains(latent).all()), divisor
        assert drawn.rows.designs.frames.tolist() == [[1000, 1000]] * 96
    draws = set_calibration.row_draws(cfg, narrowed, held.prior)
    with rng.seeded(6, _CPU):
        rows = draws.chunk(torch.Generator().manual_seed(1))
        prior = draws.latent.sample((256,))
    assert bool(region.contains(rows.theta.double() * narrowed.theta_std + narrowed.theta_mean).all())
    assert rows.designs.frames.tolist() == [[1000, 1000]] * set_training.CHUNK_ROWS
    share = float(region.contains(prior).double().mean())
    assert 0.1 < share < 0.7, share
    for other, named in ((_design(held.experiment, (None, 1.5), ("tone", 1.0)), "Recording 1"),
                         (_design(held.experiment, ("tone", 1.0), (None, 1.0)), "Recording 1"),
                         (_design(held.experiment, (None, 1.0)), "1 recording")):
        with pytest.raises(Refusal) as refused:
            set_calibration.design_of(cfg, narrowed, other)
        assert refused.value.field == "design" and named in str(refused.value), str(refused.value)
    with pytest.raises(Refusal) as refused:
        set_calibration.calibrate_sets(cfg, narrowed, _design(held.experiment, (None, 1.5), ("tone", 1.0)),
                                       observations=4, n_samples=4, seed=1, store=held.store)
    assert refused.value.field == "design"


@pytest.fixture(scope="module")
def nowhere(cfg, held):
    """A narrowed posterior whose region, along the parent's first coordinate 50 to 51 of its spreads past its mean,
    keeps none of the prior."""
    region = _region(cfg, parent=held.parent, digest=held.observation.digest, design=_slots(held.observation),
                     lo=[50.0], hi=[51.0], fingerprint=held.prior.fingerprint)
    return _narrowed(cfg, held, region)


_CHECKS = {
    "sbc": lambda cfg, posterior, design, store: set_calibration.calibrate_sets(
        cfg, posterior, design, observations=4, n_samples=4, seed=1, store=store),
    "ppc": lambda cfg, posterior, design, store: set_predictive.predictive_check_sets(
        cfg, posterior, design=design, observations=2, references=False, seed=1, store=store),
    "step": lambda cfg, posterior, design, store: set_checks.step_check_sets(
        cfg, posterior, design, observations=4, seed=1, store=store),
    "input-use": lambda cfg, posterior, design, store: set_checks.input_use_sets(
        cfg, posterior, rows=2, seed=1, store=store),
}


@pytest.mark.parametrize("mode", list(_CHECKS))
def test_a_checks_region_it_cannot_draw_from_is_refused_under_a_flag_its_mode_takes(cfg, held, nowhere, monkeypatch,
                                                                                     mode):
    """A narrowed posterior whose region keeps none of the prior cannot have its truths or its rows drawn there: each
    check of it, the calibration, the predictive check, the step check and the input use, refuses under the posterior,
    which each mode's flags name, and not under the level, which none of them takes, before anything is simulated; the
    message says how another round draws a region that keeps more, and names no flag."""
    seeded = rng.seeded
    monkeypatch.setattr(rng, "seeded", lambda seed, device: seeded(seed, _CPU))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_calibration, "simulated_at", _spent)
    monkeypatch.setattr(set_checks, "SetSimulator", _spent)
    design = _design(held.experiment, (None, 1.0), ("tone", 1.0))
    with pytest.raises(Refusal) as refused:
        _CHECKS[mode](cfg, nowhere, design, held.store)
    said = str(refused.value)
    assert refused.value.field == "posterior", (refused.value.field, said)
    assert "None of 65,536 draws" in said and "fewer directions" in said and "--" not in said, said
    parser = build_parser().subcommands["sets"]
    (modes,) = [action.choices for action in parser._actions if isinstance(action, argparse._SubParsersAction)]
    assert tool_fields.FLAG[refused.value.field] in modes[mode]._option_string_actions, mode


# ── a round of an average ────────────────────────────────────────────────────────────────────────────────────────────
def _params(cfg) -> int:
    return len(cfg.params_dict) + len(cfg.rescale_params)


@pytest.fixture(scope="module")
def averaged(cfg, held):
    """Three trainings of the parent's design in the held store, each of its own seed, ``m1`` z-scored as the parent and
    ``m2`` and ``m3`` each by a mean and a spread of its own, and their averages: ``duo`` of the first two and ``trio``
    of all three."""
    n = _params(cfg)
    m1 = _written(held.store, cfg, held.prior, held.experiment, name="m1", seed=6)
    m2 = _written(held.store, cfg, held.prior, held.experiment, name="m2", seed=7,
                  theta_mean=torch.linspace(0.4, -0.3, n, dtype=torch.float64),
                  theta_std=torch.linspace(1.8, 0.6, n, dtype=torch.float64))
    m3 = _written(held.store, cfg, held.prior, held.experiment, name="m3", seed=8,
                  theta_mean=torch.linspace(0.1, 0.2, n, dtype=torch.float64),
                  theta_std=torch.linspace(0.9, 1.1, n, dtype=torch.float64))
    duo = set_average.average_sets(cfg, ["m1", "m2"], name="duo", store=held.store)
    trio = set_average.average_sets(cfg, ["m1", "m2", "m3"], name="trio", store=held.store)
    return SimpleNamespace(members=(m1, m2, m3), duo=duo, trio=trio)


class _RoundTrainer:
    """A stand-in for the set trainer's training of a narrowing round (``set_training.trained_posterior`` handed a
    ``narrowing``): every call's keywords recorded, and a narrowed set posterior written as the trainer writes one,
    under the name handed, its networks fresh from the seed handed and z-scored by a mean of its own, each knob resolved
    and held where the trainer's records hold it: its record's configuration the rows of a pass and of the validation,
    the most passes and the frames measured, the seed, the learned part's choice, the round's level and count of
    directions and the place in an average it was handed, and no wall-clock budget; its training block the rows and the
    passes again and the budget in its recipe alone; its round's record the one handed, with the share of the prior the
    region keeps and the share of that inside the fine-step guard. At the call of the member ``stop_at`` a stop like a
    Ctrl-C comes before anything is written, carrying ``kept`` as its kept training when given."""

    def __init__(self, cfg, experiment, *, stop_at: "int | None" = None, kept=None):
        self.cfg, self.experiment, self.stop_at, self.kept, self.calls = cfg, experiment, stop_at, kept, []

    def __call__(self, _cfg, prior, _experiment, **kwargs):
        self.calls.append(kwargs)
        averaging, narrowing = kwargs.get("averaging"), kwargs["narrowing"]
        if averaging is not None and averaging.member == self.stop_at:
            stop = KeyboardInterrupt()
            if self.kept is not None:
                stop.kept_fit = self.kept
            raise stop
        knobs = set_training.resolved_knobs(**{key: kwargs[key] for key in ("wall_s", "pass_rows", "validation_rows",
                                                                            "batch_frames", "call_frames",
                                                                            "max_passes")})
        sizes = {key: knobs[key] for key in ("pass_rows", "validation_rows", "max_passes")}
        region = narrowing.region
        config = {**sizes, "batch_frames": 2 ** 17, "call_frames": 2 ** 19, "seed": kwargs["seed"],
                  "learned": kwargs["learned"], "hpd_level": region.level, "n_directions": region.n_directions,
                  **({} if averaging is None else {"averaging": averaging.as_config()})}
        recipe = set_training.SetRecipe(wall_s=knobs["wall_s"])
        training = {"recipe": {"lr": recipe.lr, "clip": recipe.clip, "halve_after": recipe.halve_after,
                               "stop_after": recipe.stop_after, "min_delta": recipe.min_delta, "wall_s": recipe.wall_s},
                    "seed": kwargs["seed"], "learned": kwargs["learned"], **sizes}
        n = _params(self.cfg)
        written = replace(narrowing, record={**narrowing.record, "prior_kept": 0.5, "inside_guard": 1.0})
        return _written(kwargs["store"], self.cfg, prior, self.experiment, name=kwargs["name"], seed=kwargs["seed"],
                        theta_mean=torch.full((n,), 0.01 * kwargs["seed"], dtype=torch.float64), narrowing=written,
                        config=config, training=training)

    def made(self) -> list:
        """Each call's seed, name, place in an average and kept training to resume, in their order."""
        return [(call["seed"], call["name"], call.get("averaging"), call["resume_fit"]) for call in self.calls]


def _place(average, trainings, member, seeds, finished):
    """A training's place in an average whose trainings are named after it, as a run all of whose names were free names
    them."""
    names = tuple(f"{average}_{k}" for k in range(1, trainings + 1))
    return set_training.Averaging(average, trainings, member, seeds, finished, names, average)


def test_a_round_of_an_average_draws_one_region_from_the_averages_draws(cfg, held, averaged, monkeypatch, tmp_path):
    """A round of an average draws its region once, from the average's own draws at the observation (its flow drawing
    from each member in turn), in the average's coordinates, the first member's: the region's parent is the average,
    its z-scoring the first member's, and every training of the round is handed that one region. The same observation
    gives the same region, bit for bit."""
    drawn, real = [], set_rounds.region_of

    def region_of(c, parent, observation, **kwargs):
        drawn.append((parent, observation, kwargs))
        return real(c, parent, observation, n_samples=2_000, **kwargs)

    monkeypatch.setattr(set_rounds, "region_of", region_of)
    trainer = _RoundTrainer(cfg, held.experiment)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)
    store = ArtifactStore(tmp_path / "round")
    set_rounds.round_sets(cfg, averaged.duo, held.prior, held.observation, n_directions=3, seed=7, name="r",
                          store=store)
    ((parent, observation, kwargs),) = drawn
    assert parent is averaged.duo and observation is held.observation
    assert kwargs == {"level": truncate.DEFAULT_HPD, "n_directions": 3}
    regions = [call["narrowing"].region for call in trainer.calls]
    assert len(regions) == 2 and all(region is regions[0] for region in regions)
    region = regions[0]
    first, second, _third = averaged.members
    assert region.parent == averaged.duo.id and region.observation_digest == held.observation.digest
    assert torch.equal(region.theta_mean, first.theta_mean) and torch.equal(region.theta_std, first.theta_std)
    assert not torch.equal(region.theta_mean, second.theta_mean)
    again = real(cfg, averaged.duo, held.observation, level=truncate.DEFAULT_HPD, n_directions=3, n_samples=2_000)
    assert again.digest() == region.digest()


def test_a_round_of_an_average_trains_as_many_trainings_as_it_has_members_in_that_region(cfg, held, averaged,
                                                                                        monkeypatch, tmp_path):
    """A round of an average of three trainings trains three in its one region, in turn, each from its own seed (the
    seed given and those after it), under the round's name followed by ``_`` and its number, handed its place in the
    average, the region at the observation's design and every other argument as given; then the three are averaged
    under the round's name, with its note. The average written is narrowed: not amortized, its truncation the region's
    record, its parents the prior, the three trainings, the parent posterior and the observation, its fingerprints the
    observation's digest beside the prior's, its training the round's record and its sizes the members' least over
    three. It is read back only with the consent to read a narrowed posterior, holding its region and its three
    members."""
    region = _region(cfg, parent=averaged.trio, digest=held.observation.digest, design=_slots(held.observation),
                     lo=[-1.0], hi=[1.0], fingerprint=held.prior.fingerprint)
    monkeypatch.setattr(set_rounds, "region_of", lambda *args, **kwargs: region)
    trainer = _RoundTrainer(cfg, held.experiment)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)
    store = ArtifactStore(tmp_path / "round")
    narrowed = set_rounds.round_sets(cfg, averaged.trio, held.prior, held.observation, n_directions=1, seed=7,
                                     pass_rows=64, name="r", note="three", store=store)
    ids = [store.get("posterior", f"r_{k}").id for k in (1, 2, 3)]
    seeds = (7, 8, 9)
    assert trainer.made() == [(7, "r_1", _place("r", 3, 1, seeds, ()), None),
                              (8, "r_2", _place("r", 3, 2, seeds, (ids[0],)), None),
                              (9, "r_3", _place("r", 3, 3, seeds, (ids[0], ids[1])), None)]
    sets = tuple((one.set.name, tuple(one.names)) for one in averaged.trio.sets)
    for call in trainer.calls:
        handed = call["narrowing"]
        assert handed.region is region and handed.observation == held.observation.id and handed.accepted == ()
        assert handed.designs.frames.tolist() == [[1000, 1000]]
        assert {key: value for key, value in call.items() if key not in ("seed", "name", "averaging", "narrowing")} == {
            "sets": sets, "learned": True, "wall_s": None, "pass_rows": 64, "validation_rows": None,
            "batch_frames": None, "call_frames": None, "max_passes": None, "device": "cuda", "note": "three",
            "store": store, "resume_fit": None, "if_name_taken": "refuse"}
    assert narrowed.name == "r" and [member.id for member in narrowed.members] == ids
    manifest = narrowed.manifest
    assert (manifest.body["amortized"], manifest.body["truncation"]) == (False, region.as_body())
    assert manifest.parents == {"prior": held.prior.id, "member_1": ids[0], "member_2": ids[1], "member_3": ids[2],
                                "parent_posterior": averaged.trio.id, "observation": held.observation.id}
    assert manifest.fingerprints["x_obs"] == held.observation.digest
    assert manifest.body["training"]["round"] == {"truth": None, "prior_kept": 0.5, "inside_guard": 1.0}
    assert manifest.body["training"]["batch_frames"] == 2 ** 17 // 3
    assert manifest.body["training"]["averaged"]["accepted"] == ["truncated"]
    assert narrowed.region.digest() == region.digest() and narrowed.accepted == ["truncated"]
    with pytest.raises(Refusal) as refused:
        set_records.load_set_posterior(store, cfg, "r")
    assert refused.value.field == "accept_truncated", str(refused.value)
    again = set_records.load_set_posterior(store, cfg, "r", accept=Accept(truncated=True))
    assert [member.id for member in again.members] == ids and again.region.digest() == region.digest()
    assert {member.region.digest() for member in again.members} == {region.digest()}


def test_a_kept_round_of_an_average_resumes_in_its_region_and_goes_on(cfg, held, averaged, monkeypatch, tmp_path):
    """A round of an average of three stopped during its second training, which kept a pass: the exception carries the
    first, finished, beside the kept training. Resumed from the kept training with no seed given, the round draws no
    region: the second is resumed in the region its kept record holds, from its own seed, under its own name and in
    its place, the third trained after it in that region, and the three averaged, the seeds, names and places of a
    round never stopped. Refused before anything is trained: a seed other than the kept training's own, under the seed;
    a name other than the one the round was asked for, under the name; and a training finished before it narrowed in
    another region, under the kept training."""
    region = _region(cfg, parent=averaged.trio, digest=held.observation.digest, design=_slots(held.observation),
                     lo=[-1.0], hi=[1.0], fingerprint=held.prior.fingerprint)
    monkeypatch.setattr(set_rounds, "region_of", lambda *args, **kwargs: region)
    whole = _RoundTrainer(cfg, held.experiment)
    monkeypatch.setattr(set_training, "trained_posterior", whole)
    set_rounds.round_sets(cfg, averaged.trio, held.prior, held.observation, n_directions=1, seed=7, name="r",
                          store=ArtifactStore(tmp_path / "whole"))
    store = ArtifactStore(tmp_path / "stopped")
    stopped = _RoundTrainer(cfg, held.experiment, stop_at=2, kept=SimpleNamespace(id="kept"))
    monkeypatch.setattr(set_training, "trained_posterior", stopped)
    with pytest.raises(KeyboardInterrupt) as stop:
        set_rounds.round_sets(cfg, averaged.trio, held.prior, held.observation, n_directions=1, seed=7, name="r",
                              store=store)
    first = store.get("posterior", "r_1").id
    assert stop.value.finished == (first,) and stop.value.kept_fit.id == "kept"
    place = stopped.calls[1]["averaging"]
    assert place == _place("r", 3, 2, (7, 8, 9), (first,))
    kept, _identity = _kept_fit(cfg, held, store, region, parent=averaged.trio, seed=8, name="r_2",
                                config={"averaging": place.as_config()})
    monkeypatch.setattr(set_rounds, "region_of", _spent)
    trainer = _RoundTrainer(cfg, held.experiment)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)

    def refused(field, *said, **given):
        with pytest.raises(Refusal) as error:
            set_rounds.round_sets(cfg, averaged.trio, held.prior, held.observation,
                                  **{"n_directions": 1, "seed": None, "resume_fit": kept.id, "store": store, **given})
        assert error.value.field == field, (field, error.value.field, str(error.value))
        for words in said:
            assert words in str(error.value), (words, str(error.value))
        assert trainer.calls == []

    other = _region(cfg, parent=averaged.trio, digest=held.observation.digest, design=_slots(held.observation),
                    lo=[-2.0], hi=[2.0], fingerprint=held.prior.fingerprint)
    elsewhere = _RoundTrainer(cfg, held.experiment)(
        cfg, held.prior, held.experiment, **{**stopped.calls[0], "name": "elsewhere",
                                              "narrowing": replace(stopped.calls[0]["narrowing"], region=other)})
    moved = replace(kept, config={"averaging": replace(place, finished=(elsewhere.id,)).as_config()})
    with monkeypatch.context() as patch:
        patch.setattr(set_average, "average_sets", _spent)
        refused("seed", "seed 8", seed=9)
        refused("name", "'r'", name="other")
        patch.setattr(set_fit_state, "kept_set_fit", lambda _store, ref: moved)
        refused("resume_fit", elsewhere.id, "another region")
    narrowed = set_rounds.round_sets(cfg, averaged.trio, held.prior, held.observation, n_directions=1, seed=None,
                                     resume_fit=kept.id, store=store)
    second, third = (store.get("posterior", name).id for name in ("r_2", "r_3"))
    assert trainer.made() == [(8, "r_2", place, kept.id), (9, "r_3", _place("r", 3, 3, (7, 8, 9), (first, second)),
                                                           None)]
    assert all(call["narrowing"].region.digest() == region.digest() for call in trainer.calls)
    assert [member.id for member in narrowed.members] == [first, second, third] and narrowed.name == "r"
    assert ([(seed, name, (p.average, p.trainings, p.member, p.seeds, p.names, p.asked))
             for seed, name, p, _resume in [*stopped.made()[:1], *trainer.made()]]
            == [(seed, name, (p.average, p.trainings, p.member, p.seeds, p.names, p.asked))
                for seed, name, p, _resume in whole.made()])
    assert narrowed.region.digest() == region.digest()


def _without_finished(made) -> list:
    """Each call's seed, name and place in an average but the trainings finished before it, which are ids of a store."""
    return [(seed, name, (p.average, p.trainings, p.member, p.seeds, p.names, p.asked))
            for seed, name, p, _resume in made]


def test_a_round_continued_after_a_stop_between_trainings_reaches_the_same_average(cfg, held, averaged, monkeypatch,
                                                                                   tmp_path):
    """A round of an average of three stopped between its first and its second training keeps no training: the
    exception carries the first, finished, and no kept training, and the first is listed among the averages begun and
    not written, its record showing it a round's, narrowed in the round's region, its parents the average and the
    observation. Continued after it, given no seed and no name, the round draws no region: the second and the third are
    trained in the region the first's record holds, around the observation, from the round's seeds, under its names and
    in their places, and the three averaged under the round's name, read under the round's own consent to read the
    narrowed trainings it trained, which the average's record names: the seeds, names, places and region of a round
    never stopped. Then nothing is listed."""
    region = _region(cfg, parent=averaged.trio, digest=held.observation.digest, design=_slots(held.observation),
                     lo=[-1.0], hi=[1.0], fingerprint=held.prior.fingerprint)
    monkeypatch.setattr(set_rounds, "region_of", lambda *args, **kwargs: region)
    whole = _RoundTrainer(cfg, held.experiment)
    monkeypatch.setattr(set_training, "trained_posterior", whole)
    never = set_rounds.round_sets(cfg, averaged.trio, held.prior, held.observation, n_directions=1, seed=7, name="r",
                                  store=ArtifactStore(tmp_path / "whole"))
    store = ArtifactStore(tmp_path / "stopped")
    stopped = _RoundTrainer(cfg, held.experiment, stop_at=2)
    monkeypatch.setattr(set_training, "trained_posterior", stopped)
    with pytest.raises(KeyboardInterrupt) as stop:
        set_rounds.round_sets(cfg, averaged.trio, held.prior, held.observation, n_directions=1, seed=7, name="r",
                              store=store)
    first = store.get("posterior", "r_1")
    assert stop.value.finished == (first.id,) and not hasattr(stop.value, "kept_fit")
    (listed,) = set_average.unfinished_averages(store)
    assert listed.id == first.id and listed.body["truncation"] == region.as_body()
    assert (listed.parents["parent_posterior"], listed.parents["observation"]) == (averaged.trio.id,
                                                                                   held.observation.id)
    assert set_average.continued_as(listed) == "round"
    monkeypatch.setattr(set_rounds, "region_of", _spent)
    trainer = _RoundTrainer(cfg, held.experiment)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)
    narrowed = set_rounds.round_sets(cfg, averaged.trio, held.prior, held.observation, n_directions=1, seed=None,
                                     continue_after=first.id, store=store)
    second, third = (store.get("posterior", name).id for name in ("r_2", "r_3"))
    assert trainer.made() == [(8, "r_2", _place("r", 3, 2, (7, 8, 9), (first.id,)), None),
                              (9, "r_3", _place("r", 3, 3, (7, 8, 9), (first.id, second)), None)]
    assert all(call["narrowing"].region.digest() == region.digest() for call in trainer.calls)
    assert [call["narrowing"].observation for call in trainer.calls] == [held.observation.id] * 2
    assert _without_finished([*stopped.made()[:1], *trainer.made()]) == _without_finished(whole.made())
    assert narrowed.name == never.name == "r" and [member.id for member in narrowed.members] == [first.id, second,
                                                                                                    third]
    assert narrowed.region.digest() == never.region.digest() == region.digest()
    assert narrowed.manifest.body["training"]["averaged"]["accepted"] == ["truncated"]
    assert set_average.unfinished_averages(store) == []


def _edited_record(store, ref: str, edit) -> None:
    """The record of the posterior ``ref`` in ``store`` changed by ``edit`` and written back."""
    path = store.path("posterior", store.get("posterior", ref).id) / "manifest.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    edit(document)
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")


def test_a_round_continuation_that_cannot_be_made_is_refused_before_anything_is_trained(cfg, held, averaged,
                                                                                         monkeypatch, tmp_path):
    """Continuing a round of an average after a finished training is refused before any region is drawn and anything
    trained or written. Under the training to continue after: beside a kept training to resume; for a parent of one
    training, whose round is one training; a posterior that is not there; a training of an average that is no round's,
    which is continued as a training; one whose record holds no region that can be read; and one a training finished
    before which was narrowed in another region. Under the posterior, the level, the directions and the observation, as
    a resumed round is: a parent that is not the one the region was drawn from, and another level, count of directions
    or observation than the region's. And, by the continuation an averaged training makes, under its own keys: a seed
    other than the next training's, a name other than the round's, and settings other than those it was trained with."""
    region = _region(cfg, parent=averaged.trio, digest=held.observation.digest, design=_slots(held.observation),
                     lo=[-1.0], hi=[1.0], fingerprint=held.prior.fingerprint)
    monkeypatch.setattr(set_rounds, "region_of", lambda *args, **kwargs: region)
    store = ArtifactStore(tmp_path / "stopped")
    stopped = _RoundTrainer(cfg, held.experiment, stop_at=2)
    monkeypatch.setattr(set_training, "trained_posterior", stopped)
    with pytest.raises(KeyboardInterrupt):
        set_rounds.round_sets(cfg, averaged.trio, held.prior, held.observation, n_directions=1, seed=7, name="r",
                              store=store)
    first = store.get("posterior", "r_1").id
    _written(store, cfg, held.prior, held.experiment, name="t_1", seed=30,
             config={"averaging": _place("t", 2, 1, (30, 31), ()).as_config()})
    other = _region(cfg, parent=averaged.trio, digest=held.observation.digest, design=_slots(held.observation),
                    lo=[-2.0], hi=[2.0], fingerprint=held.prior.fingerprint)
    elsewhere = _RoundTrainer(cfg, held.experiment)(
        cfg, held.prior, held.experiment, **{**stopped.calls[0], "name": "elsewhere",
                                              "narrowing": replace(stopped.calls[0]["narrowing"], region=other)})
    _RoundTrainer(cfg, held.experiment)(
        cfg, held.prior, held.experiment, **{**stopped.calls[0], "name": "q_2", "seed": 8,
                                              "averaging": _place("q", 3, 2, (7, 8, 9), (elsewhere.id,))})
    _RoundTrainer(cfg, held.experiment)(
        cfg, held.prior, held.experiment, **{**stopped.calls[0], "name": "cut_1", "seed": 40,
                                              "averaging": _place("cut", 3, 1, (40, 41, 42), ())})
    _edited_record(store, "cut_1", lambda m: m["body"]["truncation"].pop("axes"))
    monkeypatch.setattr(set_rounds, "region_of", _spent)
    trainer = _RoundTrainer(cfg, held.experiment)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)
    monkeypatch.setattr(set_average, "average_sets", _spent)
    before = sorted(row.id for row in store.list("posterior"))

    def refused(field, *said, parent=None, observation=None, **given):
        with pytest.raises(Refusal) as error:
            set_rounds.round_sets(cfg, averaged.trio if parent is None else parent, held.prior,
                                  held.observation if observation is None else observation,
                                  **{"n_directions": 1, "seed": None, "continue_after": first, "store": store, **given})
        assert error.value.field == field, (field, error.value.field, str(error.value))
        for words in said:
            assert words in str(error.value), (words, str(error.value))
        assert trainer.calls == [] and sorted(row.id for row in store.list("posterior")) == before

    refused("continue_after", "not both", resume_fit="kf")
    refused("continue_after", "'parent'", "one training", parent=held.parent)
    refused("continue_after", "'nowhere'", continue_after="nowhere")
    refused("continue_after", "'t_1'", "as a training", continue_after="t_1")
    refused("continue_after", "'cut_1'", "region", continue_after="cut_1")
    refused("continue_after", elsewhere.id, "another region", continue_after="q_2")
    refused("posterior", averaged.trio.id, parent=averaged.duo)
    refused("hpd_level", "0.99", hpd_level=0.99)
    refused("n_directions", "2 are given", n_directions=2)
    refused("observation", "f" * 16, observation=replace(held.observation, digest="f" * 16))
    refused("seed", "seed 8", seed=9)
    refused("name", "'r'", name="other")
    refused("continue_after", "the rows of a pass", "64", pass_rows=64)


def test_a_round_continued_or_resumed_with_another_observation_record_is_refused_before_any_training(
        cfg, held, averaged, monkeypatch, tmp_path):
    """A round of an average of three stopped between its first and second trainings, the first narrowed around the
    held observation: continued after the first, and then resumed from a kept training of its second, with another
    record of the same recordings, whose digest, and so whose region, is the same, the round is refused under the
    observation before any region is drawn or anything trained or written, naming the first and both records: the
    average its trainings make names one observation among its parents, every training's own, and would be refused
    once they were trained."""
    region = _region(cfg, parent=averaged.trio, digest=held.observation.digest, design=_slots(held.observation),
                     lo=[-1.0], hi=[1.0], fingerprint=held.prior.fingerprint)
    again = set_inference.infer_sets(cfg, held.parent, held.experiment, held.given, n_samples=4, store=held.store)
    other = set_inference.load_set_observation(held.store, cfg, again.manifest.parents["observation"])
    assert other.id != held.observation.id and other.digest == held.observation.digest
    monkeypatch.setattr(set_rounds, "region_of", lambda *args, **kwargs: region)
    store = ArtifactStore(tmp_path / "stopped")
    monkeypatch.setattr(set_training, "trained_posterior", _RoundTrainer(cfg, held.experiment, stop_at=2))
    with pytest.raises(KeyboardInterrupt):
        set_rounds.round_sets(cfg, averaged.trio, held.prior, held.observation, n_directions=1, seed=7, name="r",
                              store=store)
    first = store.get("posterior", "r_1").id
    monkeypatch.setattr(set_rounds, "region_of", _spent)
    trainer = _RoundTrainer(cfg, held.experiment)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)
    before = sorted(row.id for row in store.list("posterior"))

    def refused(**given):
        with pytest.raises(Refusal) as error:
            set_rounds.round_sets(cfg, averaged.trio, held.prior, other, n_directions=1, seed=None, store=store,
                                  **given)
        said = str(error.value)
        assert error.value.field == "observation", (error.value.field, said)
        assert "'r_1'" in said and held.observation.id in said and other.id in said, said
        assert trainer.calls == [] and sorted(row.id for row in store.list("posterior")) == before

    refused(continue_after=first)
    kept, _identity = _kept_fit(cfg, held, store, region, parent=averaged.trio, seed=8, name="r_2",
                                config={"averaging": _place("r", 3, 2, (7, 8, 9), (first,)).as_config()})
    refused(resume_fit=kept.id)


def _unreadable(store, ref: str) -> str:
    """The posterior ``ref`` of ``store`` left with its record whole and its file not the one written, so that it will
    not load; its id."""
    id_ = store.get("posterior", ref).id
    (store.path("posterior", id_) / set_records.PAYLOAD).write_bytes(b"not the file written")
    return id_


def test_a_continuation_from_a_record_that_will_not_load_is_refused_before_any_training(cfg, held, averaged,
                                                                                       monkeypatch, tmp_path):
    """A finished training whose record is whole and whose file is not the one written, so that it will not load: a
    round of an average continued after it, the round resumed from a kept training after it, and an averaged training
    continued after a training of its own that will not load, are each refused before anything is trained or written,
    under the training continued after or the kept training, naming it, with what its loader says. The round's
    training is read under the round's own consent to read a narrowed posterior, and refused for its file alone."""
    region = _region(cfg, parent=averaged.trio, digest=held.observation.digest, design=_slots(held.observation),
                     lo=[-1.0], hi=[1.0], fingerprint=held.prior.fingerprint)
    monkeypatch.setattr(set_rounds, "region_of", lambda *args, **kwargs: region)
    store = ArtifactStore(tmp_path / "stopped")
    monkeypatch.setattr(set_training, "trained_posterior", _RoundTrainer(cfg, held.experiment, stop_at=2))
    with pytest.raises(KeyboardInterrupt):
        set_rounds.round_sets(cfg, averaged.trio, held.prior, held.observation, n_directions=1, seed=7, name="r",
                              store=store)
    first = _unreadable(store, "r_1")
    _written(store, cfg, held.prior, held.experiment, name="t_1", seed=30,
             config={"averaging": _place("t", 2, 1, (30, 31), ()).as_config()})
    _unreadable(store, "t_1")
    monkeypatch.setattr(set_rounds, "region_of", _spent)
    trainer = _RoundTrainer(cfg, held.experiment)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)
    monkeypatch.setattr(set_training, "train_sets", _spent)
    monkeypatch.setattr(set_average, "average_sets", _spent)
    before = sorted(row.id for row in store.list("posterior"))

    def refused(field, *said, run):
        with pytest.raises(Refusal) as error:
            run()
        assert error.value.field == field, (field, error.value.field, str(error.value))
        for words in (*said, "cannot be read", "not the one written"):
            assert words in str(error.value), (words, str(error.value))
        assert trainer.calls == [] and sorted(row.id for row in store.list("posterior")) == before

    refused("continue_after", "'r_1'", run=lambda: set_rounds.round_sets(
        cfg, averaged.trio, held.prior, held.observation, n_directions=1, seed=None, continue_after=first,
        store=store))
    refused("continue_after", "'t_1'", run=lambda: set_average.train_averaged_sets(
        cfg, held.prior, held.experiment, continue_after="t_1", store=store))
    kept, _identity = _kept_fit(cfg, held, store, region, parent=averaged.trio, seed=8, name="r_2",
                                config={"averaging": _place("r", 3, 2, (7, 8, 9), (first,)).as_config()})
    refused("resume_fit", first, run=lambda: set_rounds.round_sets(
        cfg, averaged.trio, held.prior, held.observation, n_directions=1, seed=None, resume_fit=kept.id,
        store=store))


def test_a_round_of_one_training_is_the_trainer_s_one_round(cfg, held, monkeypatch):
    """A round of a posterior of one training is the set trainer's training of a narrowing round, called once, as it
    always was: handed the round's region, its seed, its name and every other argument as given, and no place in an
    average; nothing is trained in turn or averaged, and its posterior is returned as the trainer wrote it. (A round of
    an average was refused before; it now trains a narrowed training for each of the average's members.)"""
    region = _tight_region(cfg, held)
    monkeypatch.setattr(set_rounds, "region_of", lambda *args, **kwargs: region)
    handed = []
    monkeypatch.setattr(set_training, "trained_posterior", lambda *args, **kwargs: handed.append((args, kwargs))
                        or "trained")
    monkeypatch.setattr(set_average, "train_in_turn", _spent)
    monkeypatch.setattr(set_average, "average_sets", _spent)
    assert set_rounds.round_sets(cfg, held.parent, held.prior, held.observation, n_directions=3, seed=3, pass_rows=64,
                                 name="one", note="n", store=held.store) == "trained"
    ((args, kwargs),) = handed
    assert args[1] is held.prior and args[2] is held.parent.experiment
    assert set(kwargs) == {"sets", "learned", "seed", "wall_s", "pass_rows", "validation_rows", "batch_frames",
                           "call_frames", "max_passes", "device", "name", "note", "store", "resume_fit",
                           "if_name_taken", "narrowing"}, sorted(kwargs)
    assert (kwargs["seed"], kwargs["name"], kwargs["note"], kwargs["pass_rows"], kwargs["resume_fit"]) == (
        3, "one", "n", 64, None)
    assert kwargs["narrowing"].region is region and kwargs["store"] is held.store
    with pytest.raises(Refusal) as refused:
        set_rounds.round_sets(cfg, held.parent, held.prior, held.observation, seed=None, store=held.store)
    assert refused.value.field == "seed", str(refused.value)


def test_a_further_round_of_a_narrowed_average_narrows_around_its_observation_alone(cfg, held, averaged, monkeypatch,
                                                                                    tmp_path):
    """A narrowed average, a round of an average, is narrowed again around its own observation alone: around another it
    is refused under the observation before anything is drawn or trained; around its own, its region is drawn from the
    narrowed average and as many trainings as it has members are trained in it, each handed the consent the narrowed
    average was read under, and averaged into a narrowed average whose parent posterior is the narrowed one."""
    region = _region(cfg, parent=averaged.duo, digest=held.observation.digest, design=_slots(held.observation),
                     lo=[-1.0], hi=[1.0], fingerprint=held.prior.fingerprint)
    monkeypatch.setattr(set_rounds, "region_of", lambda *args, **kwargs: region)
    monkeypatch.setattr(set_training, "trained_posterior", _RoundTrainer(cfg, held.experiment))
    store = ArtifactStore(tmp_path / "rounds")
    set_rounds.round_sets(cfg, averaged.duo, held.prior, held.observation, n_directions=1, seed=7, name="r",
                          store=store)
    narrowed = set_records.load_set_posterior(store, cfg, "r", accept=Accept(truncated=True))
    monkeypatch.setattr(set_rounds, "region_of", _spent)
    monkeypatch.setattr(set_training, "trained_posterior", _spent)
    other = replace(held.observation, digest="f" * 16)
    with pytest.raises(Refusal) as refused:
        set_rounds.round_sets(cfg, narrowed, held.prior, other, n_directions=1, seed=3, name="again", store=store)
    assert refused.value.field == "observation" and narrowed.region.observation_digest in str(refused.value)
    further = _region(cfg, parent=narrowed, digest=held.observation.digest, design=_slots(held.observation),
                      lo=[-0.5], hi=[0.5], fingerprint=held.prior.fingerprint)
    asked = []
    monkeypatch.setattr(set_rounds, "region_of", lambda c, parent, *args, **kwargs: asked.append(parent) or further)
    trainer = _RoundTrainer(cfg, held.experiment)
    monkeypatch.setattr(set_training, "trained_posterior", trainer)
    again = set_rounds.round_sets(cfg, narrowed, held.prior, held.observation, n_directions=1, seed=3, name="again",
                                  store=store)
    assert asked == [narrowed] and len(trainer.calls) == 2
    assert {call["narrowing"].accepted for call in trainer.calls} == {("truncated",)}
    assert all(call["narrowing"].region is further for call in trainer.calls)
    assert again.manifest.parents["parent_posterior"] == narrowed.id and len(again.members) == 2
    assert again.region.digest() == further.digest()


# ── on the card ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _simulated_observation(card, store, posterior, prior, design, *, seed: int, variables=None):
    """One observation simulated at ``design`` from a truth drawn from the prior, its recordings, of the variables
    ``variables`` names (every one for None), put back in their channels' units, written as a simulated observation; and
    its truth."""
    designs = set_calibration.design_of(card, posterior, design, variables=variables)
    loaded = set_records.load_training_prior(store, card, prior.id)
    simulated = set_calibration.simulated_observations(card, posterior, loaded, designs, count=1, name="observation",
                                                       seed=seed, device="cuda")
    traces = [trace for trace, _finite in set_calibration.channel_recordings(simulated.batch)]
    conditions = {condition.name: condition for condition in design.conditions}
    observed = []
    for slot, recording in enumerate(design.recordings):
        trace = traces[slot]
        frames = int(trace.shape[0])
        given = GivenRecording(f"simulated recording {slot + 1}", recording.condition, design.frame_interval)
        observed.append(set_inference.Observed(
            given=given, label=f"Recording {slot + 1}", trace=trace,
            condition=None if recording.condition is None else conditions[recording.condition], frames=frames,
            length=frames * design.frame_interval, file={"path": given.path, "sha256": None}))
    truth = simulated.physical[0].double()
    ref = set_inference.write_set_observation(store, card, design, observed, width=posterior.encoder.width,
                                              variables=variables, truth=truth)
    return set_inference.load_set_observation(store, card, ref), truth


@pytest.mark.gpu
def test_a_tiny_round_runs_on_the_card(cfg, store, monkeypatch, tmp_path):
    """A tiny training of the development family cut to recordings of 1 to 2 s (a pass of 64 rows, a validation of 32,
    two passes), a simulated observation at a design of a spontaneous recording and a tone of 1 s, and a round of two
    passes on it, along the parent's five best-constrained axes at 0.999: the round's posterior reads back narrowed,
    with the consent, around the observation and its design, its record holding the share of the prior the region
    keeps and whether the truth lies inside each direction; every row it simulated, a pass's and the validation's, is
    at the observation's design, and of each call's rows more than 99 % read back inside the region (each was drawn
    inside it, and its parameters, simulated in single precision, are put back into the parent's coordinates here, so
    that a row drawn at the region's edge may read back a rounding outside); an inference with it on the observation's
    own recordings runs."""
    experiment = _experiment(noise=0.5)
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    tiny = dict(pass_rows=64, validation_rows=32, max_passes=2, batch_frames=2 ** 17, call_frames=2 ** 19)
    began = time.monotonic()
    parent = set_training.train_sets(cfg, prior, experiment, seed=11, store=store, **tiny)
    card = _config("cuda")
    loaded = set_records.load_set_posterior(store, card, parent.id)
    design = _design(experiment, (None, 1.0), ("tone", 1.0))
    observation, truth = _simulated_observation(card, store, loaded, prior, design, seed=5)
    rows = []
    simulate = set_simulation.SetSimulator.simulate

    def recorded(self, nd, rescale, designs, **kwargs):
        rows.append((nd.clone(), rescale.clone(), designs.frames.clone()))
        return simulate(self, nd, rescale, designs, **kwargs)

    monkeypatch.setattr(set_simulation.SetSimulator, "simulate", recorded)
    narrowed = set_rounds.round_sets(cfg, parent, prior, observation, seed=12, store=store, **tiny)
    seconds = time.monotonic() - began
    region = narrowed.region
    assert narrowed.accepted == ["truncated"] and region.parent == parent.id
    assert (region.level, region.n_directions, region.observation_digest) == (0.999, 5, observation.digest)
    assert region.prior_fingerprint == prior.fingerprint
    body = narrowed.manifest.body
    assert (body["amortized"], body["truncation"]) == (False, region.as_body())
    assert narrowed.manifest.parents == {"prior": prior.id, "parent_posterior": parent.id,
                                         "observation": observation.id}
    held = body["training"]["round"]
    assert 0.0 < held["prior_kept"] <= 1.0 and 0.0 < held["inside_guard"] <= 1.0
    assert [entry["direction"] for entry in held["truth"]] == [0, 1, 2, 3, 4]
    assert body["training"]["passes"] == 2
    # every row the round simulated: inside the region, at the observation's design
    T = reparam.build_inferred_bijection(cfg, log_params=list(body["transform"]["log_params"]))
    names, model_names = list(cfg.params_dict), list(registry.get(_NAME).compiled.param_names)
    assert rows, "the round simulated nothing"
    for nd, rescale, frames in rows:
        physical = torch.zeros((nd.shape[0], len(names) + rescale.shape[1]), dtype=torch.float32)
        physical[:, [names.index(name) for name in model_names]] = nd
        physical[:, len(names):] = rescale
        latent = T.inv(physical).double()
        inside = region.contains(latent)
        assert float(inside.double().mean()) > 0.99, float(inside.double().mean())
        assert frames.tolist() == [[1000, 1000]] * int(frames.shape[0])
    again = set_records.load_set_posterior(store, card, narrowed.id, accept=Accept(truncated=True))
    given = []
    for number, one in enumerate(observation.recordings, start=1):
        path = tmp_path / f"recording-{number}.npy"
        np.save(path, one.trace.numpy())
        given.append(GivenRecording(str(path), None if one.condition is None else one.condition.name,
                                    one.frame_interval))
    inference = set_inference.infer_sets(card, again, design, given, n_samples=16, store=store)
    assert inference.results["accepted"] == ["truncated"]
    assert seconds < 900, seconds


@pytest.mark.gpu
def test_a_kept_round_stopped_after_a_pass_resumes_to_its_end(cfg, store, monkeypatch):
    """A tiny training, as above, a simulated observation at a design of a spontaneous recording and a tone of 1 s, and
    a round of two passes on it stopped like a Ctrl-C right after its first pass is saved: the round is kept, after one
    pass, resumable, its region in its record, around the observation and drawn from the parent. The same round given
    the kept one resumes it in that region, without drawing another, and runs to its end: its posterior reads back
    narrowed in the same region, its record saying it was resumed after two passes, and the kept round is let go."""
    experiment = _experiment(noise=0.5)
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    tiny = dict(pass_rows=64, validation_rows=32, max_passes=2, batch_frames=2 ** 17, call_frames=2 ** 19)
    began = time.monotonic()
    parent = set_training.train_sets(cfg, prior, experiment, seed=11, store=store, **tiny)
    card = _config("cuda")
    design = _design(experiment, (None, 1.0), ("tone", 1.0))
    observation, _truth = _simulated_observation(card, store, set_records.load_set_posterior(store, card, parent.id),
                                                 prior, design, seed=5)
    save_pass = set_fit_state.SetFitSession.save_pass

    def stop_after_the_first(self, take):
        save_pass(self, take)
        if self.passes == 1:
            raise KeyboardInterrupt

    with monkeypatch.context() as stopping:
        stopping.setattr(set_fit_state.SetFitSession, "save_pass", stop_after_the_first)
        with pytest.raises(KeyboardInterrupt) as stop:
            set_rounds.round_sets(cfg, parent, prior, observation, seed=12, store=store, **tiny)
    note = stop.value.kept_fit
    (kept,) = set_fit_state.kept_set_fits(store)
    assert (kept.id, kept.can_resume, kept.passes) == (note.id, True, 1)
    region = set_rounds.SetRegion.from_body(kept.region)
    assert (region.parent, region.observation_digest) == (parent.id, observation.digest)
    monkeypatch.setattr(set_rounds, "region_of", _spent)
    resumed = set_rounds.round_sets(cfg, parent, prior, observation, seed=12, store=store, resume_fit=kept.id, **tiny)
    training = resumed.manifest.body["training"]
    assert (training["resumed_fit"], training["passes"]) == (True, 2)
    assert resumed.accepted == ["truncated"] and resumed.region.digest() == region.digest()
    assert set_fit_state.kept_set_fits(store) == []
    assert time.monotonic() - began < 900


@pytest.mark.gpu
def test_a_tiny_round_of_an_average_of_two_runs_on_the_card(cfg, store):
    """Two tiny trainings of the development family cut to recordings of 1 to 2 s (a pass of 64 rows, a validation of
    32, two passes) averaged, a simulated observation at a design of a spontaneous recording and a tone of 1 s, and a
    round of the average on it, two passes a member: the narrowed average reads back only with the consent, its two
    members each narrowed in its one region, drawn from the average around the observation; the whole under 30
    minutes."""
    experiment = _experiment(noise=0.5)
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    tiny = dict(pass_rows=64, validation_rows=32, max_passes=2, batch_frames=2 ** 17, call_frames=2 ** 19)
    began = time.monotonic()
    average = set_average.train_averaged_sets(cfg, prior, experiment, trainings=2, seed=11, name="avg", store=store,
                                              **tiny)
    card = _config("cuda")
    design = _design(experiment, (None, 1.0), ("tone", 1.0))
    observation, _truth = _simulated_observation(card, store, set_records.load_set_posterior(store, card, average.id),
                                                 prior, design, seed=5)
    narrowed = set_rounds.round_sets(cfg, average, prior, observation, seed=12, name="r", store=store, **tiny)
    region = narrowed.region
    assert narrowed.accepted == ["truncated"] and region.parent == average.id
    assert region.observation_digest == observation.digest
    assert [member.name for member in narrowed.members] == ["r_1", "r_2"]
    assert {member.region.digest() for member in narrowed.members} == {region.digest()}
    assert [store.get("posterior", name).config["seed"] for name in ("r_1", "r_2")] == [12, 13]
    assert all(store.get("posterior", name).body["training"]["passes"] == 2 for name in ("r_1", "r_2"))
    with pytest.raises(Refusal) as refused:
        set_records.load_set_posterior(store, card, "r")
    assert refused.value.field == "accept_truncated"
    again = set_records.load_set_posterior(store, card, "r", accept=Accept(truncated=True))
    assert len(again.members) == 2 and again.region.digest() == region.digest()
    assert again.manifest.parents["parent_posterior"] == average.id
    assert time.monotonic() - began < 1800


@pytest.mark.gpu
def test_a_round_of_an_average_continued_on_the_card(cfg, store, monkeypatch):
    """Two tiny trainings of the development family cut to recordings of 1 to 2 s (a pass of 64 rows, a validation of
    32, one pass) averaged, a simulated observation at a design of a spontaneous recording and a tone of 1 s, and a
    round of the average on it, one pass a member, stopped like a Ctrl-C between its two trainings, before the second
    begins: the first finished, narrowed in the region drawn from the average around the observation, no training
    kept, and the first listed among the averages begun and not written. Continued after the first, on its record as
    the trainer wrote it, given no seed and no name, the round draws no region: the second is trained in the first's
    region and the two averaged into the narrowed average ``r``, the members, seeds and names of a round never stopped
    (``r_1`` from the seed 12 and ``r_2`` from the seed 13), each narrowed in the one region, the average's record
    naming the round's consent to read them; nothing is listed after; the whole under 30 minutes."""
    experiment = _experiment(noise=0.5)
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    tiny = dict(pass_rows=64, validation_rows=32, max_passes=1, batch_frames=2 ** 17, call_frames=2 ** 19)
    began = time.monotonic()
    average = set_average.train_averaged_sets(cfg, prior, experiment, trainings=2, seed=11, name="avg", store=store,
                                              **tiny)
    card = _config("cuda")
    design = _design(experiment, (None, 1.0), ("tone", 1.0))
    observation, _truth = _simulated_observation(card, store, set_records.load_set_posterior(store, card, average.id),
                                                 prior, design, seed=5)
    trained = set_training.trained_posterior

    def stop_before_the_second(*args, **kwargs):
        if kwargs["averaging"].member == 2:
            raise KeyboardInterrupt
        return trained(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(set_training, "trained_posterior", stop_before_the_second)
        with pytest.raises(KeyboardInterrupt) as stop:
            set_rounds.round_sets(cfg, average, prior, observation, seed=12, name="r", store=store, **tiny)
    first = store.get("posterior", "r_1")
    assert stop.value.finished == (first.id,) and set_fit_state.kept_set_fits(store) == []
    assert [m.id for m in set_average.unfinished_averages(store)] == [first.id]
    region = set_rounds.SetRegion.from_body(first.body["truncation"])
    assert (region.parent, region.observation_digest) == (average.id, observation.digest)
    monkeypatch.setattr(set_rounds, "region_of", _spent)
    narrowed = set_rounds.round_sets(cfg, average, prior, observation, seed=None, continue_after=first.id,
                                     store=store, **tiny)
    second = store.get("posterior", "r_2")
    assert narrowed.name == "r" and [member.id for member in narrowed.members] == [first.id, second.id]
    assert [(m.name, m.config["seed"]) for m in (first, second)] == [("r_1", 12), ("r_2", 13)]
    assert second.config["averaging"] == _place("r", 2, 2, (12, 13), (first.id,)).as_config()
    assert {member.region.digest() for member in narrowed.members} == {region.digest()}
    assert narrowed.region.digest() == region.digest()
    assert narrowed.manifest.body["training"]["averaged"]["accepted"] == ["truncated"]
    assert set_average.unfinished_averages(store) == []
    assert time.monotonic() - began < 1800


@pytest.mark.gpu
def test_a_kept_round_of_an_average_resumed_on_the_card(cfg, store, monkeypatch):
    """Two tiny trainings of the development family cut to recordings of 1 to 2 s (a pass of 64 rows, a validation of
    32, one pass) averaged, a simulated observation at a design of a spontaneous recording and a tone of 1 s, and a
    round of the average on it, two passes a member, stopped like a Ctrl-C right after its second training saves its
    first pass: the first finished, narrowed in the region drawn from the average around the observation, and the
    second kept after one pass, resumable, in that region. Resumed from the kept training, given no seed and no name,
    the round draws no region: the second is resumed in the kept region and trained to its end, its record saying it
    was resumed after two passes, and the two averaged into the narrowed average ``r``, the members, seeds, names and
    places of a round never stopped (``r_1`` from the seed 12 and ``r_2`` from the seed 13), each narrowed in the one
    region; the kept training is let go and nothing is listed after; the whole under 30 minutes."""
    experiment = _experiment(noise=0.5)
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    tiny = dict(pass_rows=64, validation_rows=32, batch_frames=2 ** 17, call_frames=2 ** 19)
    began = time.monotonic()
    average = set_average.train_averaged_sets(cfg, prior, experiment, trainings=2, seed=11, name="avg", store=store,
                                              max_passes=1, **tiny)
    card = _config("cuda")
    design = _design(experiment, (None, 1.0), ("tone", 1.0))
    observation, _truth = _simulated_observation(card, store, set_records.load_set_posterior(store, card, average.id),
                                                 prior, design, seed=5)
    save_pass, firsts = set_fit_state.SetFitSession.save_pass, []

    def stop_after_the_seconds_first(self, take):
        save_pass(self, take)
        if self.passes == 1:
            firsts.append(self)
            if len(firsts) == 2:
                raise KeyboardInterrupt

    with monkeypatch.context() as stopping:
        stopping.setattr(set_fit_state.SetFitSession, "save_pass", stop_after_the_seconds_first)
        with pytest.raises(KeyboardInterrupt) as stop:
            set_rounds.round_sets(cfg, average, prior, observation, seed=12, name="r", store=store, max_passes=2,
                                  **tiny)
    first = store.get("posterior", "r_1")
    (kept,) = set_fit_state.kept_set_fits(store)
    assert stop.value.finished == (first.id,) and stop.value.kept_fit.id == kept.id
    assert (kept.can_resume, kept.passes) == (True, 1)
    region = set_rounds.SetRegion.from_body(first.body["truncation"])
    assert (region.parent, region.observation_digest) == (average.id, observation.digest)
    assert set_rounds.SetRegion.from_body(kept.region).digest() == region.digest()
    monkeypatch.setattr(set_rounds, "region_of", _spent)
    narrowed = set_rounds.round_sets(cfg, average, prior, observation, seed=None, resume_fit=kept.id, store=store,
                                     max_passes=2, **tiny)
    second = store.get("posterior", "r_2")
    assert narrowed.name == "r" and [member.id for member in narrowed.members] == [first.id, second.id]
    assert [(m.name, m.config["seed"]) for m in (first, second)] == [("r_1", 12), ("r_2", 13)]
    assert second.config["averaging"] == _place("r", 2, 2, (12, 13), (first.id,)).as_config()
    assert (second.body["training"]["resumed_fit"], second.body["training"]["passes"]) == (True, 2)
    assert {member.region.digest() for member in narrowed.members} == {region.digest()}
    assert narrowed.region.digest() == region.digest()
    assert set_fit_state.kept_set_fits(store) == [] and set_average.unfinished_averages(store) == []
    assert time.monotonic() - began < 1800


#: The sizes of a tiny training of x and p on the card, its validation set's recordings more than an element is wide.
_TINY_TWO = dict(pass_rows=64, validation_rows=64, max_passes=2, batch_frames=2 ** 17, call_frames=2 ** 19)


@pytest.fixture(scope="module")
def trained_two(cfg, tmp_path_factory):
    """A tiny training on the card of the development experiment of x and p cut to recordings of 1 to 2 s, its prior, a
    design of a spontaneous recording and a tone of 1 s, and an observation simulated at it of x alone (``alone``) and
    one of x and p (``both``). In a store of their own."""
    store = ArtifactStore(tmp_path_factory.mktemp("set-rounds-trained-two"))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    experiment = read_experiment(config.experiments_folder(_NAME) / "development-two.json")
    experiment = replace(experiment, recordings=tuple(replace(one, length=1.0) for one in experiment.recordings),
                         family=replace(experiment.family, length=Box(1.0, 2.0, "log")))
    parent = set_training.train_sets(cfg, prior, experiment, seed=11, store=store, **_TINY_TWO)
    card = _config("cuda")
    loaded = set_records.load_set_posterior(store, card, parent.id)
    design = _design(experiment, (None, 1.0), ("tone", 1.0))
    observation = {which: _simulated_observation(card, store, loaded, prior, design, seed=5, variables=variables)[0]
                   for which, variables in _RECORDS.items()}
    return SimpleNamespace(store=store, prior=prior, experiment=experiment, parent=parent, card=card, design=design,
                           observation=observation)


def _finite_state(posterior) -> None:
    """Every number the networks and the coordinates of ``posterior`` hold is finite, but the range its training read of
    a number it read in no recording, which holds none."""
    for module in (posterior.encoder, posterior.estimator):
        for name, value in module.state_dict().items():
            assert name in ("seen_lo", "seen_hi") or bool(torch.isfinite(value).all()), name
    assert bool(torch.isfinite(posterior.theta_mean).all()) and bool(torch.isfinite(posterior.theta_std).all())


@pytest.mark.gpu
@pytest.mark.parametrize("which", list(_RECORDS))
def test_a_tiny_round_of_two_variables_runs_on_the_card(cfg, trained_two, monkeypatch, tmp_path, which):
    """A round of two passes of the tiny posterior of x and p, around an observation of x alone, where every row hides
    p, and around one of both: every row it simulates, a pass's and the validation's, is at the observation's design
    with exactly its variables kept; its losses, its networks, its scaling and its element spread are finite, the spread
    fitted, and with p hidden the scaling holds each number of p, and of x and p together, at 0 and the training's range
    of it holds nothing. The narrowed posterior is read back and read on the observation's own recordings, each one's
    in-distribution reading finite and of the variables recorded alone; and its checks run at its round's design with
    its round's variables: the calibration, the predictive check at the design and on the observation, the step check,
    the use of the input, which names no part of a variable the round hid, the pass rule, whose one design holds one
    subset, the identifiability report, which reads that subset and makes no claim, and the local map."""
    held, variables = trained_two, _RECORDS[which]
    store, card, observation = held.store, held.card, held.observation[which]
    kept = [name in variables for name in ("x", "p")]
    hidden = not all(kept)
    rows, simulate = [], set_simulation.SetSimulator.simulate

    def recorded(self, nd, rescale, designs, **kwargs):
        rows.append((designs.kept.tolist(), designs.frames.tolist()))
        return simulate(self, nd, rescale, designs, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(set_simulation.SetSimulator, "simulate", recorded)
        made = set_rounds.round_sets(cfg, held.parent, held.prior, observation, seed=12, store=store, **_TINY_TWO)
    assert rows and all(one == [kept] * len(one) and frames == [[1000, 1000]] * len(frames) for one, frames in rows)
    assert made.region.variables == variables and made.manifest.body["truncation"]["variables"] == list(variables)
    training = made.manifest.body["training"]
    assert training["passes"] == 2
    json.dumps(training, allow_nan=False)
    narrowed = set_records.load_set_posterior(store, card, made.id, accept=Accept(truncated=True))
    assert narrowed.region.digest() == made.region.digest()
    _finite_state(narrowed)
    spread = narrowed.spread
    assert spread is not None and math.isfinite(spread.distance_threshold) and math.isfinite(spread.excursion_threshold)
    assert bool(torch.isfinite(spread.precision).all())
    named = [entry[2] for entry in set_inference._inputs_named(narrowed)]
    of_p = [at for at, variable in enumerate(named) if variable is not None and "p" in variable.split("-")]
    assert of_p
    encoder = narrowed.encoder
    empty = (encoder.seen_lo > encoder.seen_hi).cpu()
    if hidden:
        for part, value in (("lo", 0.0), ("hi", 0.0), ("mean", 0.0), ("std", 1.0)):
            read = getattr(encoder.scaling, part)[of_p]
            flags = getattr(encoder.scaling, "hi")[of_p] == 1.0          # a flag is held as it is
            assert bool((read[~flags] == value).all()), part
        assert bool(empty[of_p].any()) and not bool(empty[[at for at in range(len(named)) if at not in of_p]].all())

    given = []
    for number, one in enumerate(observation.recordings, start=1):
        path = tmp_path / f"recording-{number}.npy"
        np.save(path, one.trace.numpy())
        given.append(GivenRecording(str(path), None if one.condition is None else one.condition.name,
                                    one.frame_interval))
    inference = set_inference.infer_sets(card, narrowed, held.design, given, variables=variables, n_samples=16,
                                         store=store)
    assert inference.results["accepted"] == ["truncated"]
    readings = inference.results["recordings"]
    assert len(readings) == 2
    for reading in readings:
        assert math.isfinite(reading["distance"]) and math.isfinite(reading["excursion"]), reading
        assert all(set(past["variable"].split("-")) <= set(variables) for past in reading["past_range"]), reading

    small = dict(observations=8, seed=3, store=store)
    calibrated = set_calibration.calibrate_sets(card, narrowed, held.design, n_samples=50, **small)
    at_design = set_predictive.predictive_check_sets(card, narrowed, design=held.design, observations=2, seed=3,
                                                     store=store)
    at_observation = set_predictive.predictive_check_sets(card, narrowed, observation=observation, seed=3, store=store)
    stepped = set_checks.step_check_sets(card, narrowed, held.design, **small)
    for checked in (calibrated, at_design, at_observation, stepped):
        assert checked.manifest.config["variables"] == list(variables), checked.manifest.config
    used = set_checks.input_use_sets(card, narrowed, rows=64, seed=3, store=store)
    parts = [entry["part"] for entry in used.results["parts"]]
    whole = [part for part in narrowed.encoder.parts if part.startswith("variable:")]
    assert [part for part in parts if part.startswith("variable:")] == [f"variable:{name}" for name in variables]
    assert whole == ["variable:x", "variable:p"]
    assert any("x-p" in part for part in parts) is (not hidden), parts
    assert all(math.isfinite(entry["rise"]) for entry in used.results["parts"]), used.results["parts"]
    rule = set_pass_rule.pass_rule_sets(card, narrowed, n_samples=50, predictive_observations=2, **small)
    (entry,) = rule.results["designs"]
    assert (entry["name"], entry["variables"]) == ("round", list(variables))
    assert [one["variables"] for one in entry["subsets"]] == [list(variables)]
    report = set_report.report_sets(card, narrowed, threshold=0.9, n_samples=50, **small)
    (design,) = report.results["designs"]
    assert [one["variables"] for one in design["subsets"] if one["readable"]] == [list(variables)]
    assert report.results["claims"] == []
    mapped = local_map.map_sets(card, narrowed, held.design, cells=(), prior_draws=1, replicates=8, seed=3, store=store)
    assert mapped.results["variables"] == list(variables) and len(mapped.results["points"]) == 1
    json.dumps([one.results for one in (inference, calibrated, at_design, at_observation, stepped, used, rule, report,
                                        mapped)], allow_nan=False)


@pytest.mark.gpu
def test_a_round_of_x_alone_of_an_average_of_two_variables_resumed_on_the_card(cfg, trained_two, monkeypatch):
    """The tiny posterior of x and p averaged with a second training, and a round of the average around the observation
    of x alone, two passes a member, stopped like a Ctrl-C right after its second training saves its first pass: the
    first finished and the second kept, both in the one region, which names x. Resumed from the kept training, the round
    draws no region, simulates every row with p hidden, and averages the two into a narrowed average of the same region,
    which reads recordings of x alone and refuses recordings of both."""
    held = trained_two
    store, card, observation = held.store, held.card, held.observation["alone"]
    second = set_training.train_sets(cfg, held.prior, held.experiment, seed=21, store=store, **_TINY_TWO)
    average = set_average.average_sets(cfg, (held.parent.id, second.id), name="avg_two", store=store)
    save_pass, firsts = set_fit_state.SetFitSession.save_pass, []

    def stop_after_the_seconds_first(self, take):
        save_pass(self, take)
        if self.passes == 1:
            firsts.append(self)
            if len(firsts) == 2:
                raise KeyboardInterrupt

    with monkeypatch.context() as stopping:
        stopping.setattr(set_fit_state.SetFitSession, "save_pass", stop_after_the_seconds_first)
        with pytest.raises(KeyboardInterrupt) as stop:
            set_rounds.round_sets(cfg, average, held.prior, observation, seed=12, name="r_two", store=store,
                                  **_TINY_TWO)
    (kept,) = set_fit_state.kept_set_fits(store)
    first = store.get("posterior", "r_two_1")
    assert stop.value.finished == (first.id,) and stop.value.kept_fit.id == kept.id and kept.can_resume
    region = set_rounds.SetRegion.from_body(kept.region)
    assert region.variables == ("x",) and first.body["truncation"] == region.as_body()
    masks, simulate = [], set_simulation.SetSimulator.simulate

    def recorded(self, nd, rescale, designs, **kwargs):
        masks.extend(designs.kept.tolist())
        return simulate(self, nd, rescale, designs, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(set_rounds, "region_of", _spent)
        patch.setattr(set_simulation.SetSimulator, "simulate", recorded)
        narrowed = set_rounds.round_sets(cfg, average, held.prior, observation, seed=None, resume_fit=kept.id,
                                         store=store, **_TINY_TWO)
    assert masks and all(mask == [True, False] for mask in masks)
    assert narrowed.name == "r_two" and len(narrowed.members) == 2
    assert {member.region.digest() for member in narrowed.members} == {region.digest()} == {narrowed.region.digest()}
    assert set_fit_state.kept_set_fits(store) == []
    loaded = set_records.load_set_posterior(store, card, narrowed.id, accept=Accept(truncated=True))
    assert set_calibration.design_of(card, loaded, held.design).kept.tolist() == [[True, False]]
    with pytest.raises(Refusal) as refused:
        set_calibration.design_of(card, loaded, held.design, variables=("x", "p"))
    _said_of_other_variables(refused, "variables", "x alone", "x and p")
