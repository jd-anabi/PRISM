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
      design; a region they cannot draw from is refused under the posterior, a flag each of their modes takes.
On the card: a tiny training, a simulated observation at its design, and a round of two passes on it; the round's
posterior reads back narrowed, the rows it trained on read back inside the region but for round-off at its edges. And
a round stopped after its first pass is saved, kept, and resumed in its region to its end.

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
from core.artifacts import Accept, ArtifactStore
from core.experiments import Box, Recording, read_experiment
from core.refusals import Refusal
from core.SBI import (design_draws, fit_state, hybrid, reparam, set_calibration, set_checks, set_fit_state,
                      set_inference, set_predictive, set_records, set_rounds, set_simulation, set_training,
                      statistic_sets, truncate)
from core.SBI.set_encoder import flags_of
from core.SBI.set_inference import GivenRecording
from core.tool import build_parser
from core.tool import fields as tool_fields
from tests._fixtures import _prior_artifact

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


def _written(store, cfg, prior, experiment, *, name: str = "", narrowing=None, theta_mean=None, theta_std=None):
    """A set posterior written as the trainer writes one, its networks fresh; its element spread flags nothing, and nor
    does the range its training read; with ``narrowing``, a narrowed one."""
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
    mean = torch.linspace(-0.5, 0.5, n_params, dtype=torch.float64) if theta_mean is None else theta_mean
    std = torch.linspace(0.5, 2.0, n_params, dtype=torch.float64) if theta_std is None else theta_std
    return set_records.write_set_posterior(
        store, cfg, prior=prior, experiment=experiment, chosen=_GENERIC, learned=True, grid=grid, encoder=encoder,
        estimator=estimator, theta_mean=mean, theta_std=std, spread=spread,
        training={"passes": 1, "stop": "max_passes", "batch_frames": 2 ** 17, "call_frames": 2 ** 19}, name=name,
        narrowing=narrowing)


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


def _kept_fit(cfg, held, store, region):
    """A set training kept in ``store`` after its first pass, as the set trainer keeps one, and its identity: a narrowing
    round's, its rows drawn inside ``region``, or, given None, a training of the family's."""
    identity = set_training.fit_identity(cfg, held.prior, held.parent.experiment, sets=(("generic", None),),
                                         learned=True, seed=3, batch_frames=4096, pass_rows=64, validation_rows=32,
                                         max_passes=2, **({} if region is None else {"region": region}))
    session = set_fit_state.SetFitSession(
        store, identity={**{k: v for k, v in identity.items() if k != "settings"}, "kernel": {"sources": []}},
        region=None if region is None else region.as_body(), posterior_name="", note="", cfg=cfg, config={},
        parents={"prior": held.prior.id, **({} if region is None else {"parent_posterior": held.parent.id})},
        fingerprints={})
    session.save_pass(lambda: ({"passes": 1, "summary": {"validation_loss": [1.0]}},
                               {"settings": identity["settings"], "network": "0" * 16, "started": time.time()}))
    session.stopped(KeyboardInterrupt())
    (kept,) = set_fit_state.kept_set_fits(store)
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


# ── on the card ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _simulated_observation(card, store, posterior, prior, design, *, seed: int):
    """One observation simulated at ``design`` from a truth drawn from the prior, its recordings put back in the
    channel's units, written as a simulated observation; and its truth."""
    designs = set_calibration.design_of(card, posterior, design)
    loaded = set_records.load_training_prior(store, card, prior.id)
    simulated = set_calibration.simulated_observations(card, posterior, loaded, designs, count=1, name="observation",
                                                       seed=seed, device="cuda")
    traces = {}
    for group in simulated.batch.groups:
        raw = group.traces.double() * torch.exp(group.log_scale.double())[:, None] + group.offset.double()[:, None]
        for slot, trace in zip(group.slot.tolist(), raw):
            traces[slot] = trace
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
                                              truth=truth)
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
