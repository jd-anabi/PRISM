"""Inference from sets of recordings (core/SBI/set_inference.py): bench recordings read with a set posterior (core/SBI/
set_records.py), each checked before anything runs, reduced as the set simulation call reduces a training's recordings,
and the posterior drawn from; the observation and the inference written as records.

WHAT THESE LOCK DOWN.
On the processor, for the typed 3D model on its master box and a set posterior of its development family cut to
recordings of 1 to 2 s, its networks fresh:
    * a recording's tones are read in cycles per unit of the cell's time: a tone of 31.64 Hz at frames of 1 ms reads as
      present, and left in hertz it would not;
    * a recording's drive is its condition's at each of the family's entry points over the entry point's reference
      amplitude, at the recording's own frame times, and a spontaneous recording's is 0;
    * an observation's recordings are reduced as a group of their own, one group a length, the longest first, a
      recording a slot of one row, each at its own frame interval, and a recording's numbers are the ones it reduces
      to alone;
    * a recording of a length between the lengths a training draws is read;
    * the observation's record holds each recording's file, its hash, its condition with its components and their
      settings, its channel, its frame interval and its length, the recordings themselves and a digest over them in
      their order; the inference's record holds the samples and each recording's in-distribution reading, and the
      command line's list and show read both;
    * a recording flagged by any of the three parts, its element's distance, its numbers' excursion past the scaling's
      range, or a number past the range the training read by any amount (the least a float32 can lie past it), is
      warned about by its number and its file, the number past the range named with its value and the range, and the
      inference still runs and writes its records, the posterior's range as it was; a warning names five numbers past
      the range at most and counts the rest, which the results name; a number whose range the training never read is
      named so; a number whose flag is down is never read against the range; one whose element lies past the distance
      threshold alone is warned about by its distance; a recording that is not finite reads as nothing, and the next
      keeps its own reading; a posterior that holds no element spread checks the range alone, says so once, and
      records that the spread was not read;
    * each check of a recording refuses before anything is reduced, naming the recording and the setting at fault, and
      nothing is written; an experiment that records otherwise than the posterior's is refused the same way; so are the
      counts a set is held to at their fewest, a condition from a family that draws spontaneous recordings alone, and
      a condition of more components than the family draws;
    * the frame interval given for the recordings that give none of their own is theirs, a recording's own kept, and
      it is refused under its own key;
    * a recording that reduces to numbers that are not all finite is refused once reduced, and nothing is written;
    * the copy of the results to read is written by the atomic writer, and a stop between the observation's record and
      the inference's leaves the observation;
    * the observation is written under the name given for it, unnamed when none is, and a name of it that is taken or
      no name is refused under the observation's name before any recording is read;
    * the records of a set posterior trained for an experiment of other frames than the configuration handed, and of an
      observation and an inference made with it, hold that experiment's frame interval;
    * an observation of sets reads back with its recordings, each with its condition, its frame interval, its frames,
      its length and its file, and one whose file of recordings no longer gives its digest or of another model is
      refused under the observation, one of another mode in the one sentence of a record an earlier PRISM made; so is one whose file of recordings is garbage, cut short or of another shape, or whose record
      lacks a part or holds one of another shape, and nothing else escapes the loader;
    * recordings of one variable read, bit for bit, as they did before an observation could hold several: their digest,
      their batch, their tags and their representation equal a literal taken then;
    * a posterior of two variables, x kept in every design and p in half, reads recordings of x alone with p hidden
      (its trace, its offset, its log scale and its numbers 0, its presence flag 0) and x's numbers its own; a file of
      several variables is a .npy of (frames, variables) or a .csv's last columns, in the experiment's order, and one
      of another count of columns is refused naming the recording and both counts; the run's line of each .csv, and the
      observation's record, say how many columns it holds and which were read, and a record made before reads the same;
      an empty .csv is said to be empty, and one whose first line is no numbers that a header line begins with #; a
      subset the training never drew
      is refused naming the variable it leaves out that was kept in every design, and a variable the posterior was not
      trained on naming it; the observation's record holds the experiment's channels and the variables it records, and
      a record written before, of one channel, loads as recording it; a number past the range is named with its
      variable; the writer of an observation refuses recordings whose columns are not its variables before anything
      is written.
On the card: a posterior a tiny training wrote is read back on the card and draws samples from two recordings, every one
inside the box; and a cell simulated at a design for a posterior of two variables is recorded and read for the
variables named, or for both when none is.

Everything is written to the suites' temp store; the models are registered from their files and taken out again.
"""
import functools
import hashlib
import json
import logging
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import cli, config, experiments, registry, rng
from core.artifacts import ArtifactStore
from core.experiments import SETTINGS, Box, ComponentSpec, Condition, read_experiment
from core.Helpers import file_manager, units
from core.refusals import Refusal
from core.SBI import design_draws, hybrid, set_inference, set_records, set_simulation, set_training, statistic_sets
from core.SBI.set_encoder import flags_of
from core.SBI.set_inference import GivenRecording
from tests._fixtures import _prior_artifact

_NAME = "HAIRBUNDLEGATINGSPRING3D"
_CPU = torch.device("cpu")
_GENERIC = (statistic_sets.choose("generic"),)
_TONE = 31.64           # the development experiment's tone, in hertz
_INTERVAL = 0.001       # its frame interval, in seconds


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


@pytest.fixture(scope="module")
def held(cfg, tmp_path_factory):
    """A set posterior of the development family cut to recordings of 1 to 2 s, reading the generic set and the
    learned part, its networks fresh, written with its prior in a store of its own; its element spread flags nothing,
    and nor does the range its training read, from -1e30 to 1e30."""
    store = ArtifactStore(tmp_path_factory.mktemp("set-inference"))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    experiment = _experiment()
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
        training={"passes": 1, "stop": "max_passes"}, name="held")
    return SimpleNamespace(store=store, posterior=posterior, experiment=experiment)


def _recording(folder: Path, name: str, frames: int, *, tone: bool = False, interval: float = _INTERVAL,
               scale: float = 1.0, seed: int = 0) -> Path:
    """A recording of ``frames`` frames ``interval`` seconds apart, written as ``name``.npy: a level of 3 nm, white
    noise of 0.5 nm and, with ``tone``, a sinusoid of 2 nm at the experiment's tone, all times ``scale``."""
    t = np.arange(frames) * interval
    trace = 3.0 + np.random.default_rng(seed).normal(0.0, 0.5, frames)
    if tone:
        trace = trace + 2.0 * np.sin(2 * np.pi * _TONE * t)
    path = folder / f"{name}.npy"
    np.save(path, scale * trace)
    return path


def _reduced(cfg, posterior, experiment, given):
    """The recordings ``given`` checked and reduced as an inference reduces them: their batch and its tags."""
    observed = set_inference.checked(cfg, posterior, experiment, given)
    return set_inference.observed_batch(cfg, posterior, experiment, observed)


def _statistics(posterior):
    return functools.partial(statistic_sets.compute, posterior.sets)


# ── how a recording is read ──────────────────────────────────────────────────────────────────────────────────────────
def test_a_tone_is_read_in_cycles_per_unit_of_the_cells_time(cfg, held, tmp_path):
    """A tone of 31.64 Hz at frames of 1 ms is 0.03164 cycles a millisecond, the cell's time unit: the generic set reads
    it at its fundamental. Its frequency left in hertz, 31.64 cycles a millisecond, lies past the sampling limit and
    reads as absent."""
    path = _recording(tmp_path, "tone", 1500, tone=True)
    batch, _tags = _reduced(cfg, held.posterior, held.experiment, [GivenRecording(str(path), "tone", _INTERVAL)])
    (group,) = batch.groups
    present = [name for one in held.posterior.sets for name in one.names].index("tone1_present_1f")
    assert float(group.statistics[0, present]) == 1.0
    in_hertz = torch.tensor([[[_TONE, 0.0], [math.nan, math.nan]]], dtype=torch.float64)
    trace = torch.from_numpy(np.load(path)).to(torch.float32)[None, None]
    left = set_simulation.reduce_group(trace, group.drive, in_hertz, kept=group.kept,
                                       rows=torch.zeros(1, dtype=torch.int64), slots=torch.zeros(1, dtype=torch.int64),
                                       frame_interval=1.0, statistics=_statistics(held.posterior))
    assert float(left.statistics[0, present]) == 0.0


def test_a_recordings_drive_is_its_conditions_at_its_own_frame_times(cfg, held, tmp_path):
    """The drive a recording is read with is its condition's at each of the family's entry points over the entry
    point's reference amplitude, the largest the family draws (6 pN, for a tone of 2 pN), at the recording's own frame
    times: a tone recorded at frames of 1.005 ms is read with its drive at them, not at the experiment's 1 ms. A
    spontaneous recording's drive is 0."""
    slow = 0.001005
    given = [GivenRecording(str(_recording(tmp_path, "driven", 1500, tone=True, interval=slow)), "tone", slow),
             GivenRecording(str(_recording(tmp_path, "quiet", 1500, seed=1)), None, _INTERVAL)]
    batch, _tags = _reduced(cfg, held.posterior, held.experiment, given)
    (group,) = batch.groups
    assert group.slot.tolist() == [0, 1] and tuple(group.drive.shape) == (2, 1, 1500)
    frames = torch.arange(1500, dtype=torch.float64)
    at_its_own = (2e-12 / 6e-12) * torch.sin(2 * math.pi * _TONE * frames * slow)
    assert torch.allclose(group.drive[0, 0].double(), at_its_own, atol=1e-6, rtol=0)
    at_the_experiments = (2e-12 / 6e-12) * torch.sin(2 * math.pi * _TONE * frames * _INTERVAL)
    assert not torch.allclose(group.drive[0, 0].double(), at_the_experiments, atol=1e-3, rtol=0)
    assert torch.equal(group.drive[1], torch.zeros((1, 1500)))


def test_an_observations_recordings_are_reduced_together_one_group_a_length_each_at_its_own_interval(cfg, held,
                                                                                                    tmp_path):
    """Three recordings, of 1,200, 1,500 and 1,200 frames, the third a tone recorded at frames of 1.005 ms: one row of
    three slots, a group of 1,500 frames and then one of 1,200 holding the first and the third in their order; the
    third's numbers are the ones it reduces to alone at its own frame interval, and not at the experiment's."""
    s_to_cell = units.to_cell(1.0, "s", cfg.units_dict)
    slow = 0.001005
    given = [GivenRecording(str(_recording(tmp_path, "a", 1200, seed=2)), None, _INTERVAL),
             GivenRecording(str(_recording(tmp_path, "b", 1500, seed=3)), None, _INTERVAL),
             GivenRecording(str(_recording(tmp_path, "c", 1200, tone=True, interval=slow, seed=4)), "tone", slow)]
    batch, tags = _reduced(cfg, held.posterior, held.experiment, given)
    assert batch.rows == 1 and tuple(tags.shape[:2]) == (1, 3)
    assert [group.frames for group in batch.groups] == [1500, 1200]
    assert [group.slot.tolist() for group in batch.groups] == [[1], [0, 2]]
    assert [group.row.tolist() for group in batch.groups] == [[0], [0, 0]]
    group = batch.groups[1]
    trace = torch.from_numpy(np.load(given[2].path)).to(torch.float32)[None, None]
    tones = torch.tensor([[[_TONE / s_to_cell, 0.0], [math.nan, math.nan]]], dtype=torch.float64)

    def alone(interval: float):
        return set_simulation.reduce_group(trace, group.drive[1:], tones, kept=group.kept[1:],
                                           rows=torch.zeros(1, dtype=torch.int64),
                                           slots=torch.full((1,), 2, dtype=torch.int64),
                                           frame_interval=interval * s_to_cell, statistics=_statistics(held.posterior))

    assert torch.equal(group.statistics[1:], alone(slow).statistics)
    assert not torch.equal(group.statistics[1:], alone(_INTERVAL).statistics)


def test_an_observation_at_a_length_between_grid_points_reads(cfg, held, store, tmp_path):
    """A training draws its recordings' lengths from a grid of sixteen; a recording of a length between two of them is
    read all the same, and the posterior drawn from."""
    grid = held.posterior.manifest.body["conditioning"]["length_grid"]
    frames = next(n for n in range(grid[0], grid[-1]) if n not in grid)
    path = _recording(tmp_path, "between", frames)
    inference = set_inference.infer_sets(cfg, held.posterior, held.experiment,
                                         [GivenRecording(str(path), None, _INTERVAL)], n_samples=16, store=store)
    samples = torch.load(inference.samples_path, weights_only=False)
    assert tuple(samples.shape) == (16, len(cfg.params_dict) + len(cfg.rescale_params))
    assert bool(torch.isfinite(samples).all())


# ── the records ──────────────────────────────────────────────────────────────────────────────────────────────────────
def test_the_observation_record_holds_each_recordings_file_hash_condition_interval_and_length(
        cfg, held, store, tmp_path, monkeypatch, capsys):
    from core.tool import main
    a = _recording(tmp_path, "a", 1500, seed=6)
    b = _recording(tmp_path, "b", 1800, tone=True, seed=7)
    given = [GivenRecording(str(a), None, _INTERVAL), GivenRecording(str(b), "tone", _INTERVAL)]
    inference = set_inference.infer_sets(cfg, held.posterior, held.experiment, given, n_samples=16, name="bench",
                                         note="two recordings", store=store)
    assert (inference.name, inference.manifest.note) == ("bench", "two recordings")
    parents = inference.manifest.parents
    assert set(parents) == {"posterior", "observation"} and parents["posterior"] == held.posterior.id
    observation = store.get("observation", parents["observation"])
    body = observation.body
    traces = [torch.from_numpy(np.load(path)) for path in (a, b)]
    digest = set_inference.recordings_digest(traces)
    assert (body["mode"], body["n_obs"], body["x_obs_digest"], body["T_obs_cell"], body["forcing_vals"],
            body["chi_obs_freqs"]) == ("sets", 2, digest, None, None, None)
    assert digest != set_inference.recordings_digest(traces[::-1]), "the digest reads the recordings in their order"
    assert observation.fingerprints["x_obs"] == inference.manifest.fingerprints["x_obs"] == digest
    (channel,) = held.experiment.channels
    assert body["conditioning"] == {
        "experiment": held.experiment.name, "frame_interval": _INTERVAL,
        "channels": [{"name": channel.name, "expr": channel.expr, "scale": channel.scale, "offset": channel.offset,
                      "noise": channel.noise}],
        "variables": [channel.name], "width": held.posterior.encoder.width}
    source = body["source"]
    assert (source["kind"], source["experiment"]) == ("experimental", held.experiment.name)
    tone = {"name": "tone", "components": [{"kind": "sin", "entry_point": "F", "sign": 1,
                                            "settings": {"amp": 2e-12, "freq": 31.64, "phase": 0.0, "offset": 0.0}}]}
    assert len(source["recordings"]) == 2
    for kept, path, frames, condition in zip(source["recordings"], (a, b), (1500, 1800), (None, tone)):
        assert kept == {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "condition": condition, "variables": ["x"], "frame_interval": _INTERVAL, "frames": frames,
                        "length": pytest.approx(frames * _INTERVAL)}, kept
    payload = torch.load(store.path("observation", observation.id) / "recordings.pt", weights_only=False)
    assert len(payload["recordings"]) == 2
    for kept, trace in zip(payload["recordings"], traces):
        assert kept.dtype == torch.float64 and torch.equal(kept, trace)
    results = inference.results
    assert results["n_samples"] == 16 and results["in_distribution_checked"] is True
    readings = results["recordings"]
    assert [(r["recording"], r["path"], r["condition"], r["outside"]) for r in readings] == [
        (1, str(a), None, False), (2, str(b), "tone", False)]
    assert [entry["name"] for entry in results["posterior_summary"]] == (list(cfg.params_dict)
                                                                         + list(cfg.rescale_params))
    samples = torch.load(inference.samples_path, weights_only=False)
    assert tuple(samples.shape) == (16, len(cfg.params_dict) + len(cfg.rescale_params))
    assert inference.manifest.config["n_samples"] == 16
    # The command line's list and show read both, the observation's mode column reading sets.
    monkeypatch.setenv("PRISM_ARTIFACTS", str(store.root))
    capsys.readouterr()
    assert main(["artifacts", "list", "observation"]) == 0
    listed = capsys.readouterr().out
    rows = [line.split() for line in listed.splitlines() if observation.id in line]
    assert len(rows) == 1 and "sets" in rows[0], listed
    assert main(["artifacts", "show", "inference", inference.id]) == 0
    assert inference.id in capsys.readouterr().out


def test_the_records_of_an_experiment_of_other_frames_hold_its_interval(cfg, held, store, tmp_path):
    """A set posterior of an experiment of a frame every 10 ms, written under a configuration of 1 ms, and the
    observation and the inference made with it, each record its configuration at 10 ms, as its manifest is read back from
    the disk; the configuration handed stays at 1 ms."""
    parent, experiment = held.posterior, replace(_experiment(10.0, 20.0), frame_interval=0.01)
    assert cfg.dt_exp == 1.0
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    posterior = set_records.write_set_posterior(
        store, cfg, prior=prior, experiment=experiment, chosen=_GENERIC, learned=True,
        grid=design_draws.length_grid(experiment.family.length, experiment.frame_interval), encoder=parent.encoder,
        estimator=parent.estimator, theta_mean=parent.theta_mean, theta_std=parent.theta_std, spread=parent.spread,
        training={"passes": 1, "stop": "max_passes"}, name="ten")
    path = _recording(tmp_path, "slow", 1500, interval=0.01)
    inference = set_inference.infer_sets(cfg, posterior, experiment, [GivenRecording(str(path), None, 0.01)],
                                         n_samples=4, store=store)
    for kind, ident in (("posterior", posterior.id), ("observation", inference.manifest.parents["observation"]),
                        ("inference", inference.id)):
        block = json.loads((store.path(kind, ident) / "manifest.json").read_text(encoding="utf-8"))["config"]
        assert (block["dt_exp"], block["dt_nd_min"], block["steady_idx"]) == (10.0, 0.25, 400), kind
    assert cfg.dt_exp == 1.0


def test_a_set_observation_loads_and_its_digest_is_checked(cfg, held, store, tmp_path):
    """An observation of sets reads back with its experiment's name and frame interval, its channel, and each recording
    in its order with its frames, its condition rebuilt from its record, its frame interval, its length and its file.
    A frame of its file of recordings changed is refused under the observation by the digest; so are an observation of
    another model and one of another mode, and a reference to no observation."""
    slow = 0.001005
    a = _recording(tmp_path, "a", 1500, seed=6)
    b = _recording(tmp_path, "b", 1800, tone=True, interval=slow, seed=7)
    given = [GivenRecording(str(a), None, _INTERVAL), GivenRecording(str(b), "tone", slow)]
    inference = set_inference.infer_sets(cfg, held.posterior, held.experiment, given, n_samples=4, store=store)
    ref = inference.manifest.parents["observation"]
    observation = set_inference.load_set_observation(store, cfg, ref)
    assert isinstance(observation, set_inference.LoadedSetObservation)
    assert (observation.kind, observation.id, observation.path) == ("observation", ref, store.path("observation", ref))
    assert (observation.experiment, observation.frame_interval) == (held.experiment.name, _INTERVAL)
    assert observation.channel == held.experiment.channels[0]
    assert (observation.channels, observation.variables) == (held.experiment.channels, ("x",))
    traces = [torch.from_numpy(np.load(path)) for path in (a, b)]
    assert observation.digest == set_inference.recordings_digest(traces)
    (tone,) = (condition for condition in held.experiment.conditions if condition.name == "tone")
    assert len(observation.recordings) == 2
    for one, path, trace, interval, condition in zip(observation.recordings, (a, b), traces, (_INTERVAL, slow),
                                                     (None, tone)):
        assert one.trace.dtype == torch.float64 and torch.equal(one.trace, trace)
        assert one.condition == condition
        assert (one.frame_interval, one.frames, one.path) == (interval, trace.numel(), str(path.resolve()))
        assert one.length == pytest.approx(trace.numel() * interval)
        assert one.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    for component in observation.recordings[1].condition.components:
        assert tuple(component.settings) == SETTINGS[component.kind], "the settings in the order the kind lists them"

    with pytest.raises(Refusal) as refused:
        set_inference.load_set_observation(store, SimpleNamespace(model="ANOTHER"), ref)
    assert refused.value.field == "observation" and "ANOTHER" in str(refused.value), str(refused.value)
    with pytest.raises(Refusal) as refused:
        set_inference.load_set_observation(store, cfg, "no such observation")
    assert refused.value.field == "observation", str(refused.value)

    # one of another mode, otherwise the same
    kept = store.get("observation", ref)
    with store.create("observation", cfg) as w:
        file_manager.atomic_torch_save({"recordings": traces}, w.payload(set_inference.RECORDINGS_FILE))
        w.body = {**kept.body, "mode": "spont"}
    with pytest.raises(Refusal) as refused:
        set_inference.load_set_observation(store, cfg, w.id)
    assert (str(refused.value), refused.value.field) == (
        f"The observation '{w.id}' was made by an earlier PRISM, which this one cannot read.", "observation")

    # a frame changed in the file of recordings, the file written whole again
    file = store.path("observation", ref) / set_inference.RECORDINGS_FILE
    payload = torch.load(file, weights_only=True)
    payload["recordings"][1][100] += 1e-9
    torch.save(payload, file)
    with pytest.raises(Refusal) as refused:
        set_inference.load_set_observation(store, cfg, ref)
    assert refused.value.field == "observation" and "digest" in str(refused.value), str(refused.value)


def _without(body: dict, key: str) -> dict:
    return {name: value for name, value in body.items() if name != key}


@pytest.mark.parametrize("raw, payload, body, said", [
    (b"this is not a file of recordings\n" * 8, None, None, "file of recordings"),
    (b"\x80\x02.", None, None, "file of recordings"),
    ("half", None, None, "file of recordings"),
    (None, [1, 2], None, "file of recordings"),
    (None, {"recordings": [1, 2]}, None, "file of recordings"),
    (None, {"recordings": torch.tensor(3.0)}, None, "file of recordings"),
    (None, {"traces": "kept"}, None, "file of recordings"),
    (None, None, lambda body: {**body, "conditioning": _without(body["conditioning"], "channels")},
     "lacks 'channels'"),
    (None, None, lambda body: {**body, "conditioning": {**body["conditioning"], "variables": ["p"]}},
     "variables ['p']"),
    (None, None, lambda body: {**body, "source": None}, "record that cannot be read"),
], ids=["garbage", "a-pickle-of-nothing", "truncated", "foreign-list", "foreign-numbers", "foreign-one-number",
        "missing-key-in-the-file", "missing-key-in-the-record", "variables-not-among-its-channels",
        "a-record-of-another-shape"])
def test_an_observation_whose_file_or_record_cannot_be_read_is_refused_under_the_observation(cfg, held, store,
                                                                                              tmp_path, raw, payload,
                                                                                              body, said):
    """An observation of sets whose file of recordings is garbage, a pickle of nothing, cut short, a file of another
    shape or one that lacks its recordings, or whose record lacks a part it reads or holds one of another shape, is
    refused under the observation, naming it; nothing else escapes the loader."""
    inference = set_inference.infer_sets(cfg, held.posterior, held.experiment,
                                         [GivenRecording(_ok(tmp_path, "a"), None, _INTERVAL)], n_samples=4,
                                         store=store)
    ref = inference.manifest.parents["observation"]
    kept = store.get("observation", ref)
    whole = (store.path("observation", ref) / set_inference.RECORDINGS_FILE).read_bytes()
    with store.create("observation", cfg) as w:
        file = w.payload(set_inference.RECORDINGS_FILE)
        if raw == "half":
            file.write_bytes(whole[:len(whole) // 2])
        elif raw is not None:
            file.write_bytes(raw)
        elif payload is not None:
            torch.save(payload, file)
        else:
            file.write_bytes(whole)
        w.body = dict(kept.body) if body is None else body(dict(kept.body))
    with pytest.raises(Refusal) as refused:
        set_inference.load_set_observation(store, cfg, w.id)
    message = str(refused.value)
    assert refused.value.field == "observation", (refused.value.field, message)
    assert f"Observation '{w.id}'" in message and said in message, message
    assert "weights_only" not in message and not message.endswith(": ."), message


# ── in distribution ──────────────────────────────────────────────────────────────────────────────────────────────────
def _inputs_of(batch) -> torch.Tensor:
    """The first recording of ``batch``'s one group: its numbers, then its offset and its log scale, as reduced."""
    (group,) = batch.groups
    return torch.cat([group.statistics, group.offset, group.log_scale], dim=1)[0]


_NAMES = list(_GENERIC[0].names) + ["offset", "log_scale"]


def test_a_number_past_the_range_by_any_amount_is_named(cfg, held, store, tmp_path, caplog):
    """The range the posterior's training read set to a recording's own inputs: the recording lies inside it, its ends
    included. One number's upper end then set to the largest float32 below the recording's value, the least amount it
    can lie past: the recording is flagged by that number alone, its name, its set, its value and the range in its
    reading and in the warning. A number whose flag is down
    for the recording, a spontaneous recording's gain at its tone, is never read: its range, set to leave out the
    recording's 0, flags nothing."""
    posterior = set_records.load_set_posterior(held.store, cfg, held.posterior.id)
    path = _ok(tmp_path, "a")
    given = [GivenRecording(path, None, _INTERVAL)]
    batch, tags = _reduced(cfg, posterior, held.experiment, given)
    read = _inputs_of(batch)
    gain = _NAMES.index("tone1_gain_1f")
    assert float(read[_NAMES.index("tone1_present_1f")]) == 0.0 and float(read[gain]) == 0.0
    encoder = posterior.encoder
    encoder.seen_lo.copy_(read)
    encoder.seen_hi.copy_(read)
    encoder.seen_lo[gain] = encoder.seen_hi[gain] = 5.0
    (inside,) = set_inference.in_distribution(posterior, batch, tags)
    assert (inside.finite, inside.past_range, inside.outside) == (True, (), False), inside
    flags = flags_of(_GENERIC)
    place = next(place for place, flag in enumerate(flags) if flag < 0 and 0.01 < abs(float(read[place])) < 100.0)
    value = float(read[place])
    below = torch.nextafter(torch.tensor(value, dtype=torch.float32), torch.tensor(-math.inf, dtype=torch.float32))
    encoder.seen_hi[place] = below
    hi = float(encoder.seen_hi[place])
    assert hi < value and float(torch.nextafter(below, torch.tensor(math.inf))) == value, (value, hi)
    (past,) = set_inference.in_distribution(posterior, batch, tags)
    assert past.outside is True
    assert past.past_range == (set_inference.PastRange(name=_NAMES[place], set="generic", value=value, lo=value,
                                                       hi=hi),)
    caplog.set_level(logging.INFO, logger="core")
    inference = set_inference.infer_sets(cfg, posterior, held.experiment, given, n_samples=8, store=store)
    (reading,) = inference.results["recordings"]
    assert reading["outside"] is True
    assert reading["past_range"] == [{"name": _NAMES[place], "set": "generic", "value": value, "lo": value, "hi": hi}]
    warned = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warned) == 1 and "Recording 1" in warned[0] and path in warned[0], warned
    assert _NAMES[place] in warned[0] and f"{value:.9g}" in warned[0] and f"{hi:.9g}" in warned[0], warned
    assert "tone1_gain_1f" not in warned[0], warned


@pytest.mark.parametrize("part", ["distance", "excursion", "range"])
def test_the_warning_is_never_a_stop(cfg, held, store, tmp_path, caplog, part):
    """A recording flagged by each part alone, its element's squared distance, its numbers' excursion past the
    scaling's range or a number past the range the training read: it is warned about by its number and its file, the
    inference runs and writes both its records, and the reading says the recording lies outside by that part alone. The
    inference leaves the posterior's range as it was, bit for bit."""
    posterior = set_records.load_set_posterior(held.store, cfg, held.posterior.id)
    path = _ok(tmp_path, "a")
    given = [GivenRecording(path, None, _INTERVAL)]
    read = _inputs_of(_reduced(cfg, posterior, held.experiment, given)[0])
    encoder = posterior.encoder
    if part == "distance":
        posterior.spread = replace(posterior.spread, distance_threshold=0.0)
    elif part == "excursion":
        with torch.no_grad():
            encoder.lo.copy_(read - 1.0)
            encoder.hi.copy_(read - 0.5)
            encoder.mean.copy_(read)
            encoder.std.fill_(1.0)
        posterior.spread = replace(posterior.spread, scaling=encoder.scaling, excursion_threshold=0.25)
    else:
        encoder.seen_hi[_NAMES.index("offset")] = float(read[_NAMES.index("offset")]) - 1.0
    seen = (encoder.seen_lo.clone(), encoder.seen_hi.clone())
    caplog.set_level(logging.INFO, logger="core")
    inference = set_inference.infer_sets(cfg, posterior, held.experiment, given, n_samples=8, store=store)
    warned = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warned) == 1 and "Recording 1" in warned[0] and path in warned[0], warned
    assert [row.complete for row in store.list("observation")] == [True]
    assert [row.complete for row in store.list("inference")] == [True]
    (reading,) = inference.results["recordings"]
    flagged = {"distance": reading["distance"] > reading["distance_threshold"],
               "excursion": reading["excursion"] > reading["excursion_threshold"],
               "range": bool(reading["past_range"])}
    assert reading["outside"] is True and flagged == {name: name == part for name in flagged}, reading
    assert torch.equal(encoder.seen_lo, seen[0]) and torch.equal(encoder.seen_hi, seen[1])


def test_a_recording_past_the_scalings_range_is_warned_by_its_excursion(cfg, held, store, tmp_path, caplog):
    """The posterior's scaling cut to a unit about the first recording's numbers, offset and log scale, and its spread
    to an excursion of a quarter of that range: a second recording, the first a thousand times over, lies past it, and
    a warning names it by its number and its file; the first is not warned about, and the inference is written."""
    posterior = set_records.load_set_posterior(held.store, cfg, held.posterior.id)
    inside = _recording(tmp_path, "inside", 1500, seed=8)
    past = _recording(tmp_path, "past", 1500, seed=8, scale=1000.0)
    given = [GivenRecording(str(inside), None, _INTERVAL), GivenRecording(str(past), None, _INTERVAL)]
    batch, _tags = _reduced(cfg, posterior, held.experiment, given)
    (group,) = batch.groups
    read = torch.cat([group.statistics, group.offset, group.log_scale], dim=1)[0]
    encoder = posterior.encoder
    with torch.no_grad():
        encoder.lo.copy_(read - 1.0)
        encoder.hi.copy_(read + 1.0)
        encoder.mean.copy_(read)
        encoder.std.fill_(1.0)
    posterior.spread = replace(posterior.spread, scaling=encoder.scaling, excursion_threshold=0.25)
    caplog.set_level(logging.INFO, logger="core")
    inference = set_inference.infer_sets(cfg, posterior, held.experiment, given, n_samples=16, store=store)
    warned = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warned) == 1, warned
    assert "Recording 2" in warned[0] and str(past) in warned[0] and str(inside) not in warned[0], warned
    readings = inference.results["recordings"]
    assert [reading["outside"] for reading in readings] == [False, True]
    assert readings[0]["excursion"] == 0.0 and readings[1]["excursion"] > 0.25
    assert readings[1]["excursion_threshold"] == 0.25
    assert inference.results["in_distribution_checked"] is True


# ── the checks made before anything runs ─────────────────────────────────────────────────────────────────────────────
def _ok(folder: Path, name: str, frames: int = 1500) -> str:
    return str(_recording(folder, name, frames, seed=12))


def _two_columns(folder: Path) -> str:
    path = folder / "two.npy"
    np.save(path, np.ones((1500, 2)))
    return str(path)


def _not_finite(folder: Path) -> str:
    path = folder / "gap.npy"
    trace = np.full(1500, 3.0) + np.random.default_rng(13).normal(0.0, 0.5, 1500)
    trace[700] = np.nan
    np.save(path, trace)
    return str(path)


def _text(folder: Path) -> str:
    path = folder / "trace.txt"
    path.write_text("1\n2\n3\n", encoding="utf-8")
    return str(path)


def _loud(experiment):
    """The experiment with a condition of its own, a tone of 7 pN, louder than the family draws."""
    loud = Condition("loud", (ComponentSpec("sin", "F", {"amp": 7e-12, "freq": 31.64, "phase": 0.0, "offset": 0.0},
                                            1),))
    return replace(experiment, conditions=experiment.conditions + (loud,))


@pytest.mark.parametrize("bad, field, label, said", [
    (lambda f, e: ([GivenRecording(str(f / "absent.npy"), None, _INTERVAL)], e), "recording", "Recording 2",
     "not found"),
    (lambda f, e: ([GivenRecording(_two_columns(f), None, _INTERVAL)], e), "recording_columns", "Recording 2",
     "2 columns"),
    (lambda f, e: ([GivenRecording(_not_finite(f), None, _INTERVAL)], e), "recording", "Recording 2", "not finite"),
    (lambda f, e: ([GivenRecording(_text(f), None, _INTERVAL)], e), "recording", "Recording 2", ".txt"),
    (lambda f, e: ([GivenRecording(_ok(f, "b"), "drum", _INTERVAL)], e), "recording_condition", "Recording 2",
     "'drum'"),
    (lambda f, e: ([GivenRecording(_ok(f, "b"), "loud", _INTERVAL)], _loud(e)), "recording_condition",
     "Recording 2", "amp"),
    (lambda f, e: ([GivenRecording(_ok(f, f"s{k}"), None, _INTERVAL) for k in range(8)], e), "recordings",
     "Recording 9", "at most 8"),
    (lambda f, e: ([GivenRecording(_ok(f, "b", 3), None, _INTERVAL)], e), "recording_length", "Recording 2",
     "4 frames"),
    (lambda f, e: ([GivenRecording(_ok(f, "b", 400), None, _INTERVAL)], e), "recording_length", "Recording 2",
     "513 frames"),
    (lambda f, e: ([GivenRecording(_ok(f, "b", 2500), None, _INTERVAL)], e), "recording_length", "Recording 2",
     "2.5 s"),
    (lambda f, e: ([GivenRecording(_ok(f, "b"), None, None)], e), "recording_interval", "Recording 2",
     "no frame interval"),
    (lambda f, e: ([GivenRecording(_ok(f, "b"), None, 0.00102)], e), "recording_interval", "Recording 2", "1 %"),
], ids=["missing", "two-columns", "not-finite", "text-file", "unknown-condition", "condition-outside-the-family",
        "nine-spontaneous", "three-frames", "too-short-for-the-learned-part", "past-the-box", "no-interval",
        "interval-off"])
def test_each_check_of_a_recording_refuses_before_anything_is_reduced_naming_it(cfg, held, store, tmp_path,
                                                                                monkeypatch, bad, field, label, said):
    def reduced(*_args, **_kwargs):
        raise AssertionError("a recording was reduced")

    monkeypatch.setattr(set_inference, "observed_batch", reduced)
    first = GivenRecording(str(_recording(tmp_path, "first", 1500, seed=11)), None, _INTERVAL)
    rest, experiment = bad(tmp_path, held.experiment)
    with pytest.raises(Refusal) as refused:
        set_inference.infer_sets(cfg, held.posterior, experiment, [first, *rest], n_samples=4, store=store)
    message = str(refused.value)
    assert refused.value.field == field, (refused.value.field, message)
    assert label in message and said in message, message
    assert store.list("observation") == [] and store.list("inference") == []


@pytest.mark.parametrize("edit, said", [
    (lambda e: replace(e, channels=(replace(e.channels[0], expr="x + 0"),)), "channel"),
    (lambda e: replace(e, frame_interval=0.002), "frame interval"),
    (lambda e: replace(e, model="NADROWSKI"), "model"),
], ids=["channel", "frame-interval", "model"])
def test_an_experiment_that_records_otherwise_than_the_posteriors_is_refused(cfg, held, store, tmp_path, monkeypatch,
                                                                            edit, said):
    def reduced(*_args, **_kwargs):
        raise AssertionError("a recording was reduced")

    monkeypatch.setattr(set_inference, "observed_batch", reduced)
    given = [GivenRecording(str(_recording(tmp_path, "a", 1500)), None, _INTERVAL)]
    with pytest.raises(Refusal) as refused:
        set_inference.infer_sets(cfg, held.posterior, edit(held.experiment), given, n_samples=4, store=store)
    assert refused.value.field == "experiment" and said in str(refused.value), str(refused.value)
    assert store.list("observation") == [] and store.list("inference") == []


def test_the_frame_interval_given_for_recordings_that_give_none_is_theirs(cfg, held, tmp_path):
    """The frame interval given beside the recordings is the frame interval of each that gives none of its own; one that
    gives its own keeps it."""
    given = [GivenRecording(_ok(tmp_path, "a"), None, None), GivenRecording(_ok(tmp_path, "b"), None, 0.001005)]
    observed = set_inference.checked(cfg, held.posterior, held.experiment, given, frame_interval=0.000995)
    assert [one.given.frame_interval for one in observed] == [0.000995, 0.001005]


def test_a_recordings_interval_is_judged_against_the_trainings(cfg, held, tmp_path):
    """An experiment may record at frames up to 1 % from the training's, and a recording is held to the training's too, not
    to the experiment's: one 0.9 % from an experiment itself 0.9 % off is 1.8 % from the training's, and is refused, whether
    it gives its interval or is given it with the others, naming the training's. At the experiment's own it is read."""
    slower = replace(held.experiment, frame_interval=1.009 * _INTERVAL)
    far = 1.009 * slower.frame_interval
    path = _ok(tmp_path, "a")
    for given, shared, field in ((far, None, "recording_interval"), (None, far, "frame_interval")):
        with pytest.raises(Refusal) as refused:
            set_inference.checked(cfg, held.posterior, slower, [GivenRecording(path, None, given)],
                                  frame_interval=shared)
        message = str(refused.value)
        assert refused.value.field == field and "1.81 %" in message and "0.001 s" in message, message
    observed, = set_inference.checked(cfg, held.posterior, slower, [GivenRecording(path, None, slower.frame_interval)])
    assert observed.given.frame_interval == slower.frame_interval


@pytest.mark.parametrize("shared, said", [
    (-0.001, "-0.001"), (math.nan, "nan"), (True, "True"), (0.00102, "1 %"),
], ids=["negative", "nan", "a-truth-value", "off"])
def test_a_frame_interval_given_for_recordings_that_give_none_is_refused_under_its_own_key(
        cfg, held, store, tmp_path, monkeypatch, shared, said):
    """The frame interval given for every recording that gives none of its own is checked as a recording's is, and
    refused under its own key, so that the front end names what gave it, before anything is read or reduced."""
    def reduced(*_args, **_kwargs):
        raise AssertionError("a recording was reduced")

    monkeypatch.setattr(set_inference, "observed_batch", reduced)
    given = [GivenRecording(_ok(tmp_path, "a"), None, None)]
    with pytest.raises(Refusal) as refused:
        set_inference.infer_sets(cfg, held.posterior, held.experiment, given, frame_interval=shared, n_samples=4,
                                 store=store)
    message = str(refused.value)
    assert refused.value.field == "frame_interval", (refused.value.field, message)
    assert said in message and "Recording" not in message, message
    assert store.list("observation") == [] and store.list("inference") == []


def _with_family(held, cfg, **edits):
    """The posterior read back afresh, its family's counts ``edits``."""
    posterior = set_records.load_set_posterior(held.store, cfg, held.posterior.id)
    posterior.family = replace(posterior.family, **edits)
    return posterior


def _three_components(experiment):
    """The experiment with a condition of its own of three tones on F, more than the family's two."""
    tone = ComponentSpec("sin", "F", {"amp": 2e-12, "freq": 31.64, "phase": 0.0, "offset": 0.0}, 1)
    return replace(experiment, conditions=experiment.conditions + (Condition("three", (tone, tone, tone)),))


@pytest.mark.parametrize("family, recordings, experiment, field, said", [
    (dict(recordings=(3, 32)), [None], None, "recordings", "are 2, and the family"),
    (dict(spontaneous=(3, 8)), [None], None, "recordings", "hold 2 spontaneous ones"),
    (dict(conditions=(2, 12)), ["tone"], None, "recordings", "are under 1 conditions"),
    (dict(repeats=(2, 6)), ["tone"], None, "recordings", "hold 1 under the condition 'tone'"),
    (dict(conditions=(0, 0)), ["tone"], None, "recording_condition", "spontaneous recordings alone"),
    (dict(), ["three"], _three_components, "recording_condition", "of 3 components"),
], ids=["fewest-recordings", "fewest-spontaneous", "fewest-conditions", "fewest-repeats", "spontaneous-only-family",
        "too-many-components"])
def test_the_counts_and_the_family_a_set_is_held_to_refuse_it_before_anything_is_read(
        cfg, held, store, tmp_path, monkeypatch, family, recordings, experiment, field, said):
    """A set of recordings is held to the family the posterior was trained on: fewer recordings, spontaneous ones,
    conditions or recordings of a condition than it draws in a set, a condition from a family that draws spontaneous
    recordings alone, and a condition of more components than it draws, are each refused, before any recording is
    read."""
    def read_one(*_args, **_kwargs):
        raise AssertionError("a recording was read")

    monkeypatch.setattr(set_inference, "_read_one", read_one)
    posterior = _with_family(held, cfg, **family)
    given = [GivenRecording(str(tmp_path / "first.npy"), None, _INTERVAL)]
    given += [GivenRecording(str(tmp_path / f"r{k}.npy"), name, _INTERVAL) for k, name in enumerate(recordings)]
    chosen = held.experiment if experiment is None else experiment(held.experiment)
    with pytest.raises(Refusal) as refused:
        set_inference.infer_sets(cfg, posterior, chosen, given, n_samples=4, store=store)
    message = str(refused.value)
    assert refused.value.field == field and said in message, (refused.value.field, message)
    assert store.list("observation") == [] and store.list("inference") == []


def test_a_recording_that_reduces_to_numbers_not_all_finite_is_refused_before_anything_is_written(cfg, held, store,
                                                                                                tmp_path):
    """A recording of one value throughout reads, and reduces to numbers that are not all finite: refused under the
    recording, naming it, once reduced and before anything is drawn or written."""
    flat = tmp_path / "flat.npy"
    np.save(flat, np.full(1500, 3.0))
    given = [GivenRecording(_ok(tmp_path, "a"), None, _INTERVAL), GivenRecording(str(flat), None, _INTERVAL)]
    with pytest.raises(Refusal) as refused:
        set_inference.infer_sets(cfg, held.posterior, held.experiment, given, n_samples=4, store=store)
    message = str(refused.value)
    assert refused.value.field == "recording" and "Recording 2" in message and "not all finite" in message, message
    assert store.list("observation") == [] and store.list("inference") == []


def test_a_posterior_with_no_element_spread_checks_the_range_alone_and_says_so(cfg, held, store, tmp_path, caplog):
    """A posterior whose training fitted no element spread draws all the same: one warning says that no recording's
    element is checked, its numbers held to the range the training read alone; each recording's reading holds no
    distance and no excursion, and the record says the element spread was not read."""
    posterior = set_records.load_set_posterior(held.store, cfg, held.posterior.id)
    posterior.spread = None
    caplog.set_level(logging.INFO, logger="core")
    inference = set_inference.infer_sets(cfg, posterior, held.experiment,
                                         [GivenRecording(_ok(tmp_path, "a"), None, _INTERVAL)], n_samples=8,
                                         store=store)
    warned = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warned) == 1 and "holds no element spread" in warned[0], warned
    assert "range" in warned[0], warned
    assert inference.results["in_distribution_checked"] is False
    (reading,) = inference.results["recordings"]
    parts = ("distance", "distance_threshold", "excursion", "excursion_threshold")
    assert [reading[key] for key in parts] == [None] * 4
    assert (reading["past_range"], reading["outside"]) == ([], False), reading
    assert tuple(torch.load(inference.samples_path, weights_only=False).shape)[0] == 8


def test_a_recordings_element_far_from_the_training_ones_is_warned_by_its_distance(cfg, held, store, tmp_path, caplog):
    """The element spread's distance threshold cut to 0, its excursion's left wide: each recording lies outside by its
    element's squared distance alone, and is warned about, by its number and its file, the distance said; the
    inference still runs."""
    posterior = set_records.load_set_posterior(held.store, cfg, held.posterior.id)
    posterior.spread = replace(posterior.spread, distance_threshold=0.0, excursion_threshold=1e30)
    path = _ok(tmp_path, "a")
    caplog.set_level(logging.INFO, logger="core")
    inference = set_inference.infer_sets(cfg, posterior, held.experiment, [GivenRecording(path, None, _INTERVAL)],
                                         n_samples=8, store=store)
    warned = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warned) == 1 and "Recording 1" in warned[0] and path in warned[0], warned
    assert "squared distance" in warned[0] and "(the threshold, their 99.9th percentile, is 0)" in warned[0], warned
    (reading,) = inference.results["recordings"]
    assert reading["outside"] is True and reading["distance"] > 0.0 and reading["excursion"] <= 1e30


def test_a_warning_names_five_numbers_past_the_range_and_counts_the_rest(cfg, held, store, tmp_path, caplog):
    """Every number the range reads set past it, more than five: the warning counts them, names the first five, each
    with its value and the range, and says how many more the inference's results name; the results name every one."""
    posterior = set_records.load_set_posterior(held.store, cfg, held.posterior.id)
    path = _ok(tmp_path, "a")
    given = [GivenRecording(path, None, _INTERVAL)]
    read = _inputs_of(_reduced(cfg, posterior, held.experiment, given)[0])
    encoder = posterior.encoder
    encoder.seen_hi.copy_(read - read.abs() * 0.5 - 1.0)
    encoder.seen_lo.copy_(encoder.seen_hi - 1.0)
    caplog.set_level(logging.INFO, logger="core")
    inference = set_inference.infer_sets(cfg, posterior, held.experiment, given, n_samples=8, store=store)
    (reading,) = inference.results["recordings"]
    past = [set_inference.PastRange(**one) for one in reading["past_range"]]
    n, named = len(past), set_inference._NAMED_PAST
    assert n > named, n
    warned = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warned) == 1 and f"{n} of its numbers lie past the full range" in warned[0], warned
    assert all(set_inference._past_said(one) in warned[0] for one in past[:named]), warned
    assert not any(set_inference._past_said(one) in warned[0] for one in past[named:]), warned
    assert f"; and {n - named} more, each named in the inference's results" in warned[0], warned


def test_a_number_whose_range_the_training_never_read_is_named_so(cfg, held, store, tmp_path, caplog):
    """A number whose range the training never read, its ends as a fresh encoder holds them (+inf and -inf), lies past
    it whatever its value: the results name it with its value and no ends, and the warning says the training never
    read it."""
    posterior = set_records.load_set_posterior(held.store, cfg, held.posterior.id)
    path = _ok(tmp_path, "a")
    given = [GivenRecording(path, None, _INTERVAL)]
    read = _inputs_of(_reduced(cfg, posterior, held.experiment, given)[0])
    place = _NAMES.index("offset")
    posterior.encoder.seen_lo[place] = math.inf
    posterior.encoder.seen_hi[place] = -math.inf
    caplog.set_level(logging.INFO, logger="core")
    inference = set_inference.infer_sets(cfg, posterior, held.experiment, given, n_samples=8, store=store)
    (reading,) = inference.results["recordings"]
    assert reading["past_range"] == [{"name": "offset", "set": None, "value": float(read[place]), "lo": None,
                                      "hi": None}], reading
    warned = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warned) == 1, warned
    assert f"the offset is {float(read[place]):.9g}, which the training never read" in warned[0], warned


def test_a_recording_that_is_not_finite_reads_as_nothing_and_the_next_keeps_its_own_reading(cfg, held, tmp_path):
    """Two recordings read with the element spread, the first then marked not finite, its trace and its numbers made
    NaN: it reads as nothing (no distance, no excursion, no number past the range, not outside), and the second keeps
    the reading it has beside a finite first, its element's distance and excursion its own."""
    posterior = set_records.load_set_posterior(held.store, cfg, held.posterior.id)
    assert posterior.spread is not None
    given = [GivenRecording(str(_recording(tmp_path, "a", 1500, seed=21)), None, _INTERVAL),
             GivenRecording(str(_recording(tmp_path, "b", 1500, seed=22, scale=3.0)), None, _INTERVAL)]
    batch, tags = _reduced(cfg, posterior, held.experiment, given)
    whole = set_inference.in_distribution(posterior, batch, tags)
    assert whole[0].distance != whole[1].distance, whole
    (group,) = batch.groups
    keep = torch.tensor([False, True], device=group.finite.device)
    broken = replace(group, finite=group.finite & keep,
                     traces=torch.where(keep[:, None, None], group.traces, math.nan),
                     statistics=torch.where(keep[:, None], group.statistics, math.nan),
                     offset=torch.where(keep[:, None], group.offset, math.nan),
                     log_scale=torch.where(keep[:, None], group.log_scale, math.nan))
    first, second = set_inference.in_distribution(posterior, replace(batch, groups=(broken,)), tags)
    assert (first.finite, first.distance, first.distance_threshold, first.excursion, first.excursion_threshold,
            first.past_range, first.outside) == (False, None, None, None, None, (), False), first
    assert second == whole[1], (second, whole[1])


def test_the_results_copy_to_read_is_written_by_the_atomic_writer(cfg, held, store, tmp_path, monkeypatch):
    """The inference's ``results.json``, its results' copy to read, is written by the atomic writer, as the store's
    other payloads are, so that a stop cannot leave it torn and hashed as it is; it holds the results the record
    holds."""
    written, atomic = [], file_manager.atomic_write_text

    def recorded(path, text, **kwargs):
        written.append(Path(path).name)
        return atomic(path, text, **kwargs)

    monkeypatch.setattr(file_manager, "atomic_write_text", recorded)
    inference = set_inference.infer_sets(cfg, held.posterior, held.experiment,
                                         [GivenRecording(_ok(tmp_path, "a"), None, _INTERVAL)], n_samples=4,
                                         store=store)
    assert written == ["results.json"]
    assert json.loads((inference.path / "results.json").read_text(encoding="utf-8")) == inference.results


def test_a_stop_between_the_two_records_leaves_the_observation_alone(cfg, held, store, tmp_path, monkeypatch):
    """The observation's record is written whole first, then the inference's: a stop between the two leaves the
    observation, which the store lists, and no inference."""
    create = type(store).create

    def stopping(self, kind, *args, **kwargs):
        if kind == "inference":
            raise KeyboardInterrupt
        return create(self, kind, *args, **kwargs)

    monkeypatch.setattr(type(store), "create", stopping)
    with pytest.raises(KeyboardInterrupt):
        set_inference.infer_sets(cfg, held.posterior, held.experiment,
                                 [GivenRecording(_ok(tmp_path, "a"), None, _INTERVAL)], n_samples=4, store=store)
    assert [row.complete for row in store.list("observation")] == [True]
    assert store.list("inference") == []


def test_the_observation_is_written_under_its_name(cfg, held, store, tmp_path):
    """An inference given the observation's name writes its observation under it, the inference under its own and
    naming the observation as its parent; given none, the observation is unnamed, as it always was; and a writer of
    the observation alone given a name writes it under that name."""
    given = [GivenRecording(_ok(tmp_path, "a"), None, _INTERVAL)]
    inference = set_inference.infer_sets(cfg, held.posterior, held.experiment, given, n_samples=4, name="i1",
                                         observation_name="bench_1", store=store)
    observation = store.get("observation", "bench_1")
    assert inference.manifest.parents["observation"] == observation.id and inference.name == "i1"
    unnamed = set_inference.infer_sets(cfg, held.posterior, held.experiment, given, n_samples=4, store=store)
    assert store.get("observation", unnamed.manifest.parents["observation"]).name == ""
    assert set_inference.load_set_observation(store, cfg, "bench_1").id == observation.id
    observed = set_inference.checked(cfg, held.posterior, held.experiment, given)
    written = set_inference.write_set_observation(store, cfg, held.experiment, observed,
                                                  width=held.posterior.encoder.width, name="bench_2")
    assert store.get("observation", "bench_2").id == written


def test_an_observation_is_written_of_recordings_whose_columns_are_its_variables(cfg, held, two, store, tmp_path):
    """The writer of an observation (``write_set_observation``) refuses recordings whose columns are not the variables
    it records, a ValueError naming the recording before anything is written: a recording of one variable is (frames,)
    and one of several (frames, variables). A recording of x and p written as an observation of x alone, or of an
    experiment of one channel with no variables named, one of x alone written as one of x and p, and one of x alone
    held as a column of one are each refused, and the store holds no observation more; one of x alone written as one
    of x is written."""
    (both,) = set_inference.checked(cfg, two.posterior, two.experiment,
                                    [GivenRecording(str(_both(tmp_path, "a", 1500, seed=51)), None, _INTERVAL)])
    (alone,) = set_inference.checked(cfg, two.posterior, two.experiment,
                                     [GivenRecording(str(_recording(tmp_path, "b", 1500, seed=52)), None, _INTERVAL)],
                                     variables=["x"])
    width = two.posterior.encoder.width
    before = len(store.list("observation"))
    for experiment, observed, variables in ((two.experiment, both, ["x"]), (held.experiment, both, None),
                                             (two.experiment, alone, None),
                                             (two.experiment, replace(alone, trace=alone.trace[:, None]), ["x"])):
        with pytest.raises(ValueError, match="Recording 1"):
            set_inference.write_set_observation(store, cfg, experiment, [observed], width=width, variables=variables)
    assert len(store.list("observation")) == before
    set_inference.write_set_observation(store, cfg, two.experiment, [alone], width=width, variables=["x"])
    assert len(store.list("observation")) == before + 1


def test_a_taken_observation_name_is_refused_before_any_recording_is_read(cfg, held, store, tmp_path, monkeypatch):
    """The observation's name taken by another observation, or one that is no name, is refused under the observation's
    name before any recording is read and before anything is written; the inference's own name taken is refused under
    the name, first."""
    given = [GivenRecording(_ok(tmp_path, "a"), None, _INTERVAL)]
    set_inference.infer_sets(cfg, held.posterior, held.experiment, given, n_samples=4, name="taken",
                             observation_name="bench", store=store)
    before = (len(store.list("observation")), len(store.list("inference")))

    def read(*_args, **_kwargs):
        raise AssertionError("a recording was read")

    monkeypatch.setattr(set_inference, "checked", read)
    for observation_name, name, field, said in (("bench", "", "observation_name", "'bench'"),
                                                ("bad name!", "", "observation_name", "'bad name!'"),
                                                ("bench", "taken", "name", "'taken'")):
        with pytest.raises(Refusal) as refused:
            set_inference.infer_sets(cfg, held.posterior, held.experiment, given, n_samples=4, name=name,
                                     observation_name=observation_name, store=store)
        assert refused.value.field == field and said in str(refused.value), (field, str(refused.value))
    assert (len(store.list("observation")), len(store.list("inference"))) == before


# ── one variable, as before ──────────────────────────────────────────────────────────────────────────────────────────
#: What two recordings of one variable read to before an observation could hold several variables, taken then on the
#: processor with the held posterior: their digest (``recordings_digest``), and one sha256 over every group of their
#: batch (its frames, then each field's name, dtype, count of elements and bytes, in ``GROUP_FIELDS``' order), their
#: tags and their representation (``_read_digest``).
_ONE_VARIABLE_RECORDINGS = "c04308eef024d98a"
_ONE_VARIABLE_READ = "a32269314f7d3eb2e3c2ca45f6abbd73fbc32fdd3d18ced75b79690d42532dda"


def _digested(digest, name: str, value: torch.Tensor) -> None:
    held = value.detach().to("cpu").contiguous()
    data = held.to(torch.uint8) if held.dtype == torch.bool else held
    digest.update(f"{name}|{held.dtype}|{held.numel()}|".encode("utf-8"))
    digest.update(data.numpy().tobytes())


def _read_digest(batch, tags, representation) -> str:
    digest = hashlib.sha256()
    for group in batch.groups:
        digest.update(f"frames|{group.frames}|".encode("utf-8"))
        for name in set_simulation.GROUP_FIELDS:
            _digested(digest, name, getattr(group, name))
    _digested(digest, "tags", tags)
    _digested(digest, "representation", representation)
    return digest.hexdigest()


def test_one_variable_files_read_as_before_bit_for_bit(cfg, held, tmp_path):
    """Two recordings of one variable, a spontaneous one of 1,500 frames and a tone of 1,800, each a .npy of one
    dimension, read with the held posterior of x alone: their digest, every field of every group of their batch, their
    tags and their representation are, bit for bit, what they were before an observation could hold several
    variables."""
    given = [GivenRecording(str(_recording(tmp_path, "quiet", 1500, seed=31)), None, _INTERVAL),
             GivenRecording(str(_recording(tmp_path, "driven", 1800, tone=True, seed=32)), "tone", _INTERVAL)]
    observed = set_inference.checked(cfg, held.posterior, held.experiment, given)
    assert set_inference.recordings_digest([one.trace for one in observed]) == _ONE_VARIABLE_RECORDINGS
    assert set_simulation.GROUP_FIELDS == ("row", "slot", "traces", "drive", "statistics", "offset", "log_scale",
                                           "kept", "finite")
    batch, tags = set_inference.observed_batch(cfg, held.posterior, held.experiment, observed)
    with torch.no_grad():
        representation, _held = held.posterior.encoder(batch, tags)
    assert _read_digest(batch, tags, representation) == _ONE_VARIABLE_READ


# ── several variables ────────────────────────────────────────────────────────────────────────────────────────────────
def _two_experiment(lo: float = 1.0, hi: float = 2.0):
    """The typed 3D model's development experiment of two variables, the position x kept in every design and the open
    probability p in half of them, its family's recordings ``lo`` to ``hi`` seconds long and its own recordings ``lo``
    long."""
    experiment = read_experiment(config.experiments_folder(_NAME) / "development-two.json")
    return replace(experiment, recordings=tuple(replace(recording, length=lo) for recording in experiment.recordings),
                   family=replace(experiment.family, length=Box(lo, hi, "log")))


@pytest.fixture(scope="module")
def two(cfg, tmp_path_factory):
    """A set posterior of the development family of two variables cut to recordings of 1 to 2 s, reading the generic set
    on each variable, the between set on the pair and the learned part, its networks fresh, written with its prior in a
    store of its own; its element spread flags nothing, and nor does the range its training read, from -1e30 to 1e30."""
    store = ArtifactStore(tmp_path_factory.mktemp("set-inference-two"))
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    experiment = _two_experiment()
    chosen = set_training.chosen_sets(None, variables=2)
    columns = set_training.columns_read(experiment, chosen)
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    n_params = len(cfg.params_dict) + len(cfg.rescale_params)
    shape = set_training.encoder_shape(experiment, chosen, learned=True, n_params=n_params)
    with rng.seeded(5, _CPU):
        encoder, estimator = set_records.build_networks(shape, columns.flags, _CPU, sets=columns.parts)
    encoder.seen_lo.fill_(-1e30)
    encoder.seen_hi.fill_(1e30)
    width = shape["element_width"]
    spread = hybrid.Spread(mean=torch.zeros(width, dtype=torch.float64),
                           precision=torch.eye(width, dtype=torch.float64) * 1e-12, distance_threshold=1e30,
                           scaling=encoder.scaling, excursion_threshold=1e30)
    posterior = set_records.write_set_posterior(
        store, cfg, prior=prior, experiment=experiment, chosen=chosen, learned=True, grid=grid, encoder=encoder,
        estimator=estimator, theta_mean=torch.zeros(n_params, dtype=torch.float64),
        theta_std=torch.ones(n_params, dtype=torch.float64), spread=spread,
        training={"passes": 1, "stop": "max_passes"}, name="two")
    return SimpleNamespace(store=store, posterior=posterior, experiment=experiment, columns=columns)


def _both(folder: Path, name: str, frames: int, *, tone: bool = False, seed: int = 0, csv: bool = False) -> Path:
    """A recording of the position and the open probability, ``frames`` frames 1 ms apart: x a level of 3 nm with white
    noise of 0.5 nm and, with ``tone``, a sinusoid of 2 nm at the experiment's tone; p 0.5 with white noise of 0.05.
    Written as ``name``.npy of (frames, 2), x's column first, or with ``csv`` as ``name``.csv of a column of times,
    then x, then p."""
    generator = np.random.default_rng(seed)
    t = np.arange(frames) * _INTERVAL
    x = 3.0 + generator.normal(0.0, 0.5, frames)
    if tone:
        x = x + 2.0 * np.sin(2 * np.pi * _TONE * t)
    p = 0.5 + generator.normal(0.0, 0.05, frames)
    if csv:
        path = folder / f"{name}.csv"
        np.savetxt(path, np.column_stack([t, x, p]), delimiter=",")
    else:
        path = folder / f"{name}.npy"
        np.save(path, np.column_stack([x, p]))
    return path


def test_a_two_variable_posterior_reads_a_position_alone_observation_with_p_hidden(cfg, held, two, store, tmp_path):
    """A posterior of x and p given recordings of x alone, the subset its training drew whenever it left p out: each
    recording a .npy of one dimension, as a recording of one variable is; its design keeps x and hides p, whose trace,
    offset, log scale and numbers, the pair's among them, read 0, and its presence flag 0; x's trace, offset, log scale
    and numbers are the ones x reads as a recording of a posterior of x alone. The inference runs, and its observation
    records x alone among the experiment's two channels."""
    given = [GivenRecording(str(_recording(tmp_path, "quiet", 1500, seed=41)), None, _INTERVAL),
             GivenRecording(str(_recording(tmp_path, "driven", 1500, tone=True, seed=42)), "tone", _INTERVAL)]
    observed = set_inference.checked(cfg, two.posterior, two.experiment, given, variables=["x"])
    assert [tuple(one.trace.shape) for one in observed] == [(1500,), (1500,)]
    batch, _tags = set_inference.observed_batch(cfg, two.posterior, two.experiment, observed, variables=["x"])
    assert batch.designs.kept.tolist() == [[True, False]]
    (group,) = batch.groups
    assert group.kept.tolist() == [[True, False], [True, False]]
    assert bool((group.traces[:, 1] == 0).all())
    assert group.offset[:, 1].tolist() == [0.0, 0.0] and group.log_scale[:, 1].tolist() == [0.0, 0.0]
    names = two.columns.names
    hidden = [place for place, name in enumerate(names) if name.startswith(("p:", "x-p:"))]
    assert hidden and bool((group.statistics[:, hidden] == 0).all())
    assert group.statistics[:, names.index("x:presence")].tolist() == [1.0, 1.0]
    own = [place for place, name in enumerate(names) if name.startswith("x:") and name != "x:presence"]
    alone, _ = set_inference.observed_batch(cfg, held.posterior, held.experiment,
                                            set_inference.checked(cfg, held.posterior, held.experiment, given))
    (one,) = alone.groups
    assert torch.equal(group.statistics[:, own], one.statistics)
    assert torch.equal(group.traces[:, :1], one.traces)
    assert torch.equal(group.offset[:, :1], one.offset) and torch.equal(group.log_scale[:, :1], one.log_scale)
    inference = set_inference.infer_sets(cfg, two.posterior, two.experiment, given, variables=["x"], n_samples=8,
                                         store=store)
    body = store.get("observation", inference.manifest.parents["observation"]).body
    assert body["conditioning"]["variables"] == ["x"]
    assert [channel["name"] for channel in body["conditioning"]["channels"]] == ["x", "p"]
    assert bool(torch.isfinite(torch.load(inference.samples_path, weights_only=False)).all())


def test_a_npy_of_frames_by_variables_is_read_in_the_experiments_order(cfg, two, tmp_path):
    """A .npy of two dimensions, (frames, variables), is a recording of its observation's variables, its columns in the
    experiment's order whatever order they are named in: x's column the position, p's the open probability, each
    reduced off its own column, its offset its column's mean."""
    path = _both(tmp_path, "both", 1500, seed=43)
    held = np.load(path)
    given = [GivenRecording(str(path), None, _INTERVAL)]
    for variables in (None, ["x", "p"], ["p", "x"]):
        (one,) = set_inference.checked(cfg, two.posterior, two.experiment, given, variables=variables)
        assert one.trace.dtype == torch.float64 and torch.equal(one.trace, torch.from_numpy(held)), variables
        assert (one.frames, one.length) == (1500, pytest.approx(1.5)), variables
    batch, _tags = set_inference.observed_batch(cfg, two.posterior, two.experiment, [one], variables=["p", "x"])
    (group,) = batch.groups
    assert group.kept.tolist() == [[True, True]]
    for column in (0, 1):
        assert float(group.offset[0, column]) == pytest.approx(float(held[:, column].mean()), abs=1e-4), column
    assert torch.equal(group.statistics[:, two.columns.names.index("p:presence")], torch.ones(1))


def test_a_csvs_last_columns_are_its_variables(cfg, two, tmp_path):
    """A .csv's last columns are its observation's variables, in the experiment's order, the columns before them (a
    column of times) left out: a file of times, x and p is read as x and p; for an observation of x alone its last
    column alone is read, as a recording of one variable's is."""
    path = _both(tmp_path, "both", 1500, seed=44, csv=True)
    held = np.loadtxt(path, delimiter=",", ndmin=2)
    given = [GivenRecording(str(path), None, _INTERVAL)]
    (one,) = set_inference.checked(cfg, two.posterior, two.experiment, given)
    assert torch.equal(one.trace, torch.from_numpy(np.ascontiguousarray(held[:, 1:])))
    (alone,) = set_inference.checked(cfg, two.posterior, two.experiment, given, variables=["x"])
    assert torch.equal(alone.trace, torch.from_numpy(np.ascontiguousarray(held[:, -1])))


def test_the_columns_a_csv_holds_are_handed_on_beside_its_frames(tmp_path):
    """One reading of a recording's file gives its frames and, for a .csv, how many columns it holds, of which the last
    were read: the same count for however many variables it is read. A .npy, which holds a column a variable and no
    other, gives none."""
    one, pair, table, single = (tmp_path / name for name in ("one.npy", "pair.npy", "table.csv", "single.csv"))
    np.save(one, np.arange(7.0))
    np.save(pair, np.arange(14.0).reshape(7, 2))
    np.savetxt(table, np.arange(15.0).reshape(5, 3), delimiter=",")
    np.savetxt(single, np.arange(5.0), delimiter=",")
    for path, count, read in ((one, 1, (7, None)), (pair, 2, (7, None)), (single, 1, (5, 1)), (table, 1, (5, 3)),
                              (table, 2, (5, 3)), (str(table), 3, (5, 3))):
        assert set_inference.recording_read(path, count) == read, (path, count)


def test_a_recordings_file_is_counted_as_an_inference_reads_it(cfg, held, two, tmp_path):
    """The frames of one recording's file, counted for an observation of as many variables as it is read for, by the
    reading an inference makes: a .npy of one dimension holds one variable, one of two a column a variable, and a .csv
    the variables in its last columns, so that one file of three columns is read for one variable, for two and for
    three. Another count of columns than the variables is refused under the columns, naming the file, its columns and
    the count of the variables, and a file that is not there, or that cannot be read as a trace, under the recording.
    What it counts is what an inference holds of the file, and what it refuses an inference refuses under the same
    key."""
    def frames(path, variables: int) -> int:
        return set_inference.recording_read(path, variables)[0]

    one, pair, table = tmp_path / "one.npy", tmp_path / "pair.npy", tmp_path / "table.csv"
    np.save(one, np.arange(7.0))
    np.save(pair, np.arange(14.0).reshape(7, 2))
    np.savetxt(table, np.arange(15.0).reshape(5, 3), delimiter=",")
    assert (frames(one, 1), frames(str(pair), 2)) == (7, 7)
    assert [frames(table, count) for count in (1, 2, 3)] == [5, 5, 5]
    single, triple = tmp_path / "single.csv", tmp_path / "triple.npy"
    np.savetxt(single, np.arange(5.0), delimiter=",")
    np.save(triple, np.arange(21.0).reshape(7, 3))
    for path, count, columns, variables in ((one, 2, "1 column,", "2 variables"), (pair, 1, "2 columns,", "1 variable"),
                                            (single, 2, "1 column,", "2 variables"),
                                            (triple, 2, "3 columns,", "2 variables")):
        with pytest.raises(Refusal) as refused:
            frames(path, count)
        message = str(refused.value)
        assert refused.value.field == "recording_columns", (path.name, refused.value.field, message)
        assert message.startswith(f"'{path}' holds {columns}") and f"records {variables}:" in message, message
    with pytest.raises(Refusal) as refused:
        frames(tmp_path / "gone.npy", 2)
    assert (refused.value.field, str(refused.value)) == (
        "recording", f"'{tmp_path / 'gone.npy'}' was not found: no file is there.")
    archive, torn = tmp_path / "archive.npy", tmp_path / "torn.npy"
    with open(archive, "wb") as written:
        np.savez(written, x=np.arange(7.0))          # an archive of arrays under a trace's name, which numpy opens
    torn.write_bytes(b"PK\x03\x04 and nothing more")  # the first bytes of an archive that is none
    for path in (archive, torn):
        with pytest.raises(Refusal) as refused:
            frames(path, 1)
        assert refused.value.field == "recording" and "could not be read as one trace" in str(refused.value), path.name
    # an inference's own reading of the same files
    for loaded, path, count in ((held, _recording(tmp_path, "a", 1500, seed=3), 1),
                                (two, _both(tmp_path, "b", 1600, seed=4), 2),
                                (two, _both(tmp_path, "c", 1700, seed=5, csv=True), 2)):
        (read,) = set_inference.checked(cfg, loaded.posterior, loaded.experiment,
                                        [GivenRecording(str(path), None, _INTERVAL)])
        assert frames(path, count) == read.frames == read.trace.shape[0], path.name
    for path in (one, archive):
        with pytest.raises(Refusal) as counted:
            frames(path, 2)
        with pytest.raises(Refusal) as read:
            set_inference.checked(cfg, two.posterior, two.experiment, [GivenRecording(str(path), None, _INTERVAL)])
        assert counted.value.field == read.value.field, (path.name, str(read.value))


def test_the_run_and_the_record_say_which_columns_of_a_csv_were_read(cfg, held, two, store, tmp_path, caplog):
    """A .csv is read by its last columns whatever stands before them, so the run says of each how many columns it holds
    and which were read as which variable, and the observation's record holds the count: for a posterior of one variable
    as for one of several, and from the command line, which runs the same stage. A .npy, which holds the variables'
    columns and no other, is said and recorded as before."""
    table, quiet = _both(tmp_path, "table", 1500, seed=61, csv=True), _recording(tmp_path, "quiet", 1500, seed=62)
    single, pair = tmp_path / "single.csv", tmp_path / "pair.csv"
    np.savetxt(single, np.load(quiet), delimiter=",")
    np.savetxt(pair, np.loadtxt(table, delimiter=",")[:, 1:], delimiter=",")
    caplog.set_level(logging.INFO, logger="core")
    plain = "spontaneous, 1,500 frames of 0.001 s (1.5 s)"
    for loaded, variables, files in (
            (held, None, {table: (3, ", the last of its 3 columns read as x"), single: (1, ", its one column read as x"),
                          quiet: (None, "")}),
            (two, ["x"], {table: (3, ", the last of its 3 columns read as x"), quiet: (None, "")}),
            (two, None, {table: (3, ", the last 2 of its 3 columns read as x and p, in that order"),
                         pair: (2, ", its 2 columns read as x and p, in that order"),
                         _both(tmp_path, "both", 1500, seed=63): (None, "")})):
        caplog.clear()
        given = [GivenRecording(str(path), None, _INTERVAL) for path in files]
        inference = set_inference.infer_sets(cfg, loaded.posterior, loaded.experiment, given, variables=variables,
                                             n_samples=4, store=store)
        lines = [record.getMessage() for record in caplog.records if record.getMessage().startswith("[sets] Recording ")]
        assert lines == [f"[sets] Recording {number} ('{path}'): {plain}{read}."
                         for number, (path, (_columns, read)) in enumerate(files.items(), start=1)]
        body = store.get("observation", inference.manifest.parents["observation"]).body
        for entry, (columns, _read) in zip(body["source"]["recordings"], files.values()):
            assert entry.get("columns", None) == columns and ("columns" in entry) is (columns is not None), entry


def test_an_observation_recorded_before_its_columns_were_reads_the_same(cfg, two, store, tmp_path):
    """A record made before a .csv's columns were recorded holds no count of them: it loads, its recordings, its digest
    and its variables as they are of the same observation that holds one, and it is checked against the posterior the
    same."""
    path = _both(tmp_path, "table", 1500, seed=64, csv=True)
    inference = set_inference.infer_sets(cfg, two.posterior, two.experiment,
                                         [GivenRecording(str(path), None, _INTERVAL)], n_samples=4, store=store)
    kept = store.get("observation", inference.manifest.parents["observation"])
    (entry,) = kept.body["source"]["recordings"]
    assert entry["columns"] == 3
    whole = (store.path("observation", kept.id) / set_inference.RECORDINGS_FILE).read_bytes()
    with store.create("observation", cfg) as w:
        w.payload(set_inference.RECORDINGS_FILE).write_bytes(whole)
        w.body = {**kept.body, "source": {**kept.body["source"], "recordings": [_without(entry, "columns")]}}
    now, before = (set_inference.load_set_observation(store, cfg, ref) for ref in (kept.id, w.id))
    assert (before.digest, before.variables, before.channels) == (now.digest, now.variables, now.channels)
    (one,), (other,) = now.recordings, before.recordings
    assert torch.equal(one.trace, other.trace)
    assert all(getattr(one, name) == getattr(other, name)
               for name in ("condition", "frame_interval", "frames", "length", "path", "sha256"))
    _experiment, (read,) = set_inference.recorded(cfg, two.posterior, before)
    assert torch.equal(read.trace, one.trace)


def test_a_csvs_own_fault_is_said_as_what_it_is(cfg, held, two, tmp_path):
    """A .csv with no line of numbers, nothing in it at all, blank lines or remarks alone, is refused under the
    recording as empty, for one variable and for two, and not for its length or for a count of columns. One whose first
    line is words says what could not be read and that a header line begins with #; begun so, the same file is read. One
    whose fault stands further down is said as it was, with no word of a header."""
    rows = "\n".join(f"{at * 1e-3:g},{3 + at % 7 * 0.1:g},{0.5 + at % 5 * 0.01:g}" for at in range(1500))
    files = {"nothing": "", "blank": "\n  \n", "remarks": "# t,x,p\n", "header": f"time,x,p\n{rows}\n",
             "remark": f"# time,x,p\n{rows}\n", "late": f"{rows}\nend,of,file\n", "spaced": f"\n{rows}\n"}
    paths = {name: tmp_path / f"{name}.csv" for name in files}
    for name, text in files.items():
        paths[name].write_text(text, encoding="utf-8")
    header = "a header line begins with #"
    for count in (1, 2):
        for name in ("nothing", "blank", "remarks"):
            with pytest.raises(Refusal) as refused:
                set_inference.recording_read(paths[name], count)
            assert (refused.value.field, str(refused.value)) == (
                "recording", f"'{paths[name]}' is empty: it holds no line of numbers."), (name, count)
        with pytest.raises(Refusal) as refused:
            set_inference.recording_read(paths["header"], count)
        said = str(refused.value)
        assert refused.value.field == "recording" and "'time'" in said and header in said, said
        with pytest.raises(Refusal) as refused:
            set_inference.recording_read(paths["late"], count)
        assert refused.value.field == "recording" and "'end'" in str(refused.value), str(refused.value)
        assert header not in str(refused.value), str(refused.value)
        assert set_inference.recording_read(paths["remark"], count) == (1500, 3)
        assert set_inference.recording_read(paths["spaced"], count) == (1500, 3)
    for loaded in (held, two):
        with pytest.raises(Refusal) as refused:
            set_inference.checked(cfg, loaded.posterior, loaded.experiment,
                                  [GivenRecording(str(paths["nothing"]), None, _INTERVAL)])
        assert refused.value.field == "recording" and "Recording 1 ('" in str(refused.value)
        assert "is empty" in str(refused.value), str(refused.value)


def _columns_refused(cfg, posterior, experiment, store, monkeypatch, path: Path, variables=None) -> str:
    """The refusal of the one recording ``path``, read for ``variables`` of ``experiment``, under the columns of a
    recording, before anything is reduced or written: its sentence."""
    def reduced(*_args, **_kwargs):
        raise AssertionError("a recording was reduced")

    monkeypatch.setattr(set_inference, "observed_batch", reduced)
    with pytest.raises(Refusal) as refused:
        set_inference.infer_sets(cfg, posterior, experiment, [GivenRecording(str(path), None, _INTERVAL)],
                                 variables=variables, n_samples=4, store=store)
    message = str(refused.value)
    assert refused.value.field == "recording_columns", (refused.value.field, message)
    assert f"Recording 1 ('{path}')" in message, message
    assert store.list("observation") == [] and store.list("inference") == []
    return message


def test_a_one_dimensional_npy_given_for_two_variables_is_refused_naming_the_recording(cfg, two, store, tmp_path,
                                                                                      monkeypatch):
    """A .npy of one dimension, one column, given for an observation of x and p is refused under the columns of a
    recording, naming the recording, its one column and the two variables."""
    message = _columns_refused(cfg, two.posterior, two.experiment, store, monkeypatch,
                               _recording(tmp_path, "one", 1500, seed=45))
    assert "1 column," in message and "2 variables" in message, message


def test_a_npy_of_three_columns_given_for_two_variables_is_refused_naming_the_recording(cfg, two, store, tmp_path,
                                                                                       monkeypatch):
    """A .npy of three columns given for an observation of x and p is refused under the columns of a recording, naming
    the recording, its three columns and the two variables."""
    path = tmp_path / "three.npy"
    np.save(path, np.column_stack([np.load(_both(tmp_path, "both", 1500, seed=46)), np.ones(1500)]))
    message = _columns_refused(cfg, two.posterior, two.experiment, store, monkeypatch, path)
    assert "3 columns" in message and "2 variables" in message, message


def test_a_csv_of_fewer_columns_than_its_variables_is_refused_naming_the_recording(cfg, two, store, tmp_path,
                                                                                  monkeypatch):
    """A .csv of one column given for an observation of x and p is refused under the columns of a recording, naming the
    recording, its one column and the two variables."""
    path = tmp_path / "one.csv"
    np.savetxt(path, np.load(_recording(tmp_path, "one", 1500, seed=47))[:, None], delimiter=",")
    message = _columns_refused(cfg, two.posterior, two.experiment, store, monkeypatch, path)
    assert "1 column," in message and "2 variables" in message, message


def test_a_subset_leaving_out_the_variable_kept_at_1_is_refused_naming_it(cfg, two, store, tmp_path):
    """An observation of p alone, which the training never drew since x is kept in every design, is refused under the
    variables drawn, naming x, before any recording is read and before anything is written; so is a design described
    of p alone. The subsets it drew are taken, in the channels' order whatever order they are named in. An experiment
    whose channels stand in another order than the posterior's, p and then x, is refused under the experiment by the
    subset's own check too, with every variable or both named, though the checks of an inference refuse it first; x
    alone is read from it as from the posterior's."""
    given = [GivenRecording(str(tmp_path / "absent.npy"), None, _INTERVAL)]
    swapped = replace(two.experiment, channels=tuple(reversed(two.experiment.channels)))
    for variables in (None, ["x", "p"]):
        with pytest.raises(Refusal) as refused:
            set_inference.refuse_subset(two.posterior, swapped, variables)
        assert refused.value.field == "experiment" and "p, x" in str(refused.value), str(refused.value)
    assert set_inference.refuse_subset(two.posterior, swapped, ["x"]) == ("x",)
    with pytest.raises(Refusal) as refused:
        set_inference.infer_sets(cfg, two.posterior, two.experiment, given, variables=["p"], n_samples=4, store=store)
    assert refused.value.field == "variables_drawn" and "'x'" in str(refused.value), str(refused.value)
    assert store.list("observation") == [] and store.list("inference") == []
    with pytest.raises(Refusal) as refused:
        set_inference.check_described(cfg, two.posterior, two.experiment, given, ["Recording 1"], [1500],
                                      variables=["p"])
    assert refused.value.field == "variables_drawn" and "'x'" in str(refused.value), str(refused.value)
    for variables, subset in ((None, ("x", "p")), (["p", "x"], ("x", "p")), (["x"], ("x",))):
        assert set_inference.refuse_subset(two.posterior, two.experiment, variables) == subset, variables


def test_a_variable_the_posterior_was_not_trained_on_is_refused_naming_it(cfg, held, two, store, tmp_path):
    """A variable named that the posterior was not trained on is refused under the variables, naming it: c of a
    posterior of x and p, p of one of x alone; so are a variable named twice, none named, and the names given as one
    text; each before any recording is read and before anything is written."""
    given = [GivenRecording(str(tmp_path / "absent.npy"), None, _INTERVAL)]
    for loaded, variables, said in ((two, ["x", "c"], "'c'"), (held, ["p"], "'p'"), (two, ["x", "x"], "'x'"),
                                    (two, [], "no variable"), (two, "x,p", "'x,p'")):
        with pytest.raises(Refusal) as refused:
            set_inference.infer_sets(cfg, loaded.posterior, loaded.experiment, given, variables=variables,
                                     n_samples=4, store=store)
        assert refused.value.field == "variables" and said in str(refused.value), (variables, str(refused.value))
    assert store.list("observation") == [] and store.list("inference") == []


def test_the_observation_record_holds_its_variables_and_a_record_written_before_loads_as_one(cfg, held, two, store,
                                                                                           tmp_path):
    """The observation's record holds the experiment's channels, each as a record, and the variables it records, the
    same for each of its recordings; it loads back with them, its channel the first variable's, and each recording of
    x and p as its file holds it, (frames, variables). An observation of x alone records x and loads its recordings
    of one dimension. A record written before an observation could hold several variables, its one channel under
    "channel", loads as recording that channel alone."""
    a = _both(tmp_path, "a", 1500, seed=48)
    b = _both(tmp_path, "b", 1800, tone=True, seed=49)
    given = [GivenRecording(str(a), None, _INTERVAL), GivenRecording(str(b), "tone", _INTERVAL)]
    inference = set_inference.infer_sets(cfg, two.posterior, two.experiment, given, n_samples=4, store=store)
    ref = inference.manifest.parents["observation"]
    body = store.get("observation", ref).body
    x, p = two.experiment.channels
    assert body["conditioning"]["channels"] == [{"name": one.name, "expr": one.expr, "scale": one.scale,
                                                 "offset": one.offset, "noise": one.noise} for one in (x, p)]
    assert body["conditioning"]["variables"] == ["x", "p"]
    assert [one["variables"] for one in body["source"]["recordings"]] == [["x", "p"], ["x", "p"]]
    assert [one["frames"] for one in body["source"]["recordings"]] == [1500, 1800]
    traces = [torch.from_numpy(np.load(path)) for path in (a, b)]
    assert body["x_obs_digest"] == set_inference.recordings_digest(traces)
    observation = set_inference.load_set_observation(store, cfg, ref)
    assert (observation.variables, observation.channels, observation.channel) == (("x", "p"), (x, p), x)
    for one, trace in zip(observation.recordings, traces):
        assert one.trace.dtype == torch.float64 and torch.equal(one.trace, trace) and one.frames == trace.shape[0]

    alone = set_inference.infer_sets(cfg, two.posterior, two.experiment,
                                     [GivenRecording(str(_recording(tmp_path, "c", 1500, seed=50)), None, _INTERVAL)],
                                     variables=["x"], n_samples=4, store=store)
    of_x = set_inference.load_set_observation(store, cfg, alone.manifest.parents["observation"])
    assert (of_x.variables, of_x.channels, of_x.channel) == (("x",), (x, p), x)
    assert of_x.recordings[0].trace.dim() == 1

    # an observation of one variable's record as it was written before: its one channel under "channel"
    one_variable = set_inference.infer_sets(cfg, held.posterior, held.experiment,
                                            [GivenRecording(_ok(tmp_path, "d"), None, _INTERVAL)], n_samples=4,
                                            store=store)
    kept = store.get("observation", one_variable.manifest.parents["observation"])
    (channel,) = held.experiment.channels
    conditioning = {key: value for key, value in kept.body["conditioning"].items()
                    if key not in ("channels", "variables")}
    conditioning["channel"] = {"name": channel.name, "expr": channel.expr, "scale": channel.scale,
                               "offset": channel.offset, "noise": channel.noise}
    recordings = [{**{key: value for key, value in one.items() if key != "variables"}, "channel": channel.name}
                  for one in kept.body["source"]["recordings"]]
    whole = (store.path("observation", kept.id) / set_inference.RECORDINGS_FILE).read_bytes()
    with store.create("observation", cfg) as w:
        w.payload(set_inference.RECORDINGS_FILE).write_bytes(whole)
        w.body = {**kept.body, "conditioning": conditioning,
                  "source": {**kept.body["source"], "recordings": recordings}}
    earlier = set_inference.load_set_observation(store, cfg, w.id)
    assert (earlier.variables, earlier.channels, earlier.channel) == (("x",), (channel,), channel)
    assert earlier.digest == kept.body["x_obs_digest"] and earlier.recordings[0].trace.dim() == 1


def test_the_in_distribution_warning_names_the_variable(cfg, two, store, tmp_path, caplog):
    """For a posterior of several variables, a number, an offset or a log scale past the range the training read is
    named with the variable it is of, in the reading, the results and the warning: p's offset and x's log scale set
    past the range are the offset of p and the log scale of x."""
    posterior = set_records.load_set_posterior(two.store, cfg, two.posterior.id)
    given = [GivenRecording(str(_both(tmp_path, "a", 1500, seed=51)), None, _INTERVAL)]
    observed = set_inference.checked(cfg, posterior, two.experiment, given)
    batch, tags = set_inference.observed_batch(cfg, posterior, two.experiment, observed)
    (group,) = batch.groups
    encoder, numbers = posterior.encoder, two.columns.width
    # the numbers, then x's offset and p's, then x's log scale and p's
    offset_p, log_scale_x = numbers + 1, numbers + 2
    values = (float(group.offset[0, 1]), float(group.log_scale[0, 0]))
    for place, value in zip((offset_p, log_scale_x), values):
        encoder.seen_hi[place] = value - 1.0
    ends = [(float(encoder.seen_lo[place]), float(encoder.seen_hi[place])) for place in (offset_p, log_scale_x)]
    (reading,) = set_inference.in_distribution(posterior, batch, tags)
    assert reading.past_range == (
        set_inference.PastRange(name="offset", set=None, value=values[0], lo=ends[0][0], hi=ends[0][1], variable="p"),
        set_inference.PastRange(name="log_scale", set=None, value=values[1], lo=ends[1][0], hi=ends[1][1],
                                variable="x"))
    caplog.set_level(logging.INFO, logger="core")
    inference = set_inference.infer_sets(cfg, posterior, two.experiment, given, n_samples=8, store=store)
    (kept,) = inference.results["recordings"]
    assert kept["past_range"] == [
        {"name": "offset", "set": None, "value": values[0], "lo": ends[0][0], "hi": ends[0][1], "variable": "p"},
        {"name": "log_scale", "set": None, "value": values[1], "lo": ends[1][0], "hi": ends[1][1], "variable": "x"}]
    warned = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warned) == 1 and "the offset of p is" in warned[0] and "the log scale of x is" in warned[0], warned


# ── a narrowed posterior ─────────────────────────────────────────────────────────────────────────────────────────────
def _narrowed_around(cfg, held, given, name: str):
    """A narrowed posterior of the held one's networks, its region (wide along one axis) drawn around the observation an
    inference with the held posterior wrote of the recordings ``given``, at their design; and that observation."""
    from core.artifacts import Accept
    from core.SBI import set_rounds
    store, parent = held.store, held.posterior
    written = set_inference.infer_sets(cfg, parent, held.experiment, given, n_samples=4, store=store)
    observation = set_inference.load_set_observation(store, cfg, written.manifest.parents["observation"])
    p = len(cfg.params_dict) + len(cfg.rescale_params)
    region = set_rounds.SetRegion(
        axes=torch.eye(p, dtype=torch.float64), lo=torch.tensor([-1e9], dtype=torch.float64),
        hi=torch.tensor([1e9], dtype=torch.float64), theta_mean=parent.theta_mean, theta_std=parent.theta_std,
        level=0.999, n_directions=1, parent=parent.id, observation_digest=observation.digest,
        design=tuple({"condition": set_inference.condition_record(one.condition), "frames": one.frames}
                     for one in observation.recordings),
        prior_fingerprint=parent.manifest.fingerprints["gmm"])
    narrowing = set_training.Narrowing(region=region, designs=set_rounds.designs_at(region, parent),
                                       observation=observation.id, record={"truth": None})
    grid = design_draws.length_grid(held.experiment.family.length, held.experiment.frame_interval)
    posterior = set_records.write_set_posterior(
        store, cfg, prior=store.load_prior(cfg, "p"), experiment=held.experiment, chosen=_GENERIC, learned=True,
        grid=grid, encoder=parent.encoder, estimator=parent.estimator, theta_mean=parent.theta_mean,
        theta_std=parent.theta_std, spread=parent.spread, training={"passes": 1, "stop": "max_passes"}, name=name,
        narrowing=narrowing)
    assert posterior.accepted == ["truncated"]
    return set_records.load_set_posterior(store, cfg, posterior.id, accept=Accept(truncated=True)), observation


def test_a_narrowed_set_posterior_reads_another_observation_only_with_accept_other_observation_and_records_it(
        cfg, held, tmp_path, caplog):
    """A narrowed posterior reads the recordings its region was drawn around as any posterior reads recordings, its
    reading recording the consent it was loaded under. Recordings of the same design whose digest is not the region's
    are refused under the consent to read another observation, naming both digests and no control, before anything is
    written; with that consent they are read, the reading warned about and the consent recorded beside the other."""
    from core.artifacts import Accept
    caplog.set_level(logging.INFO, logger="core")
    given = [GivenRecording(str(_recording(tmp_path, "quiet", 1000, seed=1)), None, _INTERVAL),
             GivenRecording(str(_recording(tmp_path, "tone", 1000, tone=True, seed=2)), "tone", _INTERVAL)]
    narrowed, observation = _narrowed_around(cfg, held, given, "narrowed-other")
    own = set_inference.infer_sets(cfg, narrowed, held.experiment, given, n_samples=4, store=held.store)
    assert own.results["accepted"] == ["truncated"]
    plain = set_inference.infer_sets(cfg, held.posterior, held.experiment, given, n_samples=4, store=held.store)
    assert "accepted" not in plain.results, "an amortized posterior's reading is as it always was"

    other = [GivenRecording(str(_recording(tmp_path, "quiet-again", 1000, seed=3)), None, _INTERVAL),
             GivenRecording(str(_recording(tmp_path, "tone-again", 1000, tone=True, seed=4)), "tone", _INTERVAL)]
    before = len(held.store.list("inference"))
    for accept in (None, Accept(truncated=True)):
        with pytest.raises(Refusal) as refused:
            set_inference.infer_sets(cfg, narrowed, held.experiment, other, n_samples=4, store=held.store,
                                     **({} if accept is None else {"accept": accept}))
        said = str(refused.value)
        assert refused.value.field == "accept_other_observation", said
        assert observation.digest in said and "--" not in said, said
    assert len(held.store.list("inference")) == before
    caplog.clear()
    read = set_inference.infer_sets(cfg, narrowed, held.experiment, other, n_samples=4, store=held.store,
                                    accept=Accept(other_observation=True))
    assert read.results["accepted"] == ["truncated", "other_observation"]
    warned = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert any(observation.digest in line and "narrowed" in line for line in warned), warned


def test_a_narrowed_set_posterior_never_reads_another_design(cfg, held, tmp_path):
    """Recordings of another design than the one a narrowed posterior's round was trained at are refused under the
    recordings, naming the recording at fault by its place, or their count, whatever consent is given, before anything
    is written: a recording of another length, the recordings in another order, and fewer of them."""
    from core.artifacts import Accept
    given = [GivenRecording(str(_recording(tmp_path, "quiet", 1000, seed=5)), None, _INTERVAL),
             GivenRecording(str(_recording(tmp_path, "tone", 1000, tone=True, seed=6)), "tone", _INTERVAL)]
    narrowed, _observation = _narrowed_around(cfg, held, given, "narrowed-design")
    longer = GivenRecording(str(_recording(tmp_path, "longer", 1500, seed=7)), None, _INTERVAL)
    before = len(held.store.list("inference"))
    for other, named in (([longer, given[1]], "Recording 1"), ([given[1], given[0]], "Recording 1"),
                         ([given[0]], "1 recording")):
        for accept in (Accept(truncated=True), Accept(truncated=True, other_observation=True)):
            with pytest.raises(Refusal) as refused:
                set_inference.infer_sets(cfg, narrowed, held.experiment, other, n_samples=4, store=held.store,
                                         accept=accept)
            said = str(refused.value)
            assert refused.value.field == "recordings" and named in said and "--" not in said, said
    assert len(held.store.list("inference")) == before


# ── on the card ──────────────────────────────────────────────────────────────────────────────────────────────────────
# ── a cell simulated at a design ─────────────────────────────────────────────────────────────────────────────────────
#: The tier-1 spontaneous cell's values on this box: its non-dimensional parameters, and its dimensional ones with the
#: entrained cell's force scale, which the box holds and the tier-1 cell does not.
_TIER1 = {"k": 0.8, "n": 50.0, "beta": 14.1, "f_max": 1.32, "s": 0.95, "lam": 3.57, "temp": 1.5, "tau": 0.027,
          "tau_c": 0.268, "delta_E": 10.0}
_TIER1_RESCALE = {"x_scale": 62.14, "t_scale": 3.73, "f_scale": 10.0}


def _cell(folder: Path, name: str = "tier1", **changed) -> Path:
    """A cell file of the tier-1 cell's values, written as ``name``.txt in ``folder``: each of ``changed`` given its
    value, a value of None left out of the file."""
    values = {**_TIER1, **_TIER1_RESCALE, **changed}

    def lines(names):
        return [f"{key} = {values[key]!r}" for key in names if values[key] is not None]
    text = ["# Non-dimensional Initial Conditions", "x_init = -0.11", "xa_init = -1.32", "c_init = 0.5", "",
            "# Non-dimensional Parameters", *lines(_TIER1), "", "# Dimensional Parameters", *lines(_TIER1_RESCALE), "",
            "# Forcing Parameters", "amp = 0", "freq = 0", "phase = 0", "offset = 0"]
    path = folder / f"{name}.txt"
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    return path


def _design(experiment, *recordings):
    """A design of ``experiment``'s: its recordings ``recordings``, each its condition's name (None for a spontaneous
    one) and its length in seconds, its conditions those of the experiment's its recordings name."""
    from core.experiments import Recording
    named = {condition for condition, _length in recordings}
    return replace(experiment, name="design",
                   conditions=tuple(condition for condition in experiment.conditions if condition.name in named),
                   recordings=tuple(Recording(condition, length) for condition, length in recordings))


@pytest.fixture(scope="module")
def simulating(cfg, held):
    """A set posterior as ``held``'s, its training block holding the frames of a batch and of a call, as the trainer
    writes them, so that observations can be simulated for it."""
    grid = design_draws.length_grid(held.experiment.family.length, held.experiment.frame_interval)
    posterior = set_records.write_set_posterior(
        held.store, cfg, prior=held.store.load_prior(cfg, "p"), experiment=held.experiment, chosen=_GENERIC,
        learned=True, grid=grid, encoder=held.posterior.encoder, estimator=held.posterior.estimator,
        theta_mean=held.posterior.theta_mean, theta_std=held.posterior.theta_std, spread=held.posterior.spread,
        training={"passes": 1, "stop": "max_passes", "batch_frames": 2 ** 17, "call_frames": 2 ** 19},
        name="simulating")
    return SimpleNamespace(store=held.store, posterior=posterior, experiment=held.experiment)


class _Simulated(Exception):
    """An observation was simulated."""


def _nothing_simulated(monkeypatch):
    from core.SBI import set_calibration

    def simulated(*_args, **_kwargs):
        raise _Simulated

    monkeypatch.setattr(set_calibration, "SetSimulator", simulated)
    monkeypatch.setattr(set_calibration, "simulated_at", simulated)


def test_a_cell_off_the_box_or_a_design_outside_the_family_is_refused_before_anything_is_simulated(
        cfg, simulating, store, tmp_path, monkeypatch):
    """A cell simulated at a design is refused before anything is simulated or written: a cell file that is not there,
    one with a value off the box, naming it, and one missing a value of the box, each under the cell; a design whose
    recording is longer than the family's, or under a condition the family could not draw, under the design, naming
    the recording; a device that is not a card under the device; a seed out of its range under the seed; and a number
    of samples below 1 under it."""
    _nothing_simulated(monkeypatch)
    experiment = simulating.experiment
    design = _design(experiment, (None, 1.5), ("tone", 2.0))
    (tone,) = experiment.conditions
    loud = replace(tone, components=(replace(tone.components[0], settings={**tone.components[0].settings,
                                                                           "amp": 1e-10}),))
    cases = ((dict(cell=str(tmp_path / "none.txt")), "cell", "none.txt"),
             (dict(cell=str(_cell(tmp_path, "off", k=10.0))), "cell", "k=10.0"),
             (dict(cell=str(_cell(tmp_path, "short", f_scale=None))), "cell", "f_scale"),
             (dict(design=_design(experiment, (None, 1.5), (None, 5.0))), "design", "Recording 2"),
             (dict(design=replace(design, conditions=(loud,))), "design", "Recording 2"),
             (dict(device="cpu"), "device", "'cpu'"),
             (dict(seed=-1), "seed", "-1"),
             (dict(n_samples=0), "n_samples", "0"))
    for changed, field, said in cases:
        given = {"cell": str(_cell(tmp_path)), "design": design, **changed}
        with pytest.raises(Refusal) as refused:
            set_inference.infer_cell_sets(cfg, simulating.posterior, given.pop("design"), given.pop("cell"),
                                          **{"n_samples": 4, **given}, store=store)
        assert refused.value.field == field and said in str(refused.value), (field, str(refused.value))
    assert store.list("observation") == [] and store.list("inference") == []


def test_a_cells_time_scale_past_the_guard_is_refused(cfg, simulating, store, tmp_path, monkeypatch):
    """A cell whose time scale would take the design's longest recording past the simulator's fine-step guard is
    refused under the cell, naming its time scale, before anything is simulated or written: the guard the set trainer
    holds its rows to, at the clock the set simulation call reads. With the guard brought down so that a recording of
    2 s at the box's shortest time scale is past it and one at the tier-1 cell's is not, the first is refused and the
    second is taken."""
    from core.SBI import set_calibration
    from core.Solvers import fused
    _nothing_simulated(monkeypatch)
    monkeypatch.setattr(fused, "MAX_FINE_STEPS", 20 * 1999)
    design = _design(simulating.experiment, (None, 1.5), ("tone", 2.0))
    with pytest.raises(Refusal) as refused:
        set_inference.infer_cell_sets(cfg, simulating.posterior, design, str(_cell(tmp_path, "fast", t_scale=1.0)),
                                      n_samples=4, store=store)
    said = str(refused.value)
    assert refused.value.field == "cell" and "t_scale" in said and "2,000 frames" in said, said
    assert store.list("observation") == [] and store.list("inference") == []
    designs = set_calibration.design_of(cfg, simulating.posterior, design)
    truth = torch.tensor([*_TIER1.values(), *_TIER1_RESCALE.values()], dtype=torch.float64)
    rows = set_calibration.truth_rows(cfg, simulating.posterior, designs, truth)
    assert float(rows.rescale[0, cfg.rescale_idx["t_scale"]]) == pytest.approx(3.73)
    with pytest.raises(Refusal) as refused:
        set_calibration.truth_rows(cfg, simulating.posterior, designs, torch.cat([truth[:-3], truth.new_tensor(
            [62.14, 1.0, 10.0])]))
    assert refused.value.field == "cell"


def test_a_cell_read_with_a_narrowed_posterior_asks_the_consent_to_read_another_observation(cfg, held, tmp_path,
                                                                                             monkeypatch, caplog):
    """A cell simulated at the design a narrowed posterior's round was trained at is read as recordings are: its
    simulated recordings, whose digest is not the region's observation's, are refused under the consent to read another
    observation, naming the region's digest and no control, before anything is written; with that consent they are read,
    the reading warned about and the consent recorded beside the one the posterior was loaded under, each parameter's
    truth beside its range. Recordings that are the observation's own are read with no consent asked. The simulation is
    stood in on the processor: the card is said to be there and the cell's recordings are handed back as the simulation
    would hand them, so that what is read is the real records' shapes."""
    from core.artifacts import Accept
    from core.SBI import set_calibration
    caplog.set_level(logging.INFO, logger="core")
    given = [GivenRecording(str(_recording(tmp_path, "quiet-cell", 1000, seed=21)), None, _INTERVAL),
             GivenRecording(str(_recording(tmp_path, "tone-cell", 1000, tone=True, seed=22)), "tone", _INTERVAL)]
    narrowed, observation = _narrowed_around(cfg, held, given, "narrowed-cell")
    own = [recording.trace for recording in observation.recordings]
    simulating = {"traces": [trace + 0.25 for trace in own]}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_calibration, "simulated_truth", lambda *_args, **_kwargs: SimpleNamespace(batch=None))
    monkeypatch.setattr(set_calibration, "channel_recordings",
                        lambda _batch: [(trace.clone(), True) for trace in simulating["traces"]])
    design = _design(held.experiment, (None, 1.0), ("tone", 1.0))
    cell = str(_cell(tmp_path, "narrowed-cell"))
    store = held.store
    before = (len(store.list("observation")), len(store.list("inference")))
    for accept in (None, Accept(truncated=True)):
        with pytest.raises(Refusal) as refused:
            set_inference.infer_cell_sets(cfg, narrowed, design, cell, n_samples=4, store=store,
                                          **({} if accept is None else {"accept": accept}))
        said = str(refused.value)
        assert refused.value.field == "accept_other_observation", said
        assert observation.digest in said and "--" not in said, said
    assert (len(store.list("observation")), len(store.list("inference"))) == before
    caplog.clear()
    read = set_inference.infer_cell_sets(cfg, narrowed, design, cell, n_samples=4, store=store,
                                         accept=Accept(other_observation=True))
    assert read.results["accepted"] == ["truncated", "other_observation"]
    assert [entry["truth"] for entry in read.results["posterior_summary"]] == [*_TIER1.values(),
                                                                              *_TIER1_RESCALE.values()]
    warned = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert any(observation.digest in line and "narrowed" in line for line in warned), warned
    simulating["traces"] = own
    again = set_inference.infer_cell_sets(cfg, narrowed, design, cell, n_samples=4, store=store)
    assert again.results["accepted"] == ["truncated"]
    assert store.get("observation", again.manifest.parents["observation"]).body["x_obs_digest"] == observation.digest


@pytest.mark.gpu
def test_a_cell_simulated_at_a_design_is_written_with_its_truth_and_read_as_files_are(cfg, store, tmp_path):
    """A tiny training's posterior read back on the card, and the tier-1 cell's values simulated at a design of a
    spontaneous recording of 1.5 s and a tone of 2 s: the observation's source is simulated, holds each value of the cell
    by its name, the cell's file and its hash, the design's name and the hash of its text, and the seed; its
    recordings, in the channel's units, are files of its own record beside its recordings, each named and hashed in its
    source, and read back as its recordings. Drawn from under one seed of torch's, the cell's inference gives the same
    summary as an inference on those files under it, each parameter's truth beside its range; the same seed simulates
    the same recordings again."""
    from core.SBI import set_calibration
    experiment = _experiment(noise=0.5)
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    trained = set_training.train_sets(cfg, prior, experiment, seed=11, pass_rows=64, validation_rows=32, max_passes=2,
                                      batch_frames=2 ** 17, call_frames=2 ** 19, store=store)
    card = _config("cuda")
    posterior = set_records.load_set_posterior(store, card, trained.id)
    cell = _cell(tmp_path)
    design = _design(experiment, (None, 1.5), ("tone", 2.0))
    gpu = torch.device("cuda")
    with rng.seeded(21, gpu):
        inference = set_inference.infer_cell_sets(card, posterior, design, str(cell), seed=7, n_samples=64,
                                                  observation_name="cell_1", store=store)
    observation = store.get("observation", "cell_1")
    assert inference.manifest.parents["observation"] == observation.id
    source = observation.body["source"]
    assert source["kind"] == "simulated" and source["params"] == _TIER1 and source["rescale"] == _TIER1_RESCALE
    assert Path(source["cell"]["path"]).name == cell.name
    assert source["cell"]["sha256"] == hashlib.sha256(cell.read_bytes()).hexdigest()
    assert source["design"] == {"name": "design", "sha256": set_calibration.design_digest(design),
                                "text": experiments.experiment_text(design)}
    assert source["seed"] == 7
    folder = store.path("observation", observation.id)
    files = [folder / f"recording-{number}.npy" for number in (1, 2)]
    assert [one["path"] for one in source["recordings"]] == ["recording-1.npy", "recording-2.npy"]
    assert [one["sha256"] for one in source["recordings"]] == [hashlib.sha256(one.read_bytes()).hexdigest()
                                                                for one in files]
    assert (folder / set_inference.RECORDINGS_FILE).is_file()
    loaded = set_inference.load_set_observation(store, card, "cell_1")
    assert [one.frames for one in loaded.recordings] == [1500, 2000]
    for path, recording in zip(files, loaded.recordings):
        assert torch.equal(torch.from_numpy(np.load(path)), recording.trace)
    given = [GivenRecording(str(files[0]), None, _INTERVAL), GivenRecording(str(files[1]), "tone", _INTERVAL)]
    with rng.seeded(21, gpu):
        again = set_inference.infer_sets(card, posterior, design, given, n_samples=64, store=store)
    summary = inference.results["posterior_summary"]
    assert [entry["truth"] for entry in summary] == [*_TIER1.values(), *_TIER1_RESCALE.values()]
    assert [{key: value for key, value in entry.items() if key != "truth"} for entry in summary] == \
        again.results["posterior_summary"]
    assert torch.equal(torch.load(inference.samples_path, weights_only=False),
                       torch.load(again.samples_path, weights_only=False))
    repeated = set_inference.infer_cell_sets(card, posterior, design, str(cell), seed=7, n_samples=4, store=store)
    assert store.get("observation", repeated.manifest.parents["observation"]).body["x_obs_digest"] == loaded.digest


@pytest.fixture(scope="module")
def two_simulating(cfg, two):
    """A set posterior as ``two``'s, its training block holding the frames of a batch and of a call, as the trainer
    writes them, so that observations can be simulated for it."""
    grid = design_draws.length_grid(two.experiment.family.length, two.experiment.frame_interval)
    posterior = set_records.write_set_posterior(
        two.store, cfg, prior=two.store.load_prior(cfg, "p"), experiment=two.experiment,
        chosen=set_training.chosen_sets(None, variables=2), learned=True, grid=grid, encoder=two.posterior.encoder,
        estimator=two.posterior.estimator, theta_mean=two.posterior.theta_mean, theta_std=two.posterior.theta_std,
        spread=two.posterior.spread,
        training={"passes": 1, "stop": "max_passes", "batch_frames": 2 ** 17, "call_frames": 2 ** 19},
        name="two_simulating")
    return SimpleNamespace(store=two.store, posterior=posterior, experiment=two.experiment)


@pytest.mark.gpu
def test_a_cell_is_simulated_and_read_for_the_variables_named(cfg, two_simulating, tmp_path):
    """A posterior of two variables, x kept in every design and p in half, its networks fresh, read back on the card,
    and the tier-1 cell simulated at a design of a spontaneous recording of 1.5 s and a tone of 2 s
    (``infer_cell_sets``): with x alone named, the observation records x alone, in its record and in each of its
    recordings, each loaded as one trace of its frames, and the inference reads a reading a recording; with no variable
    named it records x and p, each recording (frames, 2)."""
    store, card = two_simulating.store, _config("cuda")
    posterior = set_records.load_set_posterior(store, card, two_simulating.posterior.id)
    cell = str(_cell(tmp_path))
    design = _design(two_simulating.experiment, (None, 1.5), ("tone", 2.0))
    for variables, recorded, shape in ((["x"], ["x"], lambda frames: (frames,)),
                                       (None, ["x", "p"], lambda frames: (frames, 2))):
        inference = set_inference.infer_cell_sets(card, posterior, design, cell, variables=variables, seed=7,
                                                  n_samples=8, store=store)
        ref = inference.manifest.parents["observation"]
        body = store.get("observation", ref).body
        assert body["conditioning"]["variables"] == recorded, variables
        assert [one["variables"] for one in body["source"]["recordings"]] == [recorded, recorded], variables
        observation = set_inference.load_set_observation(store, card, ref)
        assert observation.variables == tuple(recorded), variables
        assert [tuple(one.trace.shape) for one in observation.recordings] == [shape(1500), shape(2000)], variables
        assert len(inference.results["recordings"]) == 2, variables


@pytest.mark.gpu
def test_a_tiny_inference_runs_on_the_card(cfg, store, tmp_path):
    """A tiny training of the development family cut to recordings of 1 to 2 s (a pass of 64 rows, a validation of 32,
    two passes), its posterior read back on the card: two recordings, one spontaneous and one a tone, give 64 samples,
    every one finite and inside the box."""
    experiment = _experiment(noise=0.5)
    prior = store.load_prior(cfg, _prior_artifact(store, cfg, name="p").id)
    trained = set_training.train_sets(cfg, prior, experiment, seed=11, pass_rows=64, validation_rows=32, max_passes=2,
                                      batch_frames=2 ** 17, call_frames=2 ** 19, store=store)
    card = _config("cuda")
    posterior = set_records.load_set_posterior(store, card, trained.id)
    assert hybrid.device_of(posterior.encoder).type == "cuda"
    given = [GivenRecording(str(_recording(tmp_path, "quiet", 1500, seed=9)), None, _INTERVAL),
             GivenRecording(str(_recording(tmp_path, "tone", 1800, tone=True, seed=10)), "tone", _INTERVAL)]
    inference = set_inference.infer_sets(card, posterior, experiment, given, n_samples=64, store=store)
    samples = torch.load(inference.samples_path, weights_only=False).double()
    ends = [b for _, b in cfg.params_dict.values()] + [b for _, b in cfg.rescale_params.values()]
    lows = torch.tensor([float(lo) for lo, _hi in ends], dtype=torch.float64)
    highs = torch.tensor([float(hi) for _lo, hi in ends], dtype=torch.float64)
    slack = 1e-5 * (highs - lows)
    assert tuple(samples.shape) == (64, len(ends)) and bool(torch.isfinite(samples).all())
    assert bool(((samples >= lows - slack) & (samples <= highs + slack)).all())
    assert inference.results["in_distribution_checked"] is True
