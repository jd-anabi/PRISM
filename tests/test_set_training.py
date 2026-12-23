"""The set trainer (core/SBI/set_training.py), its kept trainings (core/SBI/set_fit_state.py) and its posterior's record
(core/SBI/set_records.py): a posterior trained on fresh rows every batch, each row a set of recordings drawn from an
experiment's family and simulated on the card, its fit saved after every pass and resumed to the same bits.

WHAT THESE LOCK DOWN.
On the card, for the typed 3D model on its master box and its development family cut to recordings of 1 to 2 s:
    * the frames a training batch holds, measured where the memory limit leaves 256 MiB beside what the set call holds
      beside its parts, are a power of two, and a batch of that many frames of the shortest recordings, each read
      padded as far as the encoder pads any of the family's lengths, its copy of its recordings with it, fits the
      batch's share of that room;
    * the frames a simulation call holds, measured with the batch's, are whole batches, one at least, and the call's
      results for that many frames of the shortest recordings, beside such a batch's forward and backward, fit that
      room;
    * at a pass of 64 rows, a validation of 32 rows and two passes, in calls of 2^19 frames and batches of 2^17, a
      training writes its posterior, a record of the mode "sets" that loads back whole, and removes its kept fit;
    * the validation set, two calls of several batches, is simulated again every pass and once more for the element
      spread, the same bits each time, and the first pass's calls, which the scaling is fitted on, are simulated twice,
      the same bits;
    * a short fit's timing, at the same sizes, times its preparation, the scaling's simulation, one pass and its
      validation, writes a diagnostic and keeps no training and no posterior, and estimates the passes up to the
      fewer of the most passes and those the wall-clock cap allows;
    * a training in batches of 2^16 frames and calls of 2^19, each pass four calls of more than one batch each,
      stopped after its first pass, resumes, both its frames read from the kept fit while the card's memory reads
      otherwise, to the same bits as the training that never stopped, and to the same losses, the same rows and
      recordings left out and the same time scales drawn again, pass by pass; the range the training read is kept
      with the fit and put back, bit for bit, and widened by the second pass;
    * a row none of whose recordings is finite is left out of the loss and counted, and so is each recording that is
      not finite, across calls of several batches;
    * the kernels a training records are a digest of each layout's source its set simulation call built, NVRTC's
      version and the card's driver's; a resume whose kept kernels differ in a source, or in NVRTC's version, is
      refused once the call is built and its kept training marked as one that cannot be resumed, and one under
      another driver is warned about and goes on;
    * a training of the development experiment of two variables, x and p, given no choice of sets, reads the generic
      set on each and the between set on the pair, writes its posterior, which loads back whole with an encoder of two
      variables, the frames measured for that encoder on the card, and, stopped after its first pass, resumes to the
      same bits as the training that never stopped.
On the processor:
    * a resume refuses a kept training whose code, family (each kind of component's settings in their order among
      it) or prior differs, before anything is built or simulated;
    * a resume's kernels are held to the kept ones: another source, another count of them or another NVRTC refused,
      naming what changed, a kept training with no record of them refused saying so, and another driver warned about;
    * a family too short for the readers chosen is refused before anything runs;
    * a device named as no device can be is refused under the device, naming it, wherever a stage of sets of
      recordings reads the device it is handed;
    * a family whose longest recording next to none of the box's time scales lets run inside the fine-step guard is
      refused before anything runs, the share that do said, and one whose longest recording a fifth of them do is not;
      the share the drawing again cuts from the prior is said once, as the training is prepared;
    * where the memory limit leaves less room than a training batch of the family's longest row needs, the frames'
      measurement refuses under the device, the room and the need said, and where it leaves that much it plans, the
      step measured on the shortest recordings read beside one padded as far as the encoder pads any of the family's
      lengths, in whole frames, or alone without the learned part; a family's longest row is the most recordings a
      design of it holds, each of its longest length;
    * a pass's calls hold their frames, the rows of a batch at least, each cut in its order into batches that hold
      theirs, a row at least, the rows in the order drawn and the pass its rows; a call's frames under a batch's make
      each call the rows of one batch;
    * each call is simulated once, under a pair of keys drawn for it alone, and each of its batches holds its own rows'
      recordings of the call, in the call's order;
    * the card's cached memory is let go before each call is simulated, the scaling's, a pass's, the validation's and
      the element spread's, and every call before it, its batches with it, is let go by then;
    * the range the training read is widened by every training batch, raw, and by nothing else: not the scaling's
      pass, the validation, the encoder's reading, a check of a batch's recordings, nor the best state put back;
    * the element spread and both its thresholds are fitted on the validation set's recordings alone;
    * today's lists of kept trainings skip a set fit, which the set trainer's own list holds;
    * a kept set training's lines name no simulation set: a stop before its first pass and a resume say their own;
    * the set loader refuses another mode (in the one sentence of a record an earlier PRISM made), model, set
      of inferred parameters or order of them, box, simulator, record clock or set version, a file of states of
      another format, and a record that lacks a part it reads, naming the part; a choice of sets that cannot be read is
      refused, its reason ending the sentence once;
    * the posterior's record holds the family, the sets with their versions, the simulator and the clock;
    * time scales that would take a row's longest recording past the fine-step guard are drawn again, and counted;
    * the parameters are z-scored by the mean and spread of 65,536 seeded draws;
    * rows drawn at designs given, one repeated or one a row, take them and draw none, their parameters a chunk's at
      the same seed; with none given a chunk draws its designs as it always did;
    * a refusal of a narrowing round's region is copied and unpickled whole: its message, its reason apart from its
      advice, and its field;
    * the code a kept set training is held to names every function and class of the trainer, and the code its draws,
      its simulation call, its encoder and its networks run: a module whose own helpers decide a bit named whole, none
      of its members besides, and every name read;
    * the trainer's rules, on a stand-in training that builds and simulates nothing: a pass whose validation loss is
      below the best by more than the least change keeps its state as the best and starts both counts of passes
      without an improvement again, and one within it does not; the rate is halved after the passes the recipe says,
      the halving counted once a pass runs at it; the training stops for its patience, never halving on that pass,
      else past its wall-clock cap, warned, else at its most passes; the end puts back the best state and keeps the
      range every pass read, or keeps the last state, warned, when no validation loss was finite; and a kept pass puts
      back the counts, the best and the rate;
    * a training given none of its sizes takes the built-in ones: a pass of 32,768 rows, a validation of 4,096, a cap of
      six hours and at most 1,000 passes;
    * a training's place in an average is recorded in its kept training's record and in its posterior's, and a kept
      training of an average is resumed only in its own place;
    * no choice of sets reads the generic set, and the between set beside it for several variables; the between set
      chosen for one variable is refused under the sets, before anything is built; an experiment of two variables
      passes the checks made before anything is spent, its identity holding the chance each variable is kept; and the
      frames measured for an encoder of one variable are those measured before several variables were read (frozen
      here), those of two counting what the set call holds for two and each variable's own part of a recording.

Everything is written to the suites' temp store; the models are registered from their files and taken out again.
"""
import ast
import contextlib
import copy
import hashlib
import importlib
import inspect
import json
import logging
import math
import os
import pickle
import subprocess
import sys
import time
import types
import weakref
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import cli, config, experiments, registry, rng
from core.artifacts import ArtifactStore, provenance, use_store
from core.artifacts.store import StoreError
from core.experiments import Box, read_experiment
from core.refusals import Refusal
from core.SBI import (clock, design_draws, fit_state, hybrid, hybrid_training, memory, reparam, set_encoder,
                      set_fit_state, set_inference, set_records, set_simulation, set_training, statistic_sets,
                      training_rows)
from core.SBI.set_encoder import flags_of
from core.SBI.set_simulation import SetBatch, SetGroup
from core.Solvers import fused, nvrtc
from tests._fixtures import _prior_artifact

_NAME = "HAIRBUNDLEGATINGSPRING3D"
_SEED = 11
# A tiny training: a pass of 64 rows, a validation of 32, two passes.
_TINY = dict(pass_rows=64, validation_rows=32, max_passes=2)
# Its frames: a training batch of 2^17, about five rows of 1 to 2 s, and a call of 2^19, about twenty.
_CUT = dict(batch_frames=2 ** 17, call_frames=2 ** 19)
_GENERIC = (statistic_sets.choose("generic"),)
_CPU = torch.device("cpu")


# ── the model, its box, the experiment and the prior ─────────────────────────────────────────────────────────────────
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


@pytest.fixture(scope="module")
def cfg(models):
    """The typed 3D model's master box with its entrained cell put in: frames of 1 ms are 1.0 in the cell's
    milliseconds, its longest time scale 40 ms and its fine step 1/40."""
    labels = config.VALID_LABELS[config.VALID_MODELS.index(_NAME)]
    hw = config.DeviceConfig(device=_CPU, dtype=torch.float32, batch_size=8)
    made = cli.make_sim_config(_NAME, labels, registry.state_dep_drift(_NAME),
                               str(config.bounds_folder(_NAME) / "master.txt"), hw=hw)
    cli.load_and_validate_gt(made, str(config.cells_folder(_NAME) / "master_entrained.txt"))
    assert (made.dt_exp, made.dt_nd_min, made.t_scale_bounds[1]) == (1.0, 0.025, 40.0)
    return made


def _experiment(lo: float = 1.0, hi: float = 2.0, *, noise: float = 0.5):
    """The typed 3D model's development experiment, x recorded with a measurement noise of ``noise`` nm, its family's
    recordings ``lo`` to ``hi`` seconds long and its own recordings ``lo`` long."""
    experiment = read_experiment(config.experiments_folder(_NAME) / "development.json")
    (channel,) = experiment.channels
    return replace(experiment, channels=(replace(channel, noise=noise),),
                   recordings=tuple(replace(recording, length=lo) for recording in experiment.recordings),
                   family=replace(experiment.family, length=Box(lo, hi, "log")))


def _two_experiment(lo: float = 1.0, hi: float = 2.0):
    """The typed 3D model's development experiment of two variables, x recorded with a measurement noise of 0.5 nm and
    the open probability p with its own, x kept in every design and p in half, its family's recordings ``lo`` to
    ``hi`` seconds long and its own recordings ``lo`` long."""
    experiment = read_experiment(config.experiments_folder(_NAME) / "development-two.json")
    x, p = experiment.channels
    return replace(experiment, channels=(replace(x, noise=0.5), p),
                   recordings=tuple(replace(recording, length=lo) for recording in experiment.recordings),
                   family=replace(experiment.family, length=Box(lo, hi, "log")))


def _prior(store, cfg, *, seed: int = 0, name: str = "p"):
    """A stand-in prior over the typed model's box, a two-component mixture, written to ``store`` and loaded back."""
    return store.load_prior(cfg, _prior_artifact(store, cfg, name=name, seed=seed).id)


def _same_state(one, other) -> None:
    """Two modules hold the same state, bit for bit."""
    mine, theirs = one.state_dict(), other.state_dict()
    assert list(mine) == list(theirs)
    unequal = [name for name in mine if not torch.equal(mine[name].cpu(), theirs[name].cpu())]
    assert unequal == []


def _log_params(cfg):
    return reparam.resolved_log_params(cfg, log_params=list(registry.get(cfg.model).log_params))


def _draws(cfg, prior, experiment, *, dt_nd_min: float = 0.025):
    """The trainer's draws of rows for ``experiment``'s family, the guard read at ``dt_nd_min``."""
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    return set_training.RowDraws(cfg, prior, experiment.family, grid, dt_exp=1.0, dt_nd_min=dt_nd_min,
                                 log_params=_log_params(cfg), model_names=registry.get(_NAME).compiled.param_names)


# ── what a simulation call was handed and what it gave ───────────────────────────────────────────────────────────────
def _hashed(h, value) -> None:
    if isinstance(value, torch.Tensor):
        h.update(str((value.dtype, tuple(value.shape))).encode())
        h.update(value.detach().to("cpu").contiguous().numpy().tobytes())
    elif isinstance(value, design_draws.Designs):
        for name in design_draws.DESIGN_FIELDS:
            _hashed(h, getattr(value, name))
        h.update(repr((value.entry_points, value.variables)).encode())
    else:
        h.update(repr(value).encode())


def _digest(*values) -> str:
    h = hashlib.sha256()
    for value in values:
        _hashed(h, value)
    return h.hexdigest()


def _given(nd, rescale, designs, key, noise_key, starts) -> str:
    _kind, words, place, has_gauss, gauss = starts.get_state()
    return _digest(nd, rescale, designs, key, noise_key, torch.from_numpy(words.copy()), place, has_gauss, gauss)


def _made(batch) -> str:
    return _digest(*[getattr(group, name) for group in batch.groups
                     for name in ("frames",) + set_simulation.GROUP_FIELDS])


@pytest.fixture(scope="module")
def tiny(cfg, tmp_path_factory):
    """A tiny training on the card, in calls of several batches, in a store of its own, every simulation call it made
    recorded: what it was handed and what it gave."""
    calls = []
    simulate = set_simulation.SetSimulator.simulate

    def recorded(self, nd, rescale, designs, *, key, noise_key, rng):
        given = _given(nd, rescale, designs, key, noise_key, rng)
        batch = simulate(self, nd, rescale, designs, key=key, noise_key=noise_key, rng=rng)
        calls.append((given, _made(batch)))
        return batch

    with use_store(ArtifactStore(tmp_path_factory.mktemp("set-training"))) as store, \
            pytest.MonkeyPatch.context() as patch:
        patch.setattr(set_simulation.SetSimulator, "simulate", recorded)
        prior = _prior(store, cfg)
        loaded = set_training.train_sets(cfg, prior, _experiment(), seed=_SEED, name="tiny", **_TINY, **_CUT)
        yield SimpleNamespace(store=store, prior=prior, loaded=loaded, calls=list(calls))


# ── on the card ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _room_beside_the_call(monkeypatch, experiment, room: int) -> None:
    """The memory budget reads ``room`` bytes beside what the set call holds beside its parts: the statistics' graphs
    and a sub-batch's reduction."""
    beside = set_simulation.beside_bytes(len(experiment.family.entry_points))
    monkeypatch.setattr(memory, "sim_memory_budget_elements", lambda device, dtype: (beside + room) // 4)


def _networks(experiment, n_params: int, card):
    """The encoder and the flow a training of ``experiment``'s family builds, reading the generic set and the learned
    part."""
    shape = set_training.encoder_shape(experiment, _GENERIC, learned=True, n_params=n_params)
    return set_records.build_networks(shape, flags_of(_GENERIC), card)


def _padded(grid) -> int:
    """The frames the shortest of ``grid``'s lengths is padded to, as far as the encoder pads any of them, in whole
    frames."""
    own, padded_to = set_encoder.most_padded(grid)
    return int(grid[0]) * padded_to // own


@pytest.mark.gpu
def test_a_batch_of_the_frames_measured_fits_the_room_it_was_measured_in(cfg, monkeypatch):
    """The frames a training batch holds, measured where the memory limit leaves 256 MiB beside what the set call holds
    beside its parts, are a power of two, and the encoder's and the flow's forward and backward over a batch of that
    many frames of the family's shortest recordings, where a frame weighs the most, each read padded as far as the
    encoder pads any recording of the family's lengths (beside one of that length, in one run), with the batch's copy
    of its recordings, stay inside the batch's share of that room."""
    room, experiment, card = 2 ** 28, _experiment(), torch.device("cuda")
    _room_beside_the_call(monkeypatch, experiment, room)
    n = len(cfg.params_dict) + len(cfg.rescale_params)
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    with rng.seeded(_SEED, card):
        encoder, estimator = _networks(experiment, n, card)
        frames, _call = set_training.measured_frames(encoder, estimator, experiment.family, grid, n_params=n,
                                                     card=card)
        padded = _padded(grid)
        assert set_encoder.read_buckets([grid[0], padded]) == ((grid[0], padded),) and padded > grid[0], padded
        count = (frames - padded) // grid[0]
        assert frames & (frames - 1) == 0 and count >= 1, frames
        peak = set_training._peak(encoder, estimator, experiment.family, grid[0], count, n, card, beside=padded)
    entries = len(experiment.family.entry_points)
    results = ((count * grid[0] + padded) * 4 * (1 + entries) + (count + 1) * (4 * encoder.n_numbers + 25))
    assert peak + results <= set_training.BATCH_SHARE * room, (frames, peak, results)


@pytest.mark.gpu
def test_a_call_of_the_frames_measured_fits_beside_a_training_batch_in_the_room_measured(cfg, monkeypatch):
    """The frames a simulation call holds, measured with a training batch's where the memory limit leaves 256 MiB
    beside what the set call holds beside its parts, are whole batches, one at least; and the call's results, allocated
    on the card as the set call allocates them, for that many frames of the family's shortest recordings, where a
    frame's results weigh the most, and beside them the encoder's and the flow's forward and backward over a batch of
    the batch's frames of them, each read padded as far as the encoder pads any recording of the family's lengths, with
    its copy of its recordings, stay inside that room."""
    room, experiment, card = 2 ** 28, _experiment(), torch.device("cuda")
    _room_beside_the_call(monkeypatch, experiment, room)
    n = len(cfg.params_dict) + len(cfg.rescale_params)
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    shortest, entries = grid[0], len(experiment.family.entry_points)
    with rng.seeded(_SEED, card):
        encoder, estimator = _networks(experiment, n, card)
        batch, call = set_training.measured_frames(encoder, estimator, experiment.family, grid, n_params=n,
                                                   card=card)
        assert call % batch == 0 and call >= batch, (batch, call)
        count = call // shortest
        torch.cuda.synchronize(card)
        base = torch.cuda.memory_allocated(card)
        # The call's results: each recording's trace, its drive, its numbers, its offset and log scale, whether it is
        # finite, and its row and slot.
        results = [torch.empty((count, shortest), device=card), torch.empty((count, entries, shortest), device=card),
                   torch.empty((count, encoder.n_numbers), device=card), torch.empty(count, device=card),
                   torch.empty(count, device=card), torch.empty(count, dtype=torch.bool, device=card),
                   torch.empty(count, dtype=torch.int64, device=card),
                   torch.empty(count, dtype=torch.int64, device=card)]
        padded = _padded(grid)
        assert padded > shortest, padded
        set_training._peak(encoder, estimator, experiment.family, shortest, (batch - padded) // shortest, n, card,
                           beside=padded)
        held = torch.cuda.max_memory_allocated(card) - base
        del results
    assert held <= room, (batch, call, held)


@pytest.mark.gpu
def test_a_tiny_training_writes_its_posterior_and_removes_its_fit(tiny, cfg):
    loaded = tiny.loaded
    assert isinstance(loaded, set_records.LoadedSetPosterior)
    assert (loaded.kind, loaded.name) == ("posterior", "tiny")
    body = loaded.manifest.body
    assert (body["mode"], body["amortized"], body["truncation"]) == ("sets", True, None)
    assert loaded.manifest.parents == {"prior": tiny.prior.id}
    training = body["training"]
    assert (training["passes"], training["stop"], training["seed"]) == (2, "max_passes", _SEED)
    assert (training["pass_rows"], training["validation_rows"]) == (64, 32)
    assert (training["batch_frames"], training["call_frames"]) == (_CUT["batch_frames"], _CUT["call_frames"])
    # Each pass a list of its calls, each the batches it was cut into.
    assert len(training["calls"]) == 2 and all(len(cut) >= 2 for cut in training["calls"]), training["calls"]
    assert [sum(cut) for cut in training["calls"]] == training["batches"], training["calls"]
    assert len(training["batches"]) == len(training["dropped"]["rows"]) == len(training["dropped"]["recordings"]) == 2
    assert isinstance(training["fit_id"], str) and training["resumed_fit"] is False
    # The fit was kept after each pass, and removed once the posterior was written.
    assert [row for row in tiny.store.list("fit") if row.complete] == []
    assert set_fit_state.kept_set_fits(tiny.store) == []
    again = set_records.load_set_posterior(tiny.store, cfg, loaded.id)
    _same_state(again.encoder, loaded.encoder)
    _same_state(again.estimator, loaded.estimator)
    for name in ("theta_mean", "theta_std"):
        assert torch.equal(getattr(again, name), getattr(loaded, name))
    assert again.family == _experiment().family
    assert [chosen.names for chosen in again.sets] == [chosen.names for chosen in _GENERIC]
    assert torch.equal(again.scaling.mean, loaded.encoder.scaling.mean)
    assert loaded.spread is not None and torch.equal(again.spread.precision, loaded.spread.precision)


@pytest.mark.gpu
def test_the_validation_set_is_the_same_bits_every_pass(tiny):
    """The validation set, two calls of several batches, gives the same bits every time it is simulated: once a pass
    and once more for the element spread; and the first pass's calls, simulated at the preparation for the scaling's
    numbers and again to train on, give the same bits both times."""
    made, count = defaultdict(set), Counter()
    for given, gave in tiny.calls:
        made[given].add(gave)
        count[given] += 1
    # The same inputs gave the same bits every time.
    assert [given for given, gave in made.items() if len(gave) != 1] == []
    training = tiny.loaded.manifest.body["training"]
    first, second = (len(cut) for cut in training["calls"])
    passes = training["passes"]
    # The validation's calls, simulated once a pass and once more for the element spread; the first pass's, at its
    # preparation (the scaling's numbers) and again to train on; the second pass's, once.
    held = Counter(count.values())
    assert set(held) <= {1, 2, passes + 1}, held
    assert (held[2], held[1]) == (first, second), (held, training["calls"])
    assert held[passes + 1] >= 2, held


@pytest.mark.gpu
def test_time_sets_keeps_nothing_and_estimates_up_to_the_cap(cfg, store):
    """A short fit's timing, at a pass of 64 rows and a validation of 32, in calls of 2^19 frames and batches of 2^17:
    its preparation, the scaling's simulation within it, one pass and its validation each timed, and a record of the
    kind diagnostic written, of sets and its variant the timing, its parent the prior; no kept training and no
    posterior. The passes it estimates are the fewer of the most passes and those the wall-clock cap allows, the cap
    allowing the passes up to the first after which the time counted from the preparation's start is past it: at the
    most passes when they come first, and at the cap when it does."""
    prior = _prior(store, cfg)
    rows = dict(pass_rows=64, validation_rows=32)
    for max_passes, wall_s, stop in ((5, 3300.0, "max_passes"), (1000, 30.0, "wall_clock")):
        timed = set_training.time_sets(cfg, prior, _experiment(), seed=_SEED, wall_s=wall_s, max_passes=max_passes,
                                       **rows, **_CUT)
        assert (timed.kind, timed.diagnostic, timed.variant) == ("diagnostic", "sets", "timing")
        assert timed.manifest.parents == {"prior": prior.id}
        results = timed.results
        assert (results["mode"], results["what"], results["seed"]) == ("sets", "set timing", _SEED)
        assert results["experiment"]["name"] == "development"
        seconds = results["seconds"]
        assert all(math.isfinite(seconds[part]) and seconds[part] > 0.0
                   for part in ("preparation", "scaling", "pass", "validation")), seconds
        assert results["frames"] == {"batch": _CUT["batch_frames"], "call": _CUT["call_frames"]}
        assert (results["pass"]["rows"], results["validation"]["rows"]) == (64, 32)
        assert results["pass"]["batches"] >= results["pass"]["calls"] >= 1, results["pass"]
        assert timed.settings["max_passes"] == max_passes and timed.settings["wall_s"] == wall_s
        base, per = seconds["preparation"] + seconds["scaling"], seconds["pass"] + seconds["validation"]
        estimate = results["estimate"]
        allowed = estimate["passes_the_cap_allows"]
        # The cap stops the training after the first pass at whose end its time is past the cap, and not before.
        assert allowed >= 1 and base + allowed * per > wall_s, (base, per, estimate)
        assert allowed == 1 or base + (allowed - 1) * per <= wall_s, (base, per, estimate)
        assert (estimate["passes"], estimate["stop"]) == (min(max_passes, allowed), stop), estimate
        assert estimate["minutes"] == pytest.approx((base + estimate["passes"] * per) / 60)
        assert estimate["rows_an_hour"] == pytest.approx(64 * 3600 / per)
        assert json.loads((timed.path / "results.json").read_text(encoding="utf-8")) == results
    # Nothing kept: no training, kept or stopped, and no posterior.
    assert store.list("fit") == [] and store.list("posterior") == []
    assert set_fit_state.kept_set_fits(store) == []
    assert len(store.list("diagnostic")) == 2


@pytest.mark.parametrize("wall_s, max_passes, allowed, passes, stop", [
    (55.0, 1000, 5, 5, "wall_clock"),     # the fifth pass ends at 60 s, the first past the cap
    (50.0, 1000, 5, 5, "wall_clock"),     # the fourth ends at 50 s, on the cap and not past it: one more runs
    (15.0, 1000, 1, 1, "wall_clock"),     # the first pass ends past the cap
    (5.0, 1000, 1, 1, "wall_clock"),      # the preparation alone is past it: one pass all the same
    (55.0, 3, 5, 3, "max_passes"),        # the most passes come first
    (55.0, 5, 5, 5, "wall_clock"),        # a tie: the training reads its clock before its count of passes
], ids=["past-the-cap", "on-the-cap", "first-pass-past", "preparation-past", "most-passes", "tie"])
def test_a_timings_estimate_runs_to_the_first_pass_past_the_cap(wall_s, max_passes, allowed, passes, stop):
    """A timing's estimate, from a preparation of 6 s, a scaling's simulation of 4 s, a pass of 8 s and its validation
    of 2 s: the training reads its clock after each pass, its preparation counted, and stops once it is past the cap,
    so the cap allows the passes up to the first that ends past it, one at least; the training runs those or the most
    passes, the fewer, and on a tie stops at the cap. Its minutes are the preparation, the scaling's simulation and each
    pass with its validation; its rows an hour a pass's rows over a pass with its validation."""
    seconds = {"preparation": 6.0, "scaling": 4.0, "pass": 8.0, "validation": 2.0}
    estimate, losses = set_training.timing_estimate(seconds, {"training": 1.5, "validation": -0.25}, wall_s=wall_s,
                                                     max_passes=max_passes, pass_rows=64)
    assert estimate == {"wall_s": wall_s, "max_passes": max_passes, "passes_the_cap_allows": allowed,
                        "passes": passes, "stop": stop, "minutes": (10.0 + 10.0 * passes) / 60,
                        "rows_an_hour": 64 * 3600 / 10.0}
    assert losses == {"training": 1.5, "validation": -0.25}
    json.dumps(estimate, allow_nan=False)


def test_a_timings_loss_that_is_not_finite_is_recorded_as_none_and_warned_about(caplog):
    """A timed pass's loss that is not finite, as when no row it read held a finite recording, is recorded as None and
    warned about, the other as it came; the estimate is the same."""
    seconds = {"preparation": 6.0, "scaling": 4.0, "pass": 8.0, "validation": 2.0}
    finite, _losses = set_training.timing_estimate(seconds, {"training": 1.5, "validation": 1.0}, wall_s=55.0,
                                                   max_passes=1000, pass_rows=64)
    for lost in (math.nan, math.inf, -math.inf):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="core.SBI.set_training"):
            estimate, losses = set_training.timing_estimate(seconds, {"training": 1.5, "validation": lost},
                                                            wall_s=55.0, max_passes=1000, pass_rows=64)
        assert losses == {"training": 1.5, "validation": None} and estimate == finite
        said = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
        assert len(said) == 1 and "validation loss is not finite" in said[0], said
        json.dumps(losses, allow_nan=False)


# Its frames: a training batch of 2^16 frames, two rows or so, and a call of 2^19, with which the rows this seed draws
# make four calls a pass, of five batches or more each.
_RESUMED = dict(batch_frames=2 ** 16, call_frames=2 ** 19)


@pytest.fixture(scope="module")
def stopped(cfg, tmp_path_factory):
    """A training stopped after its first pass, in batches of 2^16 frames and calls of 2^19, in a store of its own, the
    card's memory reading 8 MiB beside what the set call holds beside its parts: its kept training as listed then, and
    the encoder's state the fit kept after that pass; the same training never stopped; and the stopped one resumed, the
    card's memory then reading twice as much."""
    with use_store(ArtifactStore(tmp_path_factory.mktemp("set-resume"))) as store:
        with pytest.MonkeyPatch.context() as patch:
            prior, experiment = _prior(store, cfg), _experiment()
            beside = set_simulation.beside_bytes(len(experiment.family.entry_points))
            reading = (beside + 2 ** 23) // 4
            patch.setattr(memory, "sim_memory_budget_elements", lambda device, dtype: reading)
            save_pass = set_fit_state.SetFitSession.save_pass
            first = {}

            def stop_after_the_first(self, take):
                save_pass(self, take)
                if self.passes == 1:
                    first.update(take()[0]["encoder"])
                    raise KeyboardInterrupt

            with pytest.MonkeyPatch.context() as stopping:
                stopping.setattr(set_fit_state.SetFitSession, "save_pass", stop_after_the_first)
                with pytest.raises(KeyboardInterrupt) as stop:
                    set_training.train_sets(cfg, prior, experiment, seed=_SEED, name="resumed", **_RESUMED, **_TINY)
            note = stop.value.kept_fit
            (kept,) = set_fit_state.kept_set_fits(store)
            whole = set_training.train_sets(cfg, prior, experiment, seed=_SEED, name="whole", **_RESUMED, **_TINY)
            # The card's memory now reads otherwise, twice as much, where a measurement would give other frames (a
            # batch of 2^15, and a call of other batches): the resume, given neither, reads both from the kept fit.
            patch.setattr(memory, "sim_memory_budget_elements", lambda device, dtype: 2 * reading)
            resumed = set_training.train_sets(cfg, prior, experiment, seed=_SEED, name="resumed", resume_fit=kept.id,
                                              **_TINY)
        yield SimpleNamespace(store=store, note=note, kept=kept, first=first, whole=whole, resumed=resumed)


@pytest.mark.gpu
def test_a_training_stopped_after_a_pass_resumes_to_the_same_bits(stopped):
    note, kept, whole, resumed = stopped.note, stopped.kept, stopped.whole, stopped.resumed
    recorded = (_RESUMED["batch_frames"], _RESUMED["call_frames"])
    assert (note.passes, note.resumed) == (1, False)
    assert (kept.id, kept.can_resume, kept.passes) == (note.id, True, 1)
    held = kept.identity["settings"]
    assert (held["batch_frames"], held["call_frames"]) == recorded
    kernels = kept.identity["kernel"]
    assert set(kernels) == {"sources", "nvrtc", "driver"} and len(kernels["sources"]) >= 2, kernels
    calls = whole.manifest.body["training"]["calls"]
    # Each pass two calls or more, each of more than one batch.
    assert all(len(cut) >= 2 and min(cut) >= 2 for cut in calls), calls
    training, never_stopped = resumed.manifest.body["training"], whole.manifest.body["training"]
    assert (training["batch_frames"], training["call_frames"]) == recorded
    assert (training["resumed_fit"], training["passes"]) == (True, 2)
    assert training["calls"] == calls
    assert training["batches"] == never_stopped["batches"]
    _same_state(resumed.encoder, whole.encoder)
    _same_state(resumed.estimator, whole.estimator)
    assert training["best_validation_loss"] == never_stopped["best_validation_loss"]
    # The best state put back may be the first pass's: the histories show the resumed pass is the one the training that
    # never stopped made, its losses, the rows and recordings it left out and the time scales it drew again.
    for part in ("losses", "dropped", "time_scales_redrawn"):
        assert training[part] == never_stopped[part], (part, training[part], never_stopped[part])
    assert set_fit_state.kept_set_fits(stopped.store) == []


@pytest.mark.gpu
def test_a_resumed_training_keeps_the_range_bit_for_bit(stopped):
    """The range the training read is kept with its fit after the first pass and put back by the resume: the resumed
    posterior's equals the one never stopped, bit for bit; it holds the first pass's, and the second pass widened
    it."""
    resumed, whole = stopped.resumed.encoder, stopped.whole.encoder
    lo, hi = resumed.seen_lo.cpu(), resumed.seen_hi.cpu()
    assert torch.equal(lo, whole.seen_lo.cpu()) and torch.equal(hi, whole.seen_hi.cpu())
    first_lo, first_hi = stopped.first["seen_lo"], stopped.first["seen_hi"]
    assert bool(torch.isfinite(first_lo).any()) and bool(torch.isfinite(first_hi).any())
    assert bool((lo <= first_lo).all()) and bool((hi >= first_hi).all())
    assert not (torch.equal(lo, first_lo) and torch.equal(hi, first_hi))


@pytest.fixture(scope="module")
def two_variables(cfg, tmp_path_factory):
    """Trainings of the development experiment of two variables, x and p, given no choice of sets, at a pass of 64 rows,
    a validation of 32 and two passes, in calls of 2^19 frames and batches of 2^17, in a store of their own: one
    stopped after its first pass, its kept training as listed then; the same training never stopped; and the stopped
    one resumed."""
    with use_store(ArtifactStore(tmp_path_factory.mktemp("set-two"))) as store:
        prior, experiment = _prior(store, cfg), _two_experiment()
        save_pass = set_fit_state.SetFitSession.save_pass

        def stop_after_the_first(self, take):
            save_pass(self, take)
            if self.passes == 1:
                raise KeyboardInterrupt

        with pytest.MonkeyPatch.context() as stopping:
            stopping.setattr(set_fit_state.SetFitSession, "save_pass", stop_after_the_first)
            with pytest.raises(KeyboardInterrupt):
                set_training.train_sets(cfg, prior, experiment, seed=_SEED, name="resumed", **_CUT, **_TINY)
        (kept,) = set_fit_state.kept_set_fits(store)
        whole = set_training.train_sets(cfg, prior, experiment, seed=_SEED, name="whole", **_CUT, **_TINY)
        resumed = set_training.train_sets(cfg, prior, experiment, seed=_SEED, name="resumed", resume_fit=kept.id,
                                          **_TINY)
        yield SimpleNamespace(store=store, prior=prior, experiment=experiment, kept=kept, whole=whole,
                              resumed=resumed)


@pytest.mark.gpu
def test_a_tiny_training_of_two_variables_writes_its_posterior_and_loads_it_back(two_variables, cfg):
    """A training of x and p, given no choice of sets, reads the generic set on each and the between set on the pair;
    its posterior's record holds both variables, the chance each is kept, the sets and an encoder of two variables, and
    loads back whole: its encoder and flow, its z-scoring, its scaling, of the 167 numbers and each variable's offset
    and log scale, and its element spread. The frames measured for its encoder on the card are a batch of a power of
    two and a call of whole batches."""
    loaded = two_variables.whole
    body = loaded.manifest.body
    held = body["conditioning"]
    assert [one["name"] for one in held["sets"]] == ["generic", "between"]
    assert [channel["name"] for channel in held["experiment"]["channels"]] == ["x", "p"]
    assert held["experiment"]["family"]["keep"] == {"x": 1.0, "p": 0.5}
    assert (held["encoder"]["n_variables"], held["encoder"]["variables"]) == (2, ["x", "p"])
    assert held["encoder"]["n_numbers"] == 2 * 73 + 19 + 2
    assert body["training"]["passes"] == 2 and set_fit_state.kept_set_fits(two_variables.store) == []
    again = set_records.load_set_posterior(two_variables.store, cfg, loaded.id)
    assert (again.encoder.n_variables, again.encoder.variables) == (2, ("x", "p"))
    assert {"variable:x", "variable:p", "numbers:between@x-p", "presence"} <= set(again.encoder.parts)
    _same_state(again.encoder, loaded.encoder)
    _same_state(again.estimator, loaded.estimator)
    for name in ("theta_mean", "theta_std"):
        assert torch.equal(getattr(again, name), getattr(loaded, name))
    assert tuple(again.scaling.mean.shape) == (2 * 73 + 19 + 2 + 4,)
    assert again.family == two_variables.experiment.family
    assert loaded.spread is not None and torch.equal(again.spread.precision, loaded.spread.precision)
    family = two_variables.experiment.family
    grid = design_draws.length_grid(family.length, two_variables.experiment.frame_interval)
    card = torch.device("cuda")
    encoder, estimator = copy.deepcopy(again.encoder).to(card), copy.deepcopy(again.estimator).to(card)
    batch, call = set_training.measured_frames(encoder, estimator, family, grid, n_params=int(again.theta_mean.numel()),
                                               card=card)
    assert batch == 2 ** int(math.log2(batch)) and call % batch == 0 and call >= batch, (batch, call)


@pytest.mark.gpu
def test_a_tiny_training_of_two_variables_resumes_to_the_same_bits(two_variables):
    """A training of x and p stopped after its first pass resumes to the same bits as the one never stopped: its
    networks, its range read, its losses, the rows and recordings it left out and the time scales it drew again."""
    kept, whole, resumed = two_variables.kept, two_variables.whole, two_variables.resumed
    assert (kept.can_resume, kept.passes) == (True, 1)
    assert kept.identity["family"]["family"]["keep"] == {"x": 1.0, "p": 0.5}
    training, never_stopped = resumed.manifest.body["training"], whole.manifest.body["training"]
    assert (training["resumed_fit"], training["passes"]) == (True, 2)
    _same_state(resumed.encoder, whole.encoder)
    _same_state(resumed.estimator, whole.estimator)
    for part in ("losses", "dropped", "time_scales_redrawn", "batches", "calls"):
        assert training[part] == never_stopped[part], (part, training[part], never_stopped[part])


@pytest.mark.gpu
def test_a_row_with_no_finite_recording_is_left_out_and_counted(cfg, store, monkeypatch):
    simulate = set_simulation.SetSimulator.simulate
    blanked = {"recordings": 0, "rows": 0}

    def blanking(self, nd, rescale, designs, *, key, noise_key, rng):
        """The batch as simulated, its first row's every recording and one of its second row's made not finite."""
        batch = simulate(self, nd, rescale, designs, key=key, noise_key=noise_key, rng=rng)
        second = int(designs.present[1].sum()) if batch.rows > 1 else 0
        groups = []
        for group in batch.groups:
            gone = group.row == 0
            if second >= 2:
                (slot, *_rest) = designs.present[1].nonzero().flatten().tolist()
                gone = gone | ((group.row == 1) & (group.slot == slot))
            finite = group.finite & ~gone.to(group.finite.device)
            groups.append(replace(group, finite=finite))
        lost = sum(int((~group.finite).sum()) for group in groups)
        readable = torch.zeros(batch.rows, dtype=torch.bool)
        for group in groups:
            readable[group.row[group.finite].cpu()] = True
        blanked["recordings"] += lost
        blanked["rows"] += int((~readable).sum())
        return replace(batch, groups=tuple(groups))

    trained = {"rows": 0}
    build_flow = hybrid_training.build_flow

    def counting(*args, **kwargs):
        estimator = build_flow(*args, **kwargs)
        loss = estimator.loss

        def counted(theta, condition):
            if torch.is_grad_enabled():
                trained["rows"] += int(theta.shape[0])
            return loss(theta, condition)

        estimator.loss = counted
        return estimator

    monkeypatch.setattr(set_simulation.SetSimulator, "simulate", blanking)
    monkeypatch.setattr(hybrid_training, "build_flow", counting)
    loaded = set_training.train_sets(cfg, _prior(store, cfg), _experiment(), seed=_SEED, **_TINY, **_CUT)
    training = loaded.manifest.body["training"]
    dropped, calls = training["dropped"], training["calls"]
    # Every simulation call is counted once by the training, across the batches it was cut into: the first pass's at
    # its preparation and again to train on, and the validation's once a pass and once more for the element spread,
    # beside the second pass's.
    passes = training["passes"]
    for what in ("recordings", "rows"):
        each = dropped[what]
        assert blanked[what] == 2 * each[0] + each[1] + (passes + 1) * dropped["validation_" + what], (what, dropped)
    # A call's first row is left out whole: each pass left out a row at least for each of its calls.
    assert all(len(cut) >= 2 for cut in calls), calls
    assert all(rows >= len(cut) for rows, cut in zip(dropped["rows"], calls)), (dropped, calls)
    assert dropped["validation_rows"] >= 1
    assert trained["rows"] == passes * 64 - sum(dropped["rows"])


# ── a kept set training, by hand ─────────────────────────────────────────────────────────────────────────────────────
def _identity(cfg, prior, experiment):
    return set_training.fit_identity(cfg, prior, experiment, sets=(("generic", None),), learned=True, seed=_SEED,
                                     batch_frames=4096, **_TINY)


# The kernels a kept training records, made up: its two layouts' sources, NVRTC's version and the card's driver's.
_KERNEL = {"sources": ["a" * 64, "b" * 64], "nvrtc": "13.0", "driver": "610.88"}


def _kept_set_fit(store, cfg, prior, experiment, *, network: str = "0" * 16, kernel: "dict | None" = None) -> str:
    """A kept set training of ``prior`` and ``experiment``, stopped after its first pass, as the trainer keeps one: its
    networks of the shape ``network`` and its kernels ``kernel`` (``_KERNEL`` when None)."""
    identity = _identity(cfg, prior, experiment)
    session = set_fit_state.SetFitSession(
        store, identity={**{k: v for k, v in identity.items() if k != "settings"},
                         "kernel": _KERNEL if kernel is None else kernel},
        region=None, posterior_name="", note="", cfg=cfg, config={}, parents={"prior": prior.id}, fingerprints={})
    summary = {"training_loss": [1.0], "validation_loss": [1.0], "epoch_durations_sec": [1.0]}
    session.save_pass(lambda: ({"passes": 1, "summary": summary},
                               {"settings": identity["settings"], "network": network, "started": time.time()}))
    session.stopped(KeyboardInterrupt())
    (kept,) = set_fit_state.kept_set_fits(store)
    assert kept.can_resume, kept.why_not
    return kept.id


@pytest.fixture
def nothing_built(monkeypatch):
    """A training that builds a network or prepares the card fails the test."""
    def built(*_args, **_kwargs):
        raise AssertionError("a network was built or the card prepared")

    monkeypatch.setattr(set_simulation.SetSimulator, "__init__", built)
    monkeypatch.setattr(hybrid_training, "build_flow", built)


def _refused_resume(cfg, store, prior, experiment, kept: str) -> str:
    with pytest.raises(Refusal) as refused:
        set_training.train_sets(cfg, prior, experiment, seed=_SEED, batch_frames=4096, resume_fit=kept, **_TINY)
    assert refused.value.field == "resume_fit"
    assert kept in str(refused.value)
    # The kept training is as it was, and nothing was written.
    (listed,) = set_fit_state.kept_set_fits(store)
    assert (listed.id, listed.passes, listed.state) == (kept, 1, "kept when stopped")
    assert [row for row in store.list("posterior") if row.complete] == []
    return str(refused.value)


def test_a_resume_refuses_a_changed_code_digest(cfg, store, monkeypatch, nothing_built):
    prior, experiment = _prior(store, cfg), _experiment()
    kept = _kept_set_fit(store, cfg, prior, experiment)
    changed = {name: "0" * 16 for name in set_fit_state.SET_FIT_CODE}
    monkeypatch.setattr(set_fit_state, "present_code", lambda: dict(changed))
    said = _refused_resume(cfg, store, prior, experiment, kept)
    assert "code" in said, said


def test_a_resume_refuses_a_different_family(cfg, store, nothing_built):
    prior = _prior(store, cfg)
    kept = _kept_set_fit(store, cfg, prior, _experiment(1.0, 2.0))
    said = _refused_resume(cfg, store, prior, _experiment(1.0, 3.0), kept)
    assert "family" in said, said


def test_a_resume_refuses_a_different_prior(cfg, store, nothing_built):
    prior, other = _prior(store, cfg), _prior(store, cfg, seed=1, name="q")
    kept = _kept_set_fit(store, cfg, prior, _experiment())
    said = _refused_resume(cfg, store, other, _experiment(), kept)
    assert "prior" in said, said


def test_a_resume_refuses_the_kinds_of_component_holding_their_settings_in_another_order(cfg, store, monkeypatch,
                                                                                       nothing_built):
    """The family's part of the identity holds each kind of component with its settings, in the order the design draws
    read them; another order of the kinds, or of a kind's settings, is another family."""
    prior, experiment = _prior(store, cfg), _experiment()
    held = _identity(cfg, prior, experiment)["family"]["component_settings"]
    assert held == [[kind, list(names)] for kind, names in experiments.SETTINGS.items()]
    kept = _kept_set_fit(store, cfg, prior, experiment)
    monkeypatch.setattr(experiments, "SETTINGS", dict(reversed(list(experiments.SETTINGS.items()))))
    said = _refused_resume(cfg, store, prior, experiment, kept)
    assert "family" in said and "component_settings" in said, said


@pytest.mark.parametrize("change, said", [
    (dict(sources=["a" * 64, "c" * 64]), "its simulation kernel for recordings of 1 component at an entry point"),
    (dict(sources=["c" * 64, "b" * 64]), "its simulation kernel for spontaneous recordings"),
    (dict(sources=["a" * 64]), "2 simulation kernels when it was kept, and 1 now"),
    (dict(nvrtc="13.1"), "compiled by NVRTC 13.0 when it was kept, and NVRTC is 13.1 now"),
], ids=["a-driven-layout", "the-spontaneous-layout", "fewer-layouts", "nvrtc"])
def test_a_resume_whose_kernels_or_compiler_differ_is_refused_naming_what_changed(change, said):
    """A resumed training's kernels are held to the ones it was kept with, as its networks' shape is: a layout of
    another source, another count of layouts, or kernels compiled by another NVRTC make it one that cannot be resumed,
    naming what changed."""
    with pytest.raises(fit_state.FitMismatch) as mismatch:
        set_training._hold_to_the_kept_kernels(_KERNEL, {**_KERNEL, **change})
    assert said in str(mismatch.value), str(mismatch.value)


@pytest.mark.parametrize("kept", [None, {}, {"nvrtc": "13.0", "driver": "610.88"}, {**_KERNEL, "sources": None}],
                         ids=["no-record", "an-empty-record", "no-sources", "sources-not-a-list"])
def test_a_kept_training_without_its_kernels_record_is_refused_saying_so(kept):
    """A kept training whose record holds no list of the kernels it was trained with cannot be held to them: it is
    refused as one kept without that record, not as one trained with no kernel."""
    with pytest.raises(fit_state.FitMismatch) as mismatch:
        set_training._hold_to_the_kept_kernels(kept, dict(_KERNEL))
    said = str(mismatch.value)
    assert "kept without a record of the simulation kernels it was trained with" in said, said
    assert "0 simulation kernels" not in said, said


def test_a_resume_under_another_driver_is_warned_and_goes_on(caplog):
    caplog.set_level(logging.INFO, logger="core")
    set_training._hold_to_the_kept_kernels(_KERNEL, dict(_KERNEL))
    assert [record for record in caplog.records if record.levelno >= logging.WARNING] == []
    set_training._hold_to_the_kept_kernels(_KERNEL, {**_KERNEL, "driver": "611.02"})
    warned = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warned) == 1 and "610.88" in warned[0] and "611.02" in warned[0], warned


class _Reached(Exception):
    """The preparation of a resumed training went past the check of its kernels."""


@pytest.mark.gpu
@pytest.mark.parametrize("change, said", [
    (dict(sources=["0" * 64]), "simulation kernel"),
    (dict(nvrtc="1.0"), "NVRTC 1.0"),
    (dict(driver="1.0"), None),
], ids=["kernel", "nvrtc", "driver"])
def test_a_resume_is_held_to_the_kernels_it_was_kept_with_once_they_are_built(cfg, store, monkeypatch, caplog,
                                                                            change, said):
    """A kept training whose networks are of the shape a resume builds: once the set simulation call is built, a kernel
    of another source, or NVRTC of another version, is refused under the kept training, which is marked as one that
    cannot be resumed; another driver is warned about, and the preparation goes on (to the frames' measurement, stopped
    there), the kept training left as it was. The kernels recorded are each layout's source the call built, NVRTC's
    version and the driver's."""
    prior, experiment = _prior(store, cfg), _experiment()
    card = torch.device("cuda")
    n_params = len(cfg.params_dict) + len(cfg.rescale_params)
    network = fit_state.network_digest(torch.nn.ModuleDict(dict(zip(("encoder", "estimator"),
                                                                    _networks(experiment, n_params, card)))))
    simulator = set_simulation.SetSimulator(registry.get(_NAME), experiment, rescale_idx=cfg.rescale_idx,
                                            tokens=cfg.units_dict, t_scale_hi=cfg.t_scale_bounds[1],
                                            chosen=_GENERIC, device=card)
    try:
        built = set_training.kernel_identity(simulator)
        sources = simulator.kernel_sources()
    finally:
        simulator.statistics.drop()
    # A layout for spontaneous recordings, and one for each count of components up to the most at one entry point that
    # the family draws or the experiment's own tone holds; the first the mixed-clock kernel itself.
    assert built["sources"] == [hashlib.sha256(source.encode()).hexdigest() for source in sources]
    assert len(sources) == max(experiment.family.components[1], 1) + 1 and len(set(sources)) == len(sources)
    compiled = registry.get(_NAME).compiled
    assert sources[0] == fused.build(compiled, [(c.name, c.expr) for c in experiment.channels],
                                     corrected=not compiled.self_dependent_noise, mixed=True).source
    assert built["nvrtc"] == nvrtc.version() and built["nvrtc"].count(".") == 1
    assert built["driver"] == nvrtc.driver_version()
    kept = _kept_set_fit(store, cfg, prior, experiment, network=network, kernel={**built, **change})

    def reached(*_args, **_kwargs):
        raise _Reached

    monkeypatch.setattr(set_training, "measured_frames", reached)
    caplog.set_level(logging.INFO, logger="core")
    if said is None:
        with pytest.raises(_Reached):
            set_training.train_sets(cfg, prior, experiment, seed=_SEED, batch_frames=4096, resume_fit=kept, **_TINY)
        warned = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
        assert len(warned) == 1 and "driver" in warned[0] and "1.0" in warned[0], warned
        assert set_fit_state.kept_set_fit(store, kept).can_resume
        return
    with pytest.raises(Refusal) as refused:
        set_training.train_sets(cfg, prior, experiment, seed=_SEED, batch_frames=4096, resume_fit=kept, **_TINY)
    assert refused.value.field == "resume_fit" and kept in str(refused.value), str(refused.value)
    assert said in str(refused.value), str(refused.value)
    (listed,) = set_fit_state.kept_set_fits(store)
    assert listed.id == kept and not listed.can_resume and said in listed.why_not, listed.why_not


@pytest.mark.parametrize("knobs, field, said", [
    (dict(pass_rows=0), "pass_rows", "0"),
    (dict(validation_rows=-1), "validation_rows", "-1"),
    (dict(batch_frames=1.5), "batch_frames", "1.5"),
    (dict(call_frames=0), "call_frames", "0"),
    (dict(max_passes=0), "max_passes", "0"),
    (dict(wall_s=-60.0), "wall_s", "-60"),
    (dict(sets=(("generic", ("no_such_number",)),)), "sets", "no_such_number"),
    (dict(sets=(("no_such_set", None),)), "sets", "no_such_set"),
    (dict(sets=(), learned=False), "learned", "nothing to read"),
], ids=["pass-rows", "validation-rows", "batch-frames", "call-frames", "max-passes", "wall-clock", "unknown-number",
        "unknown-set", "nothing-to-read"])
def test_each_knob_of_the_trainer_is_refused_under_its_own_key_before_anything_runs(cfg, store, nothing_built, knobs,
                                                                                    field, said):
    """A knob that is not one of its kind, a statistic set or a number of one the trainer does not know, and a choice
    with nothing to read are each refused under the key its own setting answers, before anything is built or
    written."""
    prior = _prior(store, cfg)
    with pytest.raises(Refusal) as refused:
        set_training.train_sets(cfg, prior, _experiment(), **{"seed": _SEED, **_TINY, **knobs})
    assert refused.value.field == field, (refused.value.field, str(refused.value))
    assert said in str(refused.value), str(refused.value)
    assert [row for row in store.list("posterior")] == [] and [row for row in store.list("fit")] == []


def test_a_malformed_device_is_refused_naming_the_device(store, nothing_built):
    """A device named as no device can be, ``cuda:x``, is refused under the device, the name given said, wherever a
    stage of sets of recordings reads the device it is handed: the trainer's training and its timing, the averaged
    training, the narrowing round, the calibration and the drawing and simulation it is made of, the pass rule, a cell
    simulated at a design, the predictive check and its draws, the step check, the input use and the card test of sets
    of recordings. Each before anything else of it is read, built or written."""
    from core.SBI import set_average, set_calibration, set_checks, set_inference, set_pass_rule, set_predictive
    from core.SBI import set_rounds
    from core.tool import sets as tool_sets
    bad = "cuda:x"
    # A box of thirteen parameters, which a round of its default directions reads before its device.
    box = SimpleNamespace(params_dict={f"p{k}": (1.0, (0.0, 2.0)) for k in range(10)},
                          rescale_params={f"r{k}": (1.0, (0.0, 2.0)) for k in range(3)})
    sites = {
        "train_sets": lambda: set_training.train_sets(None, None, None, seed=_SEED, device=bad),
        "time_sets": lambda: set_training.time_sets(None, None, None, seed=_SEED, device=bad),
        "train_averaged_sets": lambda: set_average.train_averaged_sets(None, None, None, seed=_SEED, device=bad),
        "round_sets": lambda: set_rounds.round_sets(box, None, None, None, seed=_SEED, device=bad),
        "calibrate_sets": lambda: set_calibration.calibrate_sets(None, None, None, device=bad),
        "drawn_observations": lambda: set_calibration.drawn_observations(None, None, None, None, count=1, name="x",
                                                                         seed=_SEED, device=bad),
        "simulated_at": lambda: set_calibration.simulated_at(None, None, None, device=bad),
        "pass_rule_sets": lambda: set_pass_rule.pass_rule_sets(None, None, device=bad),
        "infer_cell_sets": lambda: set_inference.infer_cell_sets(None, None, None, None, device=bad),
        "predictive_check_sets": lambda: set_predictive.predictive_check_sets(None, None, design=object(), device=bad),
        "Draws": lambda: set_predictive.Draws(None, None, None, None, count=1, seed=_SEED, device=bad),
        "step_check_sets": lambda: set_checks.step_check_sets(None, None, None, device=bad),
        "input_use_sets": lambda: set_checks.input_use_sets(None, None, device=bad),
        "smoke_sets": lambda: tool_sets.smoke_sets(None, None, device=bad, store=store),
    }
    for site, call in sites.items():
        with pytest.raises(Refusal) as refused:
            call()
        assert refused.value.field == "device", (site, refused.value.field, str(refused.value))
        assert repr(bad) in str(refused.value), (site, str(refused.value))
    assert [row for row in store.list("posterior")] == [] and [row for row in store.list("fit")] == []


def test_a_family_too_short_for_its_readers_is_refused_before_anything_runs(cfg, store, nothing_built):
    prior = _prior(store, cfg)
    # 400 frames, fewer than the learned part's spectrogram reads; 2, fewer than the generic set reads.
    for (lo, hi), learned, fewest in (((0.4, 0.5), True, "513"), ((0.002, 0.003), False, "4")):
        with pytest.raises(Refusal) as refused:
            set_training.train_sets(cfg, prior, _experiment(lo, hi), learned=learned, seed=_SEED, **_TINY)
        assert refused.value.field == "experiment"
        assert fewest in str(refused.value), str(refused.value)
    assert [row for row in store.list("posterior")] == [] and [row for row in store.list("fit")] == []


def test_a_family_few_time_scales_let_run_inside_the_guard_is_refused_before_anything_runs(cfg, store, nothing_built):
    """A family of recordings up to 9,000 s at frames of 1 ms: only a time scale within a millionth of the box's
    longest, 40 ms, takes its longest recording, of 9,000,000 frames, inside the fine-step guard, at one fine step a
    frame, and the box's longest takes it inside, so the check at the box's longest time scale lets it by; but next to
    none of the time scales drawn from the box does, and some row of a pass would run through its rounds of time scales
    drawn again with none inside: refused under the experiment, the share said, before anything is built. Up to 8,000
    s, every time scale from about 20 ms does, at two fine steps a frame, about a fifth of the box's drawn
    log-uniformly; up to 2 s, every one: neither is refused."""
    prior = _prior(store, cfg)
    long = _experiment(1.0, 9000.0)
    with pytest.raises(Refusal) as refused:
        set_training.train_sets(cfg, prior, long, seed=_SEED, **_TINY)
    assert refused.value.field == "experiment"
    share = _draws(cfg, prior, long).inside_share(_CPU)
    assert share < 1e-4, share
    said = str(refused.value)
    assert f"{share:.2%}" in said and "9,000,000 frames" in said, said
    assert [row for row in store.list("posterior")] == [] and [row for row in store.list("fit")] == []
    rows = _TINY["pass_rows"] + _TINY["validation_rows"]
    for hi, least in ((8000.0, 0.15), (2.0, 1.0)):
        experiment = _experiment(1.0, hi)
        assert _draws(cfg, prior, experiment).inside_share(_CPU) >= least
        grid, *_clock = set_training._refuse_what_cannot_train(cfg, prior, experiment, True, registry.get(_NAME),
                                                               rows=rows)
        assert grid[-1] == round(hi * 1000)


def test_the_share_of_the_prior_the_redraw_cuts_is_said_once_when_the_training_is_prepared(cfg, store, caplog):
    """The time scales that would take the family's longest recording past the fine-step guard are drawn again in a row
    of that recording, so the prior the training draws from is cut by up to their share: said once, as the training is
    prepared. Up to 8,000 s about four fifths of the box's are; up to 2 s, none."""
    prior = _prior(store, cfg)
    rows = _TINY["pass_rows"] + _TINY["validation_rows"]
    caplog.set_level(logging.INFO, logger="core")
    for hi in (8000.0, 2.0):
        experiment = _experiment(1.0, hi)
        cut = 1.0 - _draws(cfg, prior, experiment).inside_share(_CPU)
        caplog.clear()
        set_training._refuse_what_cannot_train(cfg, prior, experiment, True, registry.get(_NAME), rows=rows)
        said = [record.getMessage() for record in caplog.records if "fine-step guard" in record.getMessage()]
        assert len(said) == 1, said
        assert f"{cut:.2%} of the time scales" in said[0] and f"{round(hi * 1000):,} frames" in said[0], said


def test_a_room_that_cannot_hold_a_training_batch_of_the_familys_longest_row_is_refused(monkeypatch):
    """The frames measured on the processor, the encoder's and the flow's forward and backward standing in as a fixed
    part of 3 MiB and 2,000 bytes a frame: where the memory limit leaves 1 KiB less than a training batch of the
    family's longest row needs, its step, times 1.25, its copy of its recordings and its call's results, the
    measurement is refused under the device, the room and the need said; where it leaves 1 MiB more, it plans, a call
    holding the room's results beside a batch of that row. The step is measured on the family's shortest recordings
    read beside one padded as far as the encoder pads any recording of the family's lengths, and on them alone without
    the learned part. The development family cut to 1 to 2 s draws rows of 32 recordings at most, so that its longest
    row is 32 recordings of 2 s; a family whose ranges give 8 recordings at most, whatever its range of recordings in
    all says, rows of 8."""
    experiment = _experiment()
    family, entries = experiment.family, len(experiment.family.entry_points)
    grid = design_draws.length_grid(family.length, experiment.frame_interval)
    fixed, share = 3 * 2 ** 20, 2_000
    handed = []

    def peak(_encoder, _estimator, _family, frames, count, _n_params, _card, beside=None):
        handed.append((frames, beside))
        return fixed + share * frames * count

    monkeypatch.setattr(set_training, "_peak", peak)
    encoder = SimpleNamespace(n_numbers=3, learned=True, n_variables=1)
    padded = _padded(grid)
    assert padded > grid[0], padded
    longest = 32 * grid[-1]
    results = 4 * (1 + entries) + (4 * encoder.n_numbers + 25) / grid[0]
    each = set_training.MARGIN * share + results
    need = set_training.MARGIN * fixed + (each + results) * longest
    beside = set_simulation.beside_bytes(entries)
    for room in (int(need) - 2 ** 10, int(need) + 2 ** 20):
        reading = (beside + room) // 4
        monkeypatch.setattr(memory, "sim_memory_budget_elements", lambda device, dtype: reading)
        held = 4 * reading - beside
        if held < need:
            with pytest.raises(Refusal) as refused:
                set_training.measured_frames(encoder, None, family, grid, n_params=8, card=_CPU)
            assert refused.value.field == "device"
            said = str(refused.value)
            assert f"{need / 2 ** 20:,.1f} MiB" in said and f"{held / 2 ** 20:,.1f} MiB" in said, said
            assert f"{longest:,} frames" in said, said
        else:
            batch, call = set_training.measured_frames(encoder, None, family, grid, n_params=8, card=_CPU)
            assert batch < longest <= call and call % batch == 0, (batch, call)
            assert set_training.MARGIN * fixed + each * longest + results * call <= held, (batch, call)
    assert handed and set(handed) == {(grid[0], padded)}, handed
    handed.clear()
    set_training.measured_frames(SimpleNamespace(n_numbers=3, learned=False, n_variables=1), None, family, grid,
                                 n_params=8, card=_CPU)
    assert handed and set(handed) == {(grid[0], None)}, handed
    assert set_training.longest_row(family, grid) == longest
    few = replace(family, spontaneous=(0, 2), conditions=(0, 3), repeats=(1, 2), recordings=(1, 40))
    assert set_training.longest_row(few, grid) == 8 * grid[-1]


def test_the_recording_the_step_is_measured_beside_is_padded_in_whole_frames(monkeypatch):
    """The recording the step is measured beside is padded as far as the encoder pads any recording of the family's
    lengths, counted in whole frames: at lengths of 515 and 592 frames, read in one run, the shortest is padded to 592,
    where the padding's ratio times its length in floating point falls a frame short, at 591."""
    grid = (515, 592)
    assert set_encoder.read_buckets(grid) == (grid,)
    assert math.floor(grid[0] * set_encoder.read_padding(grid)) == 591
    handed = []

    def peak(_encoder, _estimator, _family, frames, count, _n_params, _card, beside=None):
        handed.append((frames, beside))
        return 2 ** 20 + 2_000 * frames * count

    monkeypatch.setattr(set_training, "_peak", peak)
    monkeypatch.setattr(memory, "sim_memory_budget_elements", lambda device, dtype: 2 ** 32)
    set_training.measured_frames(SimpleNamespace(n_numbers=3, learned=True, n_variables=1), None, _experiment().family,
                                 grid, n_params=8, card=_CPU)
    assert handed and set(handed) == {(515, 592)}, handed


#: The frames ``measured_frames`` gave an encoder of the generic set's 73 numbers, with the learned part and without, for
#: the development family cut to 1 to 2 s, the forward and backward standing in as 3 MiB and 2,000 bytes a frame and the
#: memory budget reading 2^30 elements: read before an encoder read several variables.
_ONE_VARIABLE_FRAMES = (262_144, 115_605_504)


def test_the_memory_measured_for_one_variable_is_the_same_frames(monkeypatch):
    """The frames a training batch and a simulation call hold, measured on the processor, the forward and backward
    standing in as a fixed part of 3 MiB and 2,000 bytes a frame and the memory budget reading 2^30 elements: for an
    encoder of one variable, those measured before several variables were read (frozen here), with the learned part and
    without; for one of x and p, the room what the set call holds beside its parts for two variables leaves, and each
    frame's results two traces and the drive's track, each recording's numbers, row, slot and finiteness, and each
    variable's offset, log scale and whether it is kept."""
    experiment = _experiment()
    family, entries = experiment.family, len(experiment.family.entry_points)
    grid = design_draws.length_grid(family.length, experiment.frame_interval)
    fixed, share = 3 * 2 ** 20, 2_000
    monkeypatch.setattr(set_training, "_peak", lambda _encoder, _estimator, _family, frames, count, _n_params, _card,
                        beside=None: fixed + share * frames * count)
    monkeypatch.setattr(memory, "sim_memory_budget_elements", lambda device, dtype: 2 ** 30)
    for learned in (True, False):
        encoder = SimpleNamespace(n_numbers=73, learned=learned, n_variables=1)
        assert set_training.measured_frames(encoder, None, family, grid, n_params=24,
                                            card=_CPU) == _ONE_VARIABLE_FRAMES, learned
    n_numbers = 2 * 73 + 19 + 2
    two = SimpleNamespace(n_numbers=n_numbers, learned=True, n_variables=2)
    room = 4 * 2 ** 30 - set_simulation.beside_bytes(entries, 2)
    results = 4 * (2 + entries) + (4 * n_numbers + 2 * 9 + 17) / grid[0]
    each = set_training.MARGIN * share + results
    batch = 2 ** int(math.floor(math.log2((set_training.BATCH_SHARE * room - set_training.MARGIN * fixed) / each)))
    longest = set_training.longest_row(family, grid)
    batches = int((room - set_training.MARGIN * fixed - each * max(batch, longest)) // (results * batch))
    assert set_training.measured_frames(two, None, family, grid, n_params=24, card=_CPU) == (batch, batches * batch)


def _counting_draws(family, grid, generator):
    """A draw of rows a chunk at a time, each row's one parameter its place among every row drawn; and the chunks
    drawn."""
    drawn = []

    def draw():
        first = len(drawn) * set_training.CHUNK_ROWS
        rows = set_training.CHUNK_ROWS
        made = set_training.Rows(theta=torch.arange(first, first + rows, dtype=torch.float32)[:, None],
                                 nd=torch.zeros(rows, 1), rescale=torch.zeros(rows, 1),
                                 designs=design_draws.draw_designs(family, rows, generator, grid))
        drawn.append(made)
        return made

    return draw, drawn


def _within(parts, budget: int, least) -> None:
    """Each of ``parts`` (rows in their order) holds ``budget`` frames at most, or ``least(part)`` rows; and none but
    the last is shorter than it may be: with the next part's first row it would hold more."""
    for part, after in zip(parts, parts[1:]):
        held = int(part.frames().sum())
        assert held <= budget or part.count == least(part), (held, part.count)
        assert held + int(after.frames()[0]) > budget, (held, budget)
    assert int(parts[-1].frames().sum()) <= budget or parts[-1].count == least(parts[-1])


def test_calls_and_batches_hold_their_frames_and_a_pass_its_rows():
    family = _experiment().family
    grid = design_draws.length_grid(family.length, 1e-3)
    draw, drawn = _counting_draws(family, grid, torch.Generator().manual_seed(3))
    call_frames, batch_frames = 400_000, 90_000
    for _pass in range(2):
        start = len(drawn) * set_training.CHUNK_ROWS
        calls = list(set_training.pass_calls(draw, 300, call_frames, batch_frames))
        assert sum(call.count for call in calls) == 300 and len(calls) >= 3, [call.count for call in calls]
        # The rows in the order drawn, a pass starting at the first row of the first chunk it drew.
        order = torch.cat([call.theta[:, 0] for call in calls])
        assert torch.equal(order, torch.arange(start, start + 300, dtype=torch.float32))
        # Each call within its frames, the rows of a batch at least; and each cut, in its order, into batches within
        # theirs, a row at least.
        _within(calls, call_frames,
                lambda call: set_training.batch_length(call.frames(), batch_frames, call.count))
        for call in calls:
            batches = set_training.split_batches(call, batch_frames)
            assert torch.equal(torch.cat([batch.theta[:, 0] for batch in batches]), call.theta[:, 0])
            _within(batches, batch_frames, lambda batch: 1)
        assert min(len(set_training.split_batches(call, batch_frames)) for call in calls[:-1]) >= 2
    # A call's frames under a batch's: each call the rows of one batch.
    calls = list(set_training.pass_calls(draw, 100, 20_000, batch_frames))
    assert sum(call.count for call in calls) == 100
    assert [len(set_training.split_batches(call, batch_frames)) for call in calls] == [1] * len(calls)
    _within(calls, batch_frames, lambda call: 1)
    # A row alone past the budget is a batch of its own.
    assert set_training.batch_length(torch.tensor([5, 3, 2]), 4, 10) == 1
    assert set_training.batch_length(torch.tensor([1, 3, 2]), 4, 10) == 2
    assert set_training.batch_length(torch.tensor([1, 1, 1]), 4, 2) == 2


def _processor_training(cfg, store, *, pass_rows: int, validation_rows: int, batch_frames: int, call_frames: int):
    """A set training of the development family cut to 1 to 2 s on the processor, its frames given, one pass, its
    generators made and nothing else prepared: no networks, no simulation call and no validation set."""
    experiment = _experiment()
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    knobs = set_training.resolved_knobs(wall_s=None, pass_rows=pass_rows, validation_rows=validation_rows,
                                        batch_frames=batch_frames, call_frames=call_frames, max_passes=1)
    training = set_training._Training(cfg=cfg, prior=_prior(store, cfg), experiment=experiment, chosen=_GENERIC,
                                      learned=True, seed=_SEED, knobs=knobs, grid=grid,
                                      clock_of=set_training._clock_of(cfg, experiment), spec=registry.get(_NAME),
                                      card=_CPU)
    training.generator = torch.Generator().manual_seed(_SEED)
    training.starts = np.random.RandomState(_SEED)
    return training


def _stand_in_call(nd, designs, n_numbers: int = 3) -> SetBatch:
    """What a stand-in for the set call gives: a group a length, the longest first, its recordings the last row's
    first; each recording's first frame its row and its second its slot, on a variables axis of one, its one variable
    kept, its ``n_numbers`` numbers 0, and every recording finite."""
    pairs = designs.present.nonzero()
    row, slot = pairs[:, 0], pairs[:, 1]
    frames = designs.frames[row, slot]
    groups = []
    for length in sorted(set(frames.tolist()), reverse=True):
        at = (frames == length).nonzero().flatten().flip(0)
        n = int(at.numel())
        traces = torch.zeros((n, 1, length))
        traces[:, 0, 0], traces[:, 0, 1] = row[at].float(), slot[at].float()
        groups.append(SetGroup(frames=length, row=row[at], slot=slot[at], traces=traces,
                               drive=torch.zeros((n, 1, length)), statistics=torch.zeros((n, n_numbers)),
                               offset=torch.zeros((n, 1)), log_scale=torch.zeros((n, 1)),
                               kept=torch.ones((n, 1), dtype=torch.bool), finite=torch.ones(n, dtype=torch.bool)))
    return SetBatch(groups=tuple(groups), designs=designs, rows=int(nd.shape[0]))


def test_each_call_is_simulated_once_under_keys_of_its_own_and_cut_into_its_batches(cfg, store, monkeypatch):
    """Each call of a pass is simulated once, under a pair of keys drawn for it alone; its rows are trained on in their
    order, in batches within the batch's frames, a row at least; and each batch holds its own rows' recordings of the
    call, in the call's order within each length, their rows counted from the batch's first, a length none of them
    holds left out."""
    training = _processor_training(cfg, store, pass_rows=200, validation_rows=8, batch_frames=60_000,
                                   call_frames=300_000)
    keys, handed = [], []
    pass_keys = training_rows.pass_keys

    def drawn(generator):
        made = pass_keys(generator)
        keys.append(made)
        return made

    class Simulator:
        def simulate(self, nd, rescale, designs, *, key, noise_key, rng):
            handed.append(((key, noise_key), int(nd.shape[0])))
            return _stand_in_call(nd, designs)

    monkeypatch.setattr(training_rows, "pass_keys", drawn)
    training.simulator = Simulator()
    with rng.seeded(_SEED, _CPU):
        training.draws.z_score()
        calls = [(rows, call, list(training.cut(rows, call))) for rows, call in training.calls()]
    # A simulation a call, each under the keys drawn for it, in order; and the pass its rows.
    assert len(calls) >= 3 and len(keys) == len(handed) == len(calls), (len(calls), len(keys), len(handed))
    assert [one for one, _count in handed] == keys and len(set(keys)) == len(keys)
    assert [rows.count for rows, _call, _cut in calls] == [count for _keys, count in handed]
    assert sum(rows.count for rows, _call, _cut in calls) == 200
    assert min(len(cut) for _rows, _call, cut in calls[:-1]) >= 2
    for rows, call, cut in calls:
        # The call's rows, in their order, in batches within the batch's frames, a row at least.
        assert torch.equal(torch.cat([part.theta for part, _batch in cut]), rows.theta)
        _within([part for part, _batch in cut], 60_000, lambda part: 1)
        start = 0
        for part, batch in cut:
            stop = start + part.count
            assert batch.rows == part.count and torch.equal(batch.designs.present, part.designs.present)
            want = [(group.frames, [(r - start, s) for r, s in zip(group.row.tolist(), group.slot.tolist())
                                    if start <= r < stop]) for group in call.groups]
            got = [(group.frames, list(zip(group.row.tolist(), group.slot.tolist()))) for group in batch.groups]
            assert got == [(frames, pairs) for frames, pairs in want if pairs], (start, stop)
            for group in batch.groups:
                assert torch.equal(group.traces[:, 0, 0], (group.row + start).float())
                assert torch.equal(group.traces[:, 0, 1], group.slot.float())
            start = stop
        assert start == rows.count


def test_each_call_is_let_go_and_the_cards_cache_with_it_before_the_next_is_simulated(cfg, store, monkeypatch):
    """Before each call is simulated, the scaling's, a pass's, the validation's and the element spread's, the card's
    cached memory is let go, and by then every call simulated before it has been let go too, its last batch with it:
    what the cache keeps of a call, cut into blocks by its batches' steps, is not found whole by the next call's results
    and launches, which would take more of the card beside it."""
    training = _processor_training(cfg, store, pass_rows=200, validation_rows=64, batch_frames=60_000,
                                   call_frames=300_000)
    n_numbers = len(flags_of(_GENERIC))
    events, made = [], []

    class Simulator:
        def simulate(self, nd, rescale, designs, *, key, noise_key, rng):
            batch = _stand_in_call(nd, designs, n_numbers)
            events.append("simulated")
            made.extend(weakref.ref(group.traces) for group in batch.groups)
            return batch

    class Encoder(torch.nn.Module):
        """A stand-in for the set encoder: every row read, its representation one weight, and no range widened; and the
        scaling's buffers."""

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            for name in ("lo", "hi", "mean", "std"):
                self.register_buffer(name, torch.zeros(n_numbers + 2))

        def forward(self, batch, tags):
            return self.weight.expand(batch.rows, 1) * 1.0, torch.ones(batch.rows, dtype=torch.bool)

        def widen(self, batch):
            pass

    class Estimator(torch.nn.Module):
        def loss(self, theta, representation):
            return (representation ** 2).sum(-1)

    cut_call = set_training.cut_call

    def cut_and_followed(call, parts):
        for batch in cut_call(call, parts):
            made.extend(weakref.ref(group.traces) for group in batch.groups)
            yield batch

    def emptied():
        # How many of the traces of the calls simulated so far, and of their batches, are still held.
        events.append(("emptied", sum(ref() is not None for ref in made)))

    monkeypatch.setattr(set_training, "cut_call", cut_and_followed)
    monkeypatch.setattr(torch.cuda, "empty_cache", emptied)
    # The element spread's rows a count of each batch's rows, holding nothing of it.
    monkeypatch.setattr(set_records, "element_rows", lambda encoder, batch, tags: batch.rows)
    monkeypatch.setattr(set_records, "joined_rows", sum)
    monkeypatch.setattr(set_records, "fit_element_spread", lambda rows, encoder: None)
    training.simulator, training.encoder, training.estimator = Simulator(), Encoder(), Estimator()
    training.params = list(training.encoder.parameters())
    training.optimizer = torch.optim.Adam(training.params, lr=1e-3)
    with rng.seeded(_SEED, _CPU):
        training.draws.z_score()
        training.validation = set_training.Validation.drawn(training.draws, training_rows.fixed_generator(_SEED), 64,
                                                            300_000, 60_000)
        training.fit_scaling()
        training.one_pass()
        training.validation_loss()
        assert training.finish() is None
    calls = events.count("simulated")
    # The scaling's calls and the pass's (the same rows again); the validation's, for its loss and for the spread.
    assert calls == 2 * len(training.history["calls"][0]) + 2 * len(training.validation.calls), events
    assert len(training.history["calls"][0]) >= 2 and len(training.validation.calls) >= 2, events
    assert min(len(parts) for parts in training.validation.batches) >= 2, training.validation.batches
    # Each call simulated right after the cache is let go, with nothing of any call before it still held.
    assert events == [("emptied", 0), "simulated"] * calls, events


_FLAGS = flags_of(_GENERIC)


def _numbered_call(nd, designs, generator: torch.Generator, scale: float, stamp: "float | None" = None) -> SetBatch:
    """``_stand_in_call``'s batch with the generic set's numbers made up from ``generator``: each recording's numbers,
    offset and log scale about ``scale`` times 2, give or take ``scale``, each flag 0 or 1 and a number a flag marks
    -1,000 where its flag is 0; each group's last recording not finite, everything it holds 1e9; and with ``stamp``,
    every recording's offset ``stamp``."""
    batch = _stand_in_call(nd, designs, len(_FLAGS))
    n_numbers, groups = len(_FLAGS), []
    for group in batch.groups:
        n = int(group.finite.numel())
        values = scale * (2.0 + torch.randn((n, n_numbers + 2), generator=generator))
        for place, flag in enumerate(_FLAGS):
            if flag == place:
                values[:, place] = (torch.rand(n, generator=generator) < 0.5).float()
        for place, flag in enumerate(_FLAGS):
            if flag >= 0 and flag != place:
                values[:, place] = torch.where(values[:, flag] == 0, -1_000.0, values[:, place])
        finite = torch.ones(n, dtype=torch.bool)
        finite[-1], values[-1] = False, 1e9
        if stamp is not None:
            values[:, n_numbers] = stamp
        groups.append(replace(group, statistics=values[:, :n_numbers].contiguous(),
                              offset=values[:, n_numbers:n_numbers + 1].contiguous(),
                              log_scale=values[:, n_numbers + 1:n_numbers + 2].contiguous(), finite=finite))
    return replace(batch, groups=tuple(groups))


def _range_read(batches) -> tuple[torch.Tensor, torch.Tensor]:
    """Each input's least and largest over ``batches``' finite recordings, raw: the generic set's numbers, the offset
    and the log scale, a number whose flag is 0 left out and a flag read always; +inf and -inf where none is read."""
    place = torch.tensor(_FLAGS + (-1, -1))
    own = torch.arange(place.numel())
    marked, at = (place >= 0) & (place != own), torch.where(place >= 0, place, own)
    inputs = torch.cat([torch.cat([group.statistics, group.offset, group.log_scale], dim=1)
                        for batch in batches for group in batch.groups])
    finite = torch.cat([group.finite for batch in batches for group in batch.groups])
    read = finite[:, None] & ~(marked & (inputs[:, at] == 0))
    return torch.where(read, inputs, math.inf).amin(dim=0), torch.where(read, inputs, -math.inf).amax(dim=0)


def _numbers_training(cfg, store, simulator):
    """A processor training (``_processor_training``: a pass of 96 rows and a validation of 32) of an encoder of the
    generic set without the learned part and its flow, on ``simulator``, its z-scoring, its networks, its optimiser and
    its validation set made."""
    training = _processor_training(cfg, store, pass_rows=96, validation_rows=32, batch_frames=60_000,
                                   call_frames=300_000)
    training.draws.z_score()
    shape = set_training.encoder_shape(training.experiment, _GENERIC, learned=False,
                                       n_params=len(training.draws.theta_mean))
    training.encoder, training.estimator = set_records.build_networks(shape, _FLAGS, _CPU)
    training.params = list(training.encoder.parameters()) + list(training.estimator.parameters())
    training.optimizer = torch.optim.Adam(training.params, lr=1e-3)
    training.simulator = simulator
    training.validation = set_training.Validation.drawn(training.draws, training_rows.fixed_generator(_SEED), 32,
                                                        300_000, 60_000)
    return training


def test_the_range_widens_with_every_training_batch_and_nothing_else(cfg, store):
    """On the processor, an encoder of the generic set without the learned part, trained on a stand-in for the set
    call whose numbers are a hundred times larger in every call but a pass's (``_numbered_call``): the scaling's pass
    leaves the range the training read empty; each pass widens it to its training batches' finite recordings' inputs,
    raw, a number whose flag is 0 and a recording that is not finite left out, the second pass beyond the first's; the
    validation, the representation and the elements in training and in evaluation, and a check of a batch's
    recordings, leave it bit for bit; and the best state put back at the end, the first pass's, keeps the range of
    every pass, which the element spread's fit leaves as it is."""
    class Simulator:
        scale, made = 100.0, 0

        def simulate(self, nd, rescale, designs, *, key, noise_key, rng):
            self.made += 1
            return _numbered_call(nd, designs, torch.Generator().manual_seed(self.made), self.scale)

    simulator, trained = Simulator(), []
    with rng.seeded(_SEED, _CPU):
        training = _numbers_training(cfg, store, simulator)
        encoder, cut = training.encoder, training.cut

        def cut_and_kept(rows, call):
            for part, batch in cut(rows, call):
                trained.append(batch)
                yield part, batch

        def held():
            return encoder.seen_lo.clone(), encoder.seen_hi.clone()

        def same(one, other):
            return torch.equal(one[0], other[0]) and torch.equal(one[1], other[1])

        training.cut = cut_and_kept
        columns = len(_FLAGS) + 2
        training.fit_scaling()
        assert same(held(), (torch.full((columns,), math.inf), torch.full((columns,), -math.inf)))
        simulator.scale = 1.0
        training.one_pass()
        first = held()
        assert same(first, _range_read(trained)) and len(trained) >= 2
        assert -1_000.0 < float(first[0].min()) and float(first[1].max()) < 1_000.0, first
        best = {"encoder": set_training._state_of(encoder), "estimator": set_training._state_of(training.estimator)}
        simulator.scale = 100.0
        training.validation_loss()
        assert same(held(), first)
        for rows, batch in training.validated():
            tags = design_draws.tag_features(rows.designs, training.family)
            for mode in (True, False):
                encoder.train(mode)
                encoder(batch, tags)
                encoder.elements(batch, tags)
            set_inference.in_distribution(SimpleNamespace(encoder=encoder, spread=None, sets=_GENERIC), batch, tags)
        assert same(held(), first)
        count = len(trained)
        simulator.scale = 1.0
        training.one_pass()
        both = held()
        assert len(trained) > count and same(both, _range_read(trained)) and not same(both, first)
        simulator.scale = 100.0
        training.best_state = best
        training.finish()
        assert same(held(), both)


def test_the_thresholds_are_fitted_on_the_validation_set(cfg, store, monkeypatch):
    """At the end the element spread and both its thresholds are fitted on the validation set's recordings alone, read
    once by the state put back: the rows handed to the fit, as the rows it fits on and the rows its thresholds are the
    scores of, are every recording of the validation's calls simulated for it, and no training pass's."""
    class Simulator:
        def __init__(self):
            self.made, self.stamps = 0, []

        def simulate(self, nd, rescale, designs, *, key, noise_key, rng):
            self.made += 1
            self.stamps.append((key, float(self.made)))
            return _numbered_call(nd, designs, torch.Generator().manual_seed(self.made), 1.0, stamp=float(self.made))

    handed = []

    def fitted(reader, rows, validation):
        handed.append((rows, validation))
        return "the spread"

    monkeypatch.setattr(hybrid, "fit_spread", fitted)
    simulator = Simulator()
    with rng.seeded(_SEED, _CPU):
        training = _numbers_training(cfg, store, simulator)
        training.fit_scaling()
        training.one_pass()
        training.validation_loss()
        before = len(simulator.stamps)
        assert training.finish() == "the spread"
    ((rows, validation),) = handed
    assert rows is validation
    calls = simulator.stamps[before:]
    keys = [key for key, _noise in training.validation.keys]
    assert [key for key, _stamp in calls] == keys
    assert set(rows.offset.tolist()) == {stamp for _key, stamp in calls}
    assert rows.offset.numel() == int(training.validation.rows.designs.present.sum())


def test_a_kept_set_training_is_listed_and_found_by_its_id(cfg, store):
    prior = _prior(store, cfg)
    kept = _kept_set_fit(store, cfg, prior, _experiment())
    (listed,) = set_fit_state.kept_set_fits(store)
    assert (listed.id, listed.can_resume, listed.identity["design"]) == (kept, True, set_fit_state.DESIGN)
    assert set_fit_state.kept_set_fit(store, kept).id == kept
    # The store lists it among its kept trainings all the same, to be deleted.
    assert [row.id for row in store.list("fit") if row.complete] == [kept]
    with pytest.raises(Refusal) as refused:
        set_fit_state.kept_set_fit(store, "nothing")
    assert refused.value.field == "resume_fit"


def test_a_kept_set_training_names_no_simulation_set_when_it_stops_early_or_resumes(cfg, store, caplog):
    """A set training keeps no simulation set, and its kept fit's lines name none: a stop before its first pass was kept
    leaves no record and says only that no kept training was made, and a resume says the pass it starts after, the best
    validation loss, and that nothing is read back first."""
    def said():
        return [record.getMessage() for record in caplog.records if record.getMessage().startswith(("[fit]", "[sets]"))]

    prior, experiment = _prior(store, cfg), _experiment()
    identity = _identity(cfg, prior, experiment)
    caplog.set_level(logging.INFO, logger="core")
    early = set_fit_state.SetFitSession(store, identity={k: v for k, v in identity.items() if k != "settings"},
                                        region=None, posterior_name="", note="", cfg=cfg, config={},
                                        parents={"prior": prior.id}, fingerprints={})
    early.stopped(KeyboardInterrupt())
    assert said() == ["[sets] the training stopped before its fit saved a pass, so no kept training was made."], said()
    assert list(store.list("fit")) == []
    kept = _kept_set_fit(store, cfg, prior, experiment)
    caplog.clear()
    session = set_fit_state.SetFitSession.reopen(store, set_fit_state.kept_set_fit(store, kept), cfg=cfg)
    session.stopped(KeyboardInterrupt())
    assert said()[0] == (f"[sets] resuming the kept training {kept} after pass 1 (best validation loss 1, 0 passes "
                         f"since the best); nothing is read back first."), said()
    assert not any("simulation set" in line for line in said()), said()


def _written_posterior(store, cfg, prior, experiment=None, *, name: str = ""):
    """A set posterior written as the trainer writes one, its networks fresh, its spread made up."""
    experiment = experiment or _experiment()
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    n_params = len(cfg.params_dict) + len(cfg.rescale_params)
    shape = set_training.encoder_shape(experiment, _GENERIC, learned=True, n_params=n_params)
    with rng.seeded(5, _CPU):
        encoder, estimator = set_records.build_networks(shape, flags_of(_GENERIC), _CPU)
    width = shape["element_width"]
    spread = hybrid.Spread(mean=torch.linspace(-1, 1, width, dtype=torch.float64),
                           precision=torch.eye(width, dtype=torch.float64) * 2, distance_threshold=12.5,
                           scaling=encoder.scaling, excursion_threshold=0.25)
    return set_records.write_set_posterior(
        store, cfg, prior=prior, experiment=experiment, chosen=_GENERIC, learned=True, grid=grid, encoder=encoder,
        estimator=estimator, theta_mean=torch.linspace(-1, 1, n_params, dtype=torch.float64),
        theta_std=torch.linspace(1, 2, n_params, dtype=torch.float64), spread=spread,
        training={"passes": 1, "stop": "max_passes", "best_validation_loss": math.inf}, name=name)


#: The keys of the design before sets of recordings a record's config held: its observation mode, its rotation switch
#: and its frequency-response settings.
_EARLIER_CONFIG_KEYS = {"mode", "reparam_rotate", "chi_mode", "chi_k_pad", "chi_f0", "chi_freq_bounds",
                        "chi_max_cycles"}


def test_a_set_records_config_names_no_key_of_the_earlier_design(cfg, store):
    """A record of the design on sets of recordings -- its prior, its posterior -- names in its config no key of the
    design before it; a record's mode, where its kind has one, is its body's. The rest of the block stays: the model,
    the box, the time grid, the units and the device, and, on a box that derives the force scale from the
    temperature, the tier-1 block, which the first set records hold."""
    prior = _prior(store, cfg)
    written = _written_posterior(store, cfg, prior)
    for config in (store.get("prior", prior.id).config, written.manifest.config):
        assert not _EARLIER_CONFIG_KEYS & set(config), sorted(_EARLIER_CONFIG_KEYS & set(config))
        assert config["model"] == cfg.model and config["param_keys"] == list(cfg.params_dict) + list(cfg.rescale_params)
        assert {"nd_lows", "n_grid", "units", "device"} <= set(config), sorted(config)
    assert written.manifest.body["mode"] == "sets"


def test_the_posterior_record_holds_the_family_sets_simulator_and_clock(cfg, store):
    prior, experiment = _prior(store, cfg), _experiment()
    loaded = _written_posterior(store, cfg, prior, experiment, name="sets")
    body = loaded.manifest.body
    held = body["conditioning"]
    document = json.loads(experiments.experiment_text(experiment))
    assert held["experiment"] == {"name": experiment.name, "frame_interval": experiment.frame_interval,
                                  "channels": document["channels"], "family": document["family"]}
    assert held["sets"] == [{"name": "generic", "version": statistic_sets.SETS["generic"].version,
                             "numbers": list(_GENERIC[0].names)}]
    assert (held["simulator_version"], held["record_clock"], held["step_divisor"]) == (
        fused.SIMULATOR_VERSION, clock.RECORD_CLOCK, 1)
    assert held["length_grid"] == list(design_draws.length_grid(experiment.family.length, experiment.frame_interval))
    assert held["learned"] is True and held["width"] == loaded.encoder.width
    transform = body["transform"]
    assert transform["param_keys"] == list(cfg.params_dict) + list(cfg.rescale_params)
    assert (body["amortized"], body["truncation"], body["mode"]) == (True, None, "sets")
    # A loss that is not a finite number is recorded as none.
    assert body["training"]["best_validation_loss"] is None
    assert loaded.manifest.parents == {"prior": prior.id}
    assert loaded.manifest.fingerprints["gmm"] == prior.fingerprint
    again = set_records.load_set_posterior(store, cfg, "sets")
    assert again.family == experiment.family and again.experiment.channels == experiment.channels
    assert [(chosen.set.name, chosen.names) for chosen in again.sets] == [("generic", _GENERIC[0].names)]
    _same_state(again.encoder, loaded.encoder)
    _same_state(again.estimator, loaded.estimator)
    assert torch.equal(again.theta_mean, loaded.theta_mean) and torch.equal(again.theta_std, loaded.theta_std)
    assert torch.equal(again.spread.precision, loaded.spread.precision)
    assert again.spread.distance_threshold == 12.5 and again.spread.excursion_threshold == 0.25


def test_a_format_1_set_posterior_is_refused_by_its_format(cfg, store, monkeypatch):
    """This version writes a set posterior's file of states at format 2, the encoder's state holding the range its
    training read; a record of format 1, written before it held one, is refused under the posterior, both formats
    named, before its networks are built; and so is a file of states that holds no format."""
    loaded = _written_posterior(store, cfg, _prior(store, cfg))
    path = loaded.path / set_records.PAYLOAD
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["format"] == set_records.FORMAT == 2
    assert {"seen_lo", "seen_hi"} <= set(payload["encoder"])

    def built(*_args, **_kwargs):
        raise AssertionError("the networks were built")

    for older in (1, None):
        if older is None:
            payload.pop("format")
        else:
            payload["format"] = older
        for name in ("seen_lo", "seen_hi"):
            payload["encoder"].pop(name, None)
        torch.save(payload, path)
        manifest_path = loaded.path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["payloads"][set_records.PAYLOAD] = provenance.sha256_file(path)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with monkeypatch.context() as building:
            building.setattr(set_records, "build_networks", built)
            with pytest.raises(Refusal) as refused:
                set_records.load_set_posterior(store, cfg, loaded.id)
        said = str(refused.value)
        assert refused.value.field == "posterior", said
        assert ("format 1" if older == 1 else "no format") in said and "format 2" in said, said


# ── the prior a set training draws from ──────────────────────────────────────────────────────────────────────────────
#: What a prior an earlier PRISM made is refused with, by its name.
_EARLIER = "The prior 't' was made by an earlier PRISM, which this one cannot read."


def test_a_set_training_takes_the_prior_made_for_its_model_on_its_own_kernel(cfg, store):
    """A set training takes the prior made for the configuration's own model by this PRISM, its record marked as
    screened on the model's own kernel, as today's loader loads it; and a reference that names nothing is refused under
    the prior."""
    own = _prior_artifact(store, cfg, name="own")
    assert own.body["stability"]["screen"] == "kernel"
    loaded = set_records.load_training_prior(store, cfg, "own")
    assert loaded.id == own.id and loaded.fingerprint == own.fingerprints["gmm"]
    assert loaded.manifest.config["model"] == _NAME
    with pytest.raises(StoreError) as missing:
        set_records.load_training_prior(store, cfg, "nosuch")
    assert missing.value.field == "prior" and "'nosuch'" in str(missing.value)


def _built_in(cfg):
    """A configuration named for the built-in model whose parameters the typed model shares, as an earlier PRISM made
    one, over the typed model's box: the model is no longer registered, so its labels are the box's names."""
    return cli.make_sim_config("NADROWSKI", list(cfg.params_dict), True,
                               bounds_dicts=(cfg.params_dict, cfg.rescale_params, cfg.force_params_dict),
                               units_override=cfg.units_dict, hw=cfg.hw)


@pytest.mark.parametrize("case", ["the built-in model's over this box", "the model's own, unmarked",
                                  "another model's, unmarked"])
def test_a_prior_an_earlier_prism_made_is_refused_as_one_this_prism_cannot_read(cfg, store, case):
    """A prior whose record lacks the mark of the screen on the model's own kernel was made by an earlier PRISM: the one
    today's prior stage made for the built-in model whose parameters the typed model shares, over this very box, as a
    set training of the typed model took one before; one of the model itself made before its kernel screened it; and
    one of another model. Each is refused under the prior as made by an earlier PRISM, before its model is compared."""
    if case == "the built-in model's over this box":
        _prior_artifact(store, _built_in(cfg), name="t")
    elif case == "the model's own, unmarked":
        _prior_artifact(store, cfg, name="t", screen=None)
    else:
        _prior_artifact(store, cfg, name="t", model="SHM", screen=None)
    with pytest.raises(Refusal) as refused:
        set_records.load_training_prior(store, cfg, "t")
    assert (refused.value.field, str(refused.value)) == ("prior", _EARLIER)


@pytest.mark.parametrize("case, said", [
    ("another model", "the model differs"),
    ("an end", "the ND box differs"),
    ("the order", "the ND parameter set or ORDER differs"),
    ("the log mask", "the log-box mask"),
])
def test_a_marked_prior_of_another_model_or_box_is_refused_naming_what_differs(cfg, store, case, said):
    """A prior this PRISM made on a model's own kernel is taken only for that model over this box: one of another model,
    or over another box, its parameters in another order or its log mask another, is refused under the prior by
    today's loader, naming what differs."""
    names = list(cfg.params_dict)
    if case == "another model":
        _prior_artifact(store, cfg, name="t", model="SHM", screen="kernel")
    elif case == "an end":
        lows = [b[0] for _, b in cfg.params_dict.values()]
        lows[0] *= 2
        _prior_artifact(store, cfg, name="t", lows=lows)
    elif case == "the order":
        _prior_artifact(store, cfg, name="t", keys=names[::-1])
    else:
        _prior_artifact(store, cfg, name="t", mask=[True] + [False] * (len(names) - 1))
    with pytest.raises(Refusal) as refused:
        set_records.load_training_prior(store, cfg, "t")
    assert refused.value.field == "prior" and said in str(refused.value), str(refused.value)


def test_the_identity_and_the_posteriors_record_name_the_model_the_prior_was_made_for(cfg, store):
    experiment = _experiment()
    made = _prior_artifact(store, cfg, name="own")
    own = set_records.load_training_prior(store, cfg, "own")
    assert _identity(cfg, own, experiment)["prior"]["model"] == _NAME
    written = _written_posterior(store, cfg, own, experiment)
    assert written.manifest.body["conditioning"]["prior"] == {"id": made.id, "model": _NAME}


@pytest.mark.parametrize("edit, said", [
    (lambda m: m["body"].update(mode="spontaneous"), "was made by an earlier PRISM, which this one cannot read."),
    (lambda m: m["config"].update(model="NADROWSKI"), "model"),
    (lambda m: m["body"]["transform"]["param_keys"].reverse(), "inferred parameters"),
    (lambda m: m["body"]["transform"]["param_keys"].__setitem__(-1, "y_scale"), "inferred parameters"),
    (lambda m: m["body"]["transform"]["nd_lows"].__setitem__(0, -123.0), "box"),
    (lambda m: m["body"]["conditioning"].update(simulator_version="fused/0"), "simulator"),
    (lambda m: m["body"]["conditioning"].update(record_clock="frame-exact/1"), "clock"),
    (lambda m: m["body"]["conditioning"]["sets"][0].update(version=2), "version"),
])
def test_the_set_loader_refuses_another_mode_model_box_simulator_clock_or_set_version(cfg, store, edit, said):
    loaded = _written_posterior(store, cfg, _prior(store, cfg))
    path = loaded.path / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    edit(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(Refusal) as refused:
        set_records.load_set_posterior(store, cfg, loaded.id)
    assert refused.value.field == "posterior"
    assert said in str(refused.value), str(refused.value)


@pytest.mark.parametrize("edit, missing", [
    (lambda body: body["transform"].pop("param_keys"), "'param_keys'"),
    (lambda body: body["conditioning"].pop("sets"), "'sets'"),
    (lambda body: body["transform"].pop("nd_lows"), "'nd_lows'"),
    (lambda body: body["conditioning"].pop("encoder"), "'encoder'"),
    (lambda body: body["conditioning"]["experiment"].pop("name"), "'name'"),
], ids=["parameters", "sets", "box", "encoder", "experiment-name"])
def test_the_set_loader_refuses_a_record_missing_a_part_naming_it(cfg, store, edit, missing):
    """A set posterior's record whose body lacks a part the loader reads is refused under the posterior, naming the
    part, as the store's other malformed records are, not left to a bare KeyError. (A body that lacks its conditioning
    or its transform whole the store itself refuses, as an incomplete record.)"""
    loaded = _written_posterior(store, cfg, _prior(store, cfg))
    path = loaded.path / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    edit(manifest["body"])
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(Refusal) as refused:
        set_records.load_set_posterior(store, cfg, loaded.id)
    assert refused.value.field == "posterior"
    assert missing in str(refused.value) and "lacks" in str(refused.value), str(refused.value)


def test_a_choice_of_sets_that_cannot_be_read_is_said_with_one_full_stop(monkeypatch):
    """A choice the statistic sets refuse is refused under the sets, the reason given ending the sentence once."""
    def refused(name, only=None):
        raise ValueError("this choice cannot be read.")

    monkeypatch.setattr(set_training.statistic_sets, "choose", refused)
    with pytest.raises(Refusal) as said:
        set_training.chosen_sets((("generic", None),))
    assert str(said.value).endswith(": this choice cannot be read.") and ".." not in str(said.value), str(said.value)


def _names(chosen) -> list:
    return [one.set.name for one in chosen]


def test_the_between_set_is_read_by_default_for_several_variables_and_refused_for_one(cfg, store, nothing_built):
    """No choice of sets reads the generic set whole, and for several variables the between set beside it; a choice
    given is read as given. The between set named for one variable is refused under the sets, by the choice and by the
    trainer before anything is built or written. A training of one variable given no choice is held to the identity of
    one given the generic set; one of two variables names both sets."""
    assert _names(set_training.chosen_sets(None)) == ["generic"]
    assert _names(set_training.chosen_sets(None, variables=2)) == ["generic", "between"]
    assert _names(set_training.chosen_sets((("generic", None),), variables=2)) == ["generic"]
    assert _names(set_training.chosen_sets((("between", None),), variables=3)) == ["between"]
    for sets in ((("between", None),), (("generic", None), ("between", None))):
        with pytest.raises(Refusal) as refused:
            set_training.chosen_sets(sets)
        assert refused.value.field == "sets" and "between" in str(refused.value), str(refused.value)
    prior = _prior(store, cfg)
    with pytest.raises(Refusal) as refused:
        set_training.train_sets(cfg, prior, _experiment(), sets=(("between", None),), seed=_SEED, **_TINY)
    assert refused.value.field == "sets", (refused.value.field, str(refused.value))
    assert [row for row in store.list("posterior")] == [] and [row for row in store.list("fit")] == []
    given = dict(learned=True, seed=_SEED, batch_frames=4096, **_TINY)
    assert (set_training.fit_identity(cfg, prior, _experiment(), sets=None, **given)
            == set_training.fit_identity(cfg, prior, _experiment(), sets=(("generic", None),), **given))
    two = set_training.fit_identity(cfg, prior, _two_experiment(), **given)
    assert [name for name, _version, _numbers in two["sets"]] == ["generic", "between"]


def test_a_training_of_two_variables_is_no_longer_refused_and_its_identity_holds_keep(cfg, store, nothing_built):
    """An experiment of two variables passes every check the trainer makes before it spends anything, and its kept
    training's identity holds its channels and its family whole, the chance each variable is kept among it: a family
    keeping p at another chance is another identity."""
    prior, experiment = _prior(store, cfg), _two_experiment()
    rows = _TINY["pass_rows"] + _TINY["validation_rows"]
    grid, *_clock = set_training._refuse_what_cannot_train(cfg, prior, experiment, True, registry.get(_NAME),
                                                           rows=rows)
    assert grid == design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    given = dict(learned=True, seed=_SEED, batch_frames=4096, **_TINY)
    identity = set_training.fit_identity(cfg, prior, experiment, **given)
    held = identity["family"]
    assert [channel["name"] for channel in held["channels"]] == ["x", "p"]
    assert held["family"]["keep"] == {"x": 1.0, "p": 0.5}
    other = replace(experiment, family=replace(experiment.family, keep={"x": 1.0, "p": 0.25}))
    differs = fit_state.first_difference(identity, set_training.fit_identity(cfg, prior, other, **given),
                                         parts=("family",))
    assert differs is not None and differs.part == "family", differs


def test_time_scales_past_the_guard_are_redrawn_and_counted(cfg, store):
    prior, experiment = _prior(store, cfg), _experiment(1.0, 10.0)
    # A fine step a thousand times shorter than the box's: a frame of a short time scale then takes thousands of fine
    # steps, and a row of long recordings at it passes the guard.
    draws = _draws(cfg, prior, experiment, dt_nd_min=2.5e-5)
    column = len(cfg.params_dict) + cfg.rescale_idx["t_scale"]
    with rng.seeded(7, _CPU):
        draws.z_score()
        rows = draws.chunk(torch.Generator().manual_seed(2))
    with rng.seeded(7, _CPU):
        draws.z_score()
        first = draws.latent.sample((set_training.CHUNK_ROWS,))
    designs = design_draws.draw_designs(experiment.family, set_training.CHUNK_ROWS, torch.Generator().manual_seed(2),
                                        draws.grid)
    assert all(torch.equal(getattr(rows.designs, name), getattr(designs, name)) for name in ("present", "frames"))
    longest = designs.frames.max(dim=1).values
    latent = rows.theta.double() * draws.theta_std + draws.theta_mean

    def past(t_scales) -> list[bool]:
        """Whether the simulator's own guard refuses each row's longest recording at its time scale."""
        out = []
        for t, frames in zip(t_scales.tolist(), longest.tolist()):
            try:
                fused.refuse_past_the_guard(clock.frame_clock(1.0, t, frames, 2.5e-5, 0))
                out.append(False)
            except Refusal:
                out.append(True)
        return out

    physical_first = draws.T(first)
    t_first = physical_first[:, column].float()
    was = torch.tensor(past(t_first))
    assert was.any() and not was.all(), was
    assert past(rows.rescale[:, cfg.rescale_idx["t_scale"]]) == [False] * set_training.CHUNK_ROWS
    # Each row inside the guard kept its draw; each past it kept its draw but for the time scale, drawn again.
    kept = ~was
    assert torch.allclose(latent[kept].float(), first[kept].float(), rtol=1e-5, atol=1e-5)
    others = [k for k in range(first.shape[1]) if k != column]
    assert torch.allclose(latent[was][:, others].float(), first[was][:, others].float(), rtol=1e-5, atol=1e-5)
    assert not torch.isclose(latent[was][:, column].float(), first[was][:, column].float()).any()
    assert draws.redrawn >= int(was.sum())
    # At the box's own fine step no row is past it, and nothing is drawn again.
    usual = _draws(cfg, prior, experiment)
    with rng.seeded(7, _CPU):
        usual.z_score()
        usual.chunk(torch.Generator().manual_seed(2))
    assert usual.redrawn == 0


def test_theta_is_z_scored_by_seeded_draws(cfg, store):
    prior, experiment = _prior(store, cfg), _experiment()
    draws = _draws(cfg, prior, experiment)
    with rng.seeded(9, _CPU):
        draws.z_score()
        rows = draws.chunk(torch.Generator().manual_seed(1))
    with rng.seeded(9, _CPU):
        reference = draws.latent.sample((set_training.Z_SCORING_DRAWS,)).double()
        latent = draws.latent.sample((set_training.CHUNK_ROWS,))
    assert set_training.Z_SCORING_DRAWS == 65_536
    assert torch.equal(draws.theta_mean, reference.mean(dim=0))
    assert torch.equal(draws.theta_std, reference.std(dim=0))
    assert torch.equal(rows.theta, ((latent.double() - draws.theta_mean) / draws.theta_std).float())
    # The simulator's parameters are the latent draws put through the box's bijection, the model's own in its order and
    # the dimensional ones at their columns.
    physical = draws.T(latent)
    names = list(cfg.params_dict)
    model_names = registry.get(_NAME).compiled.param_names
    assert torch.equal(rows.nd, physical[:, [names.index(name) for name in model_names]].float())
    assert torch.equal(rows.rescale, physical[:, len(names):].float())
    assert rows.theta.dtype == rows.nd.dtype == rows.rescale.dtype == torch.float32


def test_given_designs_draw_no_design_and_change_nothing_else(cfg, store):
    """Rows drawn at designs given take those designs, one design repeated for every row or one a row, and draw none:
    the generator is left as it was, and every row's parameters are those a chunk draws from torch's generators at the
    same seed, where no time scale is drawn again. With no designs given a chunk is as it always was: its parameters
    from torch's generators, then its designs from the generator, the generator left where drawing them leaves it."""
    prior, experiment = _prior(store, cfg), _experiment()
    draws = _draws(cfg, prior, experiment)
    with rng.seeded(9, _CPU):
        draws.z_score()
    with rng.seeded(9, _CPU):
        drawn = draws.chunk(torch.Generator().manual_seed(1))
    with rng.seeded(9, _CPU):
        latent = draws.latent.sample((set_training.CHUNK_ROWS,))
    generator = torch.Generator().manual_seed(1)
    designs = design_draws.draw_designs(experiment.family, set_training.CHUNK_ROWS, generator, draws.grid)
    assert torch.equal(drawn.theta, ((latent.double() - draws.theta_mean) / draws.theta_std).float())
    fields = design_draws.DESIGN_FIELDS
    assert all(torch.equal(getattr(drawn.designs, name), getattr(designs, name)) for name in fields
               if name not in ("settings", "sign"))
    assert all(torch.equal(getattr(drawn.designs, name).nan_to_num(-7.0), getattr(designs, name).nan_to_num(-7.0))
               for name in ("settings", "sign"))
    left = torch.Generator().manual_seed(1)
    with rng.seeded(9, _CPU):
        draws.chunk(left, designs=None)
    assert torch.equal(left.get_state(), generator.get_state()), "None draws the designs as before"

    one = design_draws.designs_of(experiment, [(None, 1500), ("tone", 2000)])
    for given, each in ((designs, designs), (one, None)):
        untouched = torch.Generator().manual_seed(1)
        held = untouched.get_state()
        with rng.seeded(9, _CPU):
            rows = draws.chunk(untouched, designs=given)
        assert torch.equal(untouched.get_state(), held), "no design was drawn"
        for name in ("theta", "nd", "rescale"):
            assert torch.equal(getattr(rows, name), getattr(drawn, name)), name
        assert rows.designs.entry_points == given.entry_points
        for name in fields:
            want = getattr(given, name)
            if each is None:
                want = want.expand(set_training.CHUNK_ROWS, *want.shape[1:])
            assert torch.equal(getattr(rows.designs, name).nan_to_num(-7.0), want.nan_to_num(-7.0)), name
    assert draws.redrawn == 0
    with pytest.raises(ValueError, match="one design repeated, or one a row"):
        draws.chunk(torch.Generator().manual_seed(1), rows=3,
                    designs=replace(designs, **{name: getattr(designs, name)[:2] for name in fields}))


def _box_region(draws, held: tuple, *, quantiles=(0.2, 0.8)):
    """A narrowing round's region in ``draws``' own z-scoring along the box's own axes, its box along the parameters
    ``held`` each their prior's draws' central ``quantiles``, at no observation."""
    from core.SBI import set_rounds
    p = int(draws.theta_mean.shape[0])
    with rng.seeded(4, _CPU):
        latent = draws.latent.sample((20_000,)).double()
    along = (latent - draws.theta_mean) / draws.theta_std
    ends = torch.quantile(along[:, list(held)], torch.tensor(quantiles, dtype=torch.float64), dim=0)
    axes = torch.eye(p, dtype=torch.float64)[:, list(held) + [k for k in range(p) if k not in held]]
    return set_rounds.SetRegion(axes=axes, lo=ends[0], hi=ends[1], theta_mean=draws.theta_mean.clone(),
                                theta_std=draws.theta_std.clone(), level=0.999, n_directions=len(held), parent="parent",
                                observation_digest="0" * 16, design=(), prior_fingerprint=None)


def test_the_truncated_prior_is_the_base_density_inside_and_minus_inf_outside(cfg, store):
    """The prior restricted to a round's region is the base prior's log density inside the region and minus infinity
    outside, nothing reweighted; its draws all lie inside, each a draw of the base prior's; and it holds no history: the
    same generators give the same draws whatever it drew before, so a training resumed from a pass draws what the one
    that never stopped drew. A region that keeps none of the prior is refused under the level when drawn from."""
    prior, experiment = _prior(store, cfg), _experiment()
    draws = _draws(cfg, prior, experiment)
    with rng.seeded(9, _CPU):
        draws.z_score()
    region = _box_region(draws, (0, 3))
    restricted = set_training.RegionPrior(draws.latent, region, kept=0.36)
    with rng.seeded(3, _CPU):
        points = draws.latent.sample((4096,))
    inside = set_training.inside_region(region, points)
    assert 0.2 < float(inside.double().mean()) < 0.6
    density, base = restricted.log_prob(points), draws.latent.log_prob(points)
    assert torch.equal(density[inside], base[inside])
    assert bool(torch.isneginf(density[~inside]).all())
    spoiled = points[:3].clone()
    spoiled[0, 0] = math.nan
    assert bool(torch.isneginf(restricted.log_prob(spoiled)[:1]).all()), "a point that is not finite is never inside"

    with rng.seeded(5, _CPU):
        drawn = restricted.sample((1000,))
    assert tuple(drawn.shape) == (1000, points.shape[1])
    assert bool(set_training.inside_region(region, drawn).all())
    restricted.sample((77,))
    with rng.seeded(5, _CPU):
        again = restricted.sample((1000,))
    assert torch.equal(drawn, again), "what it drew before changes nothing it draws"
    # each draw is the base prior's: the first rows of the base's draws at the same seed that lie inside, in their order
    with rng.seeded(5, _CPU):
        first = draws.latent.sample((math.ceil(1000 / 0.36 * set_training.REGION_OVERDRAW),))
    kept = first[set_training.inside_region(region, first)]
    count = min(int(kept.shape[0]), 1000)
    assert torch.equal(drawn[:count], kept[:count])
    with pytest.raises(Refusal) as refused:
        set_training.RegionPrior(draws.latent, region, kept=0.0).sample((4,))
    assert refused.value.field == "hpd_level", str(refused.value)


def test_every_row_lies_inside_the_region_redrawn_rows_included(cfg, store, monkeypatch):
    """A round's rows at its fixed design, of a family and a fine step that take many rows past the guard: every row's
    latent coordinates lie inside the region, and every row, a row drawn again past the guard among them, is one the
    restricted prior drew, whole, never a row whose time scale alone was drawn again (which would carry it out of the
    region along any direction the time scale loads on). The rows drawn again are counted; the generator a chunk draws
    designs from is left as it was, every row the design given; the share of the prior the region keeps and the share
    of it inside the guard are measured from a fixed seed, the generators left as they were."""
    prior, experiment = _prior(store, cfg), _experiment(1.0, 10.0)
    plain = _draws(cfg, prior, experiment, dt_nd_min=2.5e-5)
    with rng.seeded(7, _CPU):
        plain.z_score()
    column = len(cfg.params_dict) + cfg.rescale_idx["t_scale"]
    region = _box_region(plain, (0, column), quantiles=(0.1, 0.9))
    design = design_draws.designs_of(experiment, [(None, 10_000), ("tone", 10_000)])
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    held = torch.get_rng_state()
    draws = set_training.RowDraws(cfg, prior, experiment.family, grid, dt_exp=1.0, dt_nd_min=2.5e-5,
                                  log_params=_log_params(cfg), model_names=registry.get(_NAME).compiled.param_names,
                                  region=region, designs=design)
    kept, inside_guard = draws.region_shares(_CPU)
    assert torch.equal(torch.get_rng_state(), held), "the shares are measured from a seed of their own"
    assert 0.5 < kept < 0.75 and draws.inside.kept == kept, kept
    assert 0.0 < inside_guard < 1.0, inside_guard
    sampled = []
    sample = draws.inside.sample

    def recorded(shape):
        out = sample(shape)
        sampled.append(out.clone())
        return out

    monkeypatch.setattr(draws.inside, "sample", recorded)
    with rng.seeded(7, _CPU):
        draws.z_score()
        generator = torch.Generator().manual_seed(2)
        before = generator.get_state()
        rows = draws.chunk(generator, rows=256)
    assert torch.equal(generator.get_state(), before), "no design was drawn"
    assert rows.designs.frames.tolist() == [[10_000, 10_000]] * 256
    latent = rows.theta.double() * draws.theta_std + draws.theta_mean
    assert bool(set_training.inside_region(region, latent).all())
    assert draws.redrawn > 0, "the family and the fine step take rows past the guard"
    # every row is a whole row the restricted prior drew, the z-scoring's draws apart
    candidates = torch.cat(sampled[1:])
    theta = ((candidates.double() - draws.theta_mean) / draws.theta_std).float()
    for row in rows.theta:
        assert bool((theta == row).all(dim=1).any()), "a row is a whole draw of the restricted prior"
    first = sampled[1]
    assert not torch.equal(rows.theta, ((first.double() - draws.theta_mean) / draws.theta_std).float())
    # the z-scoring is the restricted prior's draws'
    assert torch.equal(draws.theta_mean, sampled[0].double().mean(dim=0))


def test_a_region_refusal_survives_copy_and_pickle():
    """A refusal of a round's region is copied, deep-copied and unpickled whole, as a refusal handed between threads or
    processes is: its class, its message, its reason kept apart from its advice, and its field, the level's when none is
    given and the one given otherwise."""
    for refusal in (set_training.RegionRefusal("The region keeps none of the prior.", "Raise the level."),
                    set_training.RegionRefusal("Too few rows lie inside the region.", "Narrow fewer directions.",
                                               field="n_directions")):
        for again in (copy.copy(refusal), copy.deepcopy(refusal), pickle.loads(pickle.dumps(refusal))):
            assert type(again) is set_training.RegionRefusal
            assert (str(again), again.message, again.reason, again.advice, again.field) == (
                str(refusal), refusal.message, refusal.reason, refusal.advice, refusal.field)
            assert again.args == refusal.args


# The code a kept set training is held to beside the trainer's own: the set path's own modules and the simulator the set
# call runs, each whole, then the shared functions and classes its draws, its simulation call, the features it reads and
# its networks run, and those that build a narrowing round's design.
_HELD_WHOLE = (
    "core.SBI.set_encoder", "core.SBI.design_draws", "core.SBI.set_simulation", "core.SBI.generic_set",
    "core.SBI.between_set", "core.SBI.statistic_sets", "core.SBI.statistics_graphs", "core.Solvers.fused",
    "core.Models.cuda_model", "core.SBI.clock",
)
_HELD_SHARED = (
    "core.Solvers.nvrtc.compile_ptx",
    "core.rng.seeded",
    "core.SBI.Priors.Product Prior.product_prior.ProductPrior",
    "core.SBI.Priors.log_uniform.LogUniform",
    "core.SBI.reparam.UnitToBoxTransform", "core.SBI.reparam.build_box_bijection",
    "core.SBI.reparam._resolve_log_params", "core.SBI.reparam._log_mask", "core.SBI.reparam.build_rescale_bijection",
    "core.SBI.reparam.KeptInverse", "core.SBI.reparam.kept_inverse", "core.SBI.reparam.build_inferred_bijection",
    "core.SBI.training_rows.pass_keys", "core.SBI.training_rows.fixed_generator",
    "core.SBI.Priors.user_prior.declared_inits", "core.SBI.Priors.user_prior.drawn_inits",
    "core.Helpers.model_store.is_random_start",
    "core.SBI.recordings.card_kernel", "core.SBI.recordings.channel_columns", "core.SBI.recordings.entry_scales",
    "core.SBI.recordings.into_entry_units", "core.SBI.recordings.settling", "core.SBI.reparam.resolved_log_params",
    "core.drives.Component", "core.drives._drive_unit", "core.drives.scale_source", "core.drives.entry_scale",
    "core.drives._setting_names", "core.drives.component_in_cell_units", "core.drives.constants_in_cell_units",
    "core.Helpers.units.dimension", "core.Helpers.units._token_dimensions", "core.Helpers.units._first_of",
    "core.Helpers.units._power", "core.Helpers.units.cell_unit", "core.Helpers.units.to_cell",
    "core.SBI.summaries.gen_stats", "core.SBI.statistics._logp",
    "core.SBI.statistics._resolve_dt", "core.SBI.statistics.SummaryStatistics",
    "core.SBI.statistics.derive_valid_flags",
    "core.SBI.hybrid.convolutions", "core.SBI.hybrid_training.build_flow", "core.SBI.set_records.build_networks",
    "core.SBI.set_rounds.designs_at", "core.SBI.set_inference.condition_of", "core.experiments.subset_of",
)


def _resolved(dotted: str):
    """What a dotted name of the code list names, as the digests read it: a module path and an attribute."""
    module, _, attr = dotted.rpartition(".")
    return getattr(importlib.import_module(module), attr)


def test_the_code_a_kept_set_training_is_held_to_names_the_trainer_and_the_code_it_runs():
    tree = ast.parse(inspect.getsource(set_training))
    defined = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    code = set_fit_state.SET_FIT_CODE
    mine = [name for name in code if name.startswith("core.SBI.set_training.")]
    assert {name.rpartition(".")[2] for name in mine} == defined
    # Beside the trainer's own, exactly these: a name dropped from the list fails here.
    assert len(set(code)) == len(code)
    assert sorted(set(code) - set(mine)) == sorted(_HELD_WHOLE + _HELD_SHARED)
    # A module named whole is a module, and none of its members is named besides; every other name is a function or a
    # class, whose own source is digested.
    assert all(isinstance(_resolved(name), types.ModuleType) for name in _HELD_WHOLE)
    assert not any(isinstance(_resolved(name), types.ModuleType) for name in mine + list(_HELD_SHARED))
    assert [name for name in code if name.rpartition(".")[0] in _HELD_WHOLE] == []
    assert set(set_fit_state.present_code()) == set(code)
    assert "unreadable" not in set(set_fit_state.present_code().values())


_KEPT_AT_IMPORT = """\
import importlib, json, sys
importlib.import_module(sys.argv[1])
from core.SBI import fit_state, set_fit_state
loaded = [name for name in set_fit_state.SET_FIT_CODE
          if name in sys.modules or name.rpartition(".")[0] in sys.modules]
print(json.dumps({"loaded": loaded, "kept": sorted(fit_state._LOADED)}))
"""


@pytest.mark.parametrize("first", ["core.SBI.set_training", "core.SBI.set_inference", "core.SBI.set_rounds"])
def test_the_code_a_kept_set_training_is_held_to_is_kept_as_loaded_whichever_module_comes_first(first, tmp_path):
    """In a fresh interpreter, whichever of the trainer, the inference from sets and the narrowing round is imported
    first, the import succeeds, and every name of the code list whose module is now loaded is kept as it was loaded, at
    an import, not read later at its first use: the modules that import the trainer keep their own names at the end of
    their import, the trainer's import the rest; once the round's module is loaded, every name is kept."""
    script = tmp_path / "kept_at_import.py"
    script.write_text(_KEPT_AT_IMPORT, encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, str(script), first], cwd=str(root), capture_output=True, text=True,
                          timeout=300, env={**os.environ, "PYTHONPATH": str(root)})
    assert done.returncode == 0, done.stderr[-4000:]
    got = json.loads(done.stdout.strip().splitlines()[-1])
    assert set(got["loaded"]) <= set(got["kept"]), sorted(set(got["loaded"]) - set(got["kept"]))
    if first == "core.SBI.set_rounds":
        assert set(set_fit_state.SET_FIT_CODE) <= set(got["kept"])


# ── the trainer's rules: the best state, the rate and the stop ───────────────────────────────────────────────────────
class _Encoder(torch.nn.Module):
    """A stand-in for the set encoder as the trainer's rules read it: one weight, and the range the training read
    (``seen_lo`` and ``seen_hi``, empty at the start, as the encoder holds them)."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.register_buffer("seen_lo", torch.full((2,), math.inf))
        self.register_buffer("seen_hi", torch.full((2,), -math.inf))


class _Flow(torch.nn.Module):
    """A stand-in for the flow as the trainer's rules read it: one weight."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))


_HISTORIES = ("training_loss", "validation_loss", "epoch_durations_sec", "learning_rate", "rows_dropped",
              "recordings_dropped", "batches", "calls", "time_scales_redrawn")


def _ruled(recipe: set_training.SetRecipe, *, max_passes: int = 1_000):
    """A stand-in for one set training (``set_training._Training``), made without its preparation, holding what the
    trainer's rules read and building and simulating nothing: an encoder and a flow of one weight each, a real Adam
    over the encoder's weight at the recipe's rate, the histories and counters a new training starts with, passes of
    no calls, and a clock read through ``elapsed`` that the test sets (``now``, in seconds)."""
    training = object.__new__(set_training._Training)
    training.encoder, training.estimator = _Encoder(), _Flow()
    training.params = [training.encoder.weight]
    training.optimizer = torch.optim.Adam(training.params, lr=recipe.lr)
    training.recipe, training.max_passes, training.redrawn_what = recipe, max_passes, "time scales"
    training.passes, training.best, training.best_state, training.stop = 0, math.inf, None, None
    training.since_best = training.since_change = training.halvings = 0
    training.halved = False
    training.history = {name: [] for name in _HISTORIES}
    training.validation_dropped = {"recordings": 0, "rows": 0}
    training.draws = SimpleNamespace(redrawn=0)
    training.calls = lambda: iter(())
    training.now = 0.0
    training.elapsed = lambda: training.now
    return training


def _pass(training, loss: float) -> None:
    """One pass as the trainer runs one (``_Training.run``): the pass, of no calls, its validation loss ``loss``, and
    the decision after it. The pass's training stands in: it sets the encoder's weight to the pass's number, the flow's
    to its negative, and widens the range read to that number either side, so that each pass's state is told by its
    number."""
    number = training.passes + 1
    with torch.no_grad():
        training.encoder.weight.fill_(number)
        training.estimator.weight.fill_(-number)
        training.encoder.seen_lo.fill_(-number)
        training.encoder.seen_hi.fill_(number)
    training.one_pass()
    training.history["validation_loss"].append(loss)
    training.history["epoch_durations_sec"].append(0.0)
    training.decide()


def _passes(training, *losses: float) -> None:
    for loss in losses:
        _pass(training, loss)


def _numbers(state: dict) -> tuple[float, float]:
    """The pass a kept state was taken at, told by its weights: the encoder's and the flow's."""
    return float(state["encoder"]["weight"]), float(state["estimator"]["weight"])


def _rate(training) -> float:
    return training.optimizer.param_groups[0]["lr"]


def _counts(training) -> tuple:
    """The passes without an improvement, for the patience and for the halving; the halvings counted; whether the rate
    was halved after the last pass; the stop."""
    return training.since_best, training.since_change, training.halvings, training.halved, training.stop


def _spread_stands_in(monkeypatch, training, fitted: list) -> None:
    """The end's element spread stands in: the validation's calls are none, and its fit records the rows handed to it
    and the encoder's weight and mode as it reads them."""
    training.validated = lambda: iter(())
    monkeypatch.setattr(set_records, "joined_rows", lambda parts: list(parts))
    monkeypatch.setattr(set_records, "fit_element_spread", lambda rows, encoder: fitted.append(
        (rows, encoder.weight.item(), encoder.training)) or "the spread")


def test_a_pass_better_by_more_than_the_least_change_keeps_its_state_as_the_best_and_resets_both_counts():
    """A pass whose validation loss is below the best by more than the recipe's least change is an improvement: its
    loss is the best, its encoder's and flow's states are kept as the best state, a copy the passes after it leave as
    it is, and both counts of passes without an improvement, the patience's and the halving's, start again at 0 from
    where each stood. The first finite loss is an improvement on none."""
    training = _ruled(set_training.SetRecipe(halve_after=2, stop_after=10, min_delta=0.25))
    _pass(training, 4.0)
    assert (training.best, _numbers(training.best_state), training.since_best, training.since_change) == \
        (4.0, (1.0, -1.0), 0, 0)
    # Three passes without an improvement, the rate halved after the second of them: the two counts stand apart.
    _passes(training, 4.0, 3.9, 4.0)
    assert (training.best, training.since_best, training.since_change, training.halvings) == (4.0, 3, 1, 1)
    _pass(training, 3.5)
    assert (training.best, _numbers(training.best_state), training.since_best, training.since_change) == \
        (3.5, (5.0, -5.0), 0, 0)
    best = training.best_state
    _passes(training, 3.5, 3.4)
    assert training.best_state is best and _numbers(best) == (5.0, -5.0)
    assert (training.passes, training.stop) == (7, None)


def test_a_pass_within_the_least_change_of_the_best_is_no_improvement():
    """A pass whose validation loss is below the best by the recipe's least change or by less is no improvement: the
    best and its state stay, and both counts go on by one. Below it by more, it is one."""
    training = _ruled(set_training.SetRecipe(halve_after=10, stop_after=20, min_delta=0.25))
    _pass(training, 4.0)
    best = training.best_state
    for count, loss in enumerate((3.9, 3.75), start=1):
        _pass(training, loss)
        assert training.best_state is best
        assert (training.best, training.since_best, training.since_change) == (4.0, count, count)
    _pass(training, 3.5)
    assert (training.best, _numbers(training.best_state), training.since_best, training.since_change) == \
        (3.5, (4.0, -4.0), 0, 0)


def test_the_rate_halves_after_halve_after_passes_without_improvement_and_the_halving_counts_once_a_pass_runs_at_it():
    """After the recipe's ``halve_after`` passes in a row without an improvement the rate is halved and the halving's
    count starts again, the patience's going on; the halving is counted once a pass runs at the halved rate, so that
    one made after the training's last pass is never counted. Each pass records the rate it ran at."""
    training = _ruled(set_training.SetRecipe(lr=1e-3, halve_after=2, stop_after=10, min_delta=0.25), max_passes=5)
    _passes(training, 1.0, 1.0)
    assert (_rate(training), _counts(training)) == (1e-3, (1, 1, 0, False, None))
    _pass(training, 1.0)
    assert (_rate(training), _counts(training)) == (5e-4, (2, 0, 0, True, None))
    _pass(training, 1.0)
    assert (_rate(training), _counts(training)) == (5e-4, (3, 1, 1, False, None))
    # The fifth pass is the last: the halving after it is made, and never counted.
    _pass(training, 1.0)
    assert (_rate(training), _counts(training)) == (2.5e-4, (4, 0, 1, True, "max_passes"))
    assert training.history["learning_rate"] == [1e-3, 1e-3, 1e-3, 5e-4, 5e-4]


def test_the_training_stops_for_patience_after_stop_after_passes_without_improvement_and_does_not_halve_on_that_pass():
    """After the recipe's ``stop_after`` passes in a row without an improvement the training stops for its patience,
    not a pass sooner, and the rate is not halved on that pass, though the halving's count has come round on it too."""
    training = _ruled(set_training.SetRecipe(lr=1e-3, halve_after=2, stop_after=4, min_delta=0.25))
    _passes(training, 1.0, 1.0, 1.0, 1.0)
    assert (training.passes, _rate(training), _counts(training)) == (4, 5e-4, (3, 1, 1, False, None))
    _pass(training, 1.0)
    assert (training.passes, _rate(training), _counts(training)) == (5, 5e-4, (4, 2, 1, False, "patience"))


def test_the_wall_clock_stops_a_training_past_its_cap_only_when_patience_has_not_and_warns(caplog):
    """A pass that ends past the recipe's wall-clock cap, the training's time read through ``elapsed``, stops it for
    the clock, warned as a training cut short; one that ends on the cap does not. A pass that ends past the cap and
    runs out the patience stops it for the patience, and nothing is warned."""
    recipe = set_training.SetRecipe(halve_after=10, stop_after=2, min_delta=0.25, wall_s=100.0)
    with caplog.at_level(logging.INFO, logger="core.SBI.set_training"):
        clocked = _ruled(recipe)
        clocked.now = 100.0
        _pass(clocked, 1.0)
        assert clocked.stop is None
        clocked.now = 100.5
        _pass(clocked, 1.0)
        assert (clocked.passes, clocked.stop) == (2, "wall_clock")
        warned = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
        assert len(warned) == 1, warned
        assert "wall-clock cap of 100 s, after 2 passes" in warned[0] and "cut short" in warned[0], warned
        caplog.clear()
        patient = _ruled(recipe)
        _passes(patient, 1.0, 1.0)
        patient.now = 500.0
        _pass(patient, 1.0)
        assert (patient.passes, patient.stop) == (3, "patience")
        assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == []


def test_the_most_passes_stop_a_training_last():
    """A training stops for its most passes after that many passes, not before, and only when neither its patience nor
    its wall-clock cap stops it on the same pass."""
    recipe = set_training.SetRecipe(halve_after=10, stop_after=2, min_delta=0.25, wall_s=100.0)
    improving = _ruled(recipe, max_passes=3)
    _passes(improving, 3.0, 2.0)
    assert improving.stop is None
    _pass(improving, 1.0)
    assert (improving.passes, improving.stop) == (3, "max_passes")
    patient = _ruled(recipe, max_passes=3)
    _passes(patient, 1.0, 1.0, 1.0)
    assert (patient.passes, patient.stop) == (3, "patience")
    clocked = _ruled(recipe, max_passes=3)
    _passes(clocked, 3.0, 2.0)
    clocked.now = 100.5
    _pass(clocked, 1.0)
    assert (clocked.passes, clocked.stop) == (3, "wall_clock")


def test_the_end_puts_back_the_best_state_and_keeps_the_range_every_pass_read(monkeypatch):
    """At the end the best pass's encoder and flow are put back, and the range the training read is kept as the last
    pass left it, every pass's widening in it, not as the best pass's state held it; both are left in evaluation, and
    the element spread is fitted after, on the encoder put back."""
    training = _ruled(set_training.SetRecipe(halve_after=10, stop_after=20, min_delta=0.25))
    _passes(training, 3.0, 2.0, 2.5, 1.9)
    assert _numbers(training.best_state) == (2.0, -2.0)
    assert (float(training.best_state["encoder"]["seen_hi"][0]), float(training.encoder.seen_hi[0])) == (2.0, 4.0)
    fitted = []
    _spread_stands_in(monkeypatch, training, fitted)
    assert training.finish() == "the spread"
    encoder, estimator = training.encoder, training.estimator
    assert (encoder.weight.item(), estimator.weight.item()) == (2.0, -2.0)
    assert torch.equal(encoder.seen_lo, torch.full((2,), -4.0)) and torch.equal(encoder.seen_hi, torch.full((2,), 4.0))
    assert not encoder.training and not estimator.training
    assert fitted == [([], 2.0, False)]


def test_with_no_finite_validation_loss_the_end_keeps_the_last_state_and_warns(monkeypatch, caplog):
    """A validation loss that is not finite, infinite as when no row of the validation held a finite recording, or not
    a number, is never an improvement: when no pass's was finite there is no best state, and the end keeps the last
    pass's encoder and flow and the range they read, warned once, and fits the element spread all the same."""
    training = _ruled(set_training.SetRecipe(halve_after=10, stop_after=20, min_delta=0.25))
    _passes(training, math.inf, math.nan, math.inf)
    assert (training.best, training.best_state, training.since_best, training.since_change) == (math.inf, None, 3, 3)
    fitted = []
    _spread_stands_in(monkeypatch, training, fitted)
    with caplog.at_level(logging.WARNING, logger="core.SBI.set_training"):
        assert training.finish() == "the spread"
    encoder = training.encoder
    assert (encoder.weight.item(), training.estimator.weight.item()) == (3.0, -3.0)
    assert torch.equal(encoder.seen_hi, torch.full((2,), 3.0))
    assert fitted == [([], 3.0, False)]
    warned = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warned) == 1 and "no validation loss of the training was finite" in warned[0], warned
    assert "last state is kept" in warned[0], warned


def _restored(kept, folder: Path):
    """``kept``'s last pass kept as the trainer keeps one (``take``, saved and read back in ``folder`` by the kept
    training's own save and load, with the time trained so far) and put back into a new training of the same recipe
    and most passes (``restore``), which is handed the generators the pass held and the time."""
    kept.generators = lambda: {"training": "its state"}
    kept.settings, kept.network, kept.started_at = {"seed": 5}, "0" * 16, 1.0
    snapshot, start = kept.take()
    assert start == {"settings": {"seed": 5}, "network": "0" * 16, "started": 1.0}
    folder.mkdir()
    fit_state.save_state(folder, {**snapshot, "wall_seconds": 321.0, "processes": 1})
    resumed, put = _ruled(kept.recipe, max_passes=kept.max_passes), []
    resumed.put_generators = put.append
    resumed.restore(fit_state.load_state(folder))
    assert (resumed.wall_before, put) == (321.0, [{"training": "its state"}])
    return resumed


def test_a_kept_pass_puts_back_the_counts_the_best_and_the_rate(tmp_path):
    """A pass kept as the trainer keeps one (``take``, saved and read back as a kept training's state is) and put back
    into a new training (``restore``) gives it the passes, the best loss and state, both counts of passes without an
    improvement, the halvings, those counted and the one made after the pass and not yet counted, the rate and the
    optimiser's moments, the networks, the histories, the validation's dropped counts, the time trained so far and the
    generators; the next pass then goes as it goes in the training never stopped. A training kept at its stop is put
    back stopped, so that it trains no pass more."""
    recipe = set_training.SetRecipe(lr=1e-3, halve_after=2, stop_after=10, min_delta=0.25)
    kept = _ruled(recipe)
    # The best at the second pass; the rate halved after the fourth, that halving counted as the fifth runs at it, and
    # halved again after the sixth, the pass kept.
    _passes(kept, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    kept.encoder.weight.grad = torch.ones(1)
    kept.optimizer.step()
    kept.validation_dropped = {"recordings": 3, "rows": 2}
    resumed = _restored(kept, tmp_path / "running")
    assert (resumed.passes, resumed.best, _numbers(resumed.best_state)) == (6, 1.0, (2.0, -2.0))
    assert _counts(resumed) == _counts(kept) == (4, 0, 1, True, None)
    assert _rate(resumed) == _rate(kept) == 2.5e-4
    mine, theirs = resumed.optimizer.state_dict(), kept.optimizer.state_dict()
    assert mine["param_groups"] == theirs["param_groups"] and list(mine["state"]) == list(theirs["state"]) == [0]
    assert set(mine["state"][0]) == set(theirs["state"][0])
    assert all(torch.equal(mine["state"][0][name], theirs["state"][0][name]) for name in theirs["state"][0])
    _same_state(resumed.encoder, kept.encoder)
    _same_state(resumed.estimator, kept.estimator)
    np.testing.assert_equal(resumed.history, kept.history)
    assert resumed.validation_dropped == {"recordings": 3, "rows": 2}
    for training in (kept, resumed):
        _pass(training, 1.0)
    assert _counts(resumed) == _counts(kept) == (5, 1, 2, False, None)
    assert _rate(resumed) == _rate(kept) == 2.5e-4
    np.testing.assert_equal(resumed.history, kept.history)
    # Kept at the pass its patience ran out on: put back stopped.
    stopped = _ruled(set_training.SetRecipe(halve_after=10, stop_after=2, min_delta=0.25))
    _passes(stopped, 1.0, 1.0, 1.0)
    again = _restored(stopped, tmp_path / "stopped")
    assert (again.passes, again.best) == (3, 1.0)
    assert _counts(again) == _counts(stopped) == (2, 2, 0, False, "patience")


# ── the built-in sizes, and a training's place in an average ─────────────────────────────────────────────────────────
def test_the_built_in_sizes_are_those_that_passed():
    """A training given none of its sizes takes those the development training passed with: a pass of 32,768 rows, a
    validation of 4,096, a wall-clock cap of six hours and at most 1,000 passes, its frames left to be measured."""
    knobs = set_training.resolved_knobs(wall_s=None, pass_rows=None, validation_rows=None, batch_frames=None,
                                        call_frames=None, max_passes=None)
    assert knobs == {"wall_s": 21_600.0, "pass_rows": 32_768, "validation_rows": 4_096, "batch_frames": None,
                     "call_frames": None, "max_passes": 1_000}
    assert (set_training.PASS_ROWS, set_training.VALIDATION_ROWS, set_training.MAX_PASSES) == (32_768, 4_096, 1_000)
    assert set_training.SetRecipe().wall_s == 21_600.0


def test_the_trainers_code_names_averaging():
    """A training's place in an average is a class of the trainer's own, named in the code a kept set training is held
    to as every function and class of the trainer is, in the module's order, and read."""
    tree = ast.parse(inspect.getsource(set_training))
    defined = [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    named = [name.rpartition(".")[2] for name in set_fit_state.SET_FIT_CODE if name.startswith("core.SBI.set_training.")]
    assert "Averaging" in defined and "core.SBI.set_training.Averaging" in set_fit_state.SET_FIT_CODE
    assert named == defined
    assert set_fit_state.present_code()["core.SBI.set_training.Averaging"] != "unreadable"


class _SavingTraining:
    """A stand-in for the trainer's training (``set_training._Training``) that builds and simulates nothing: its
    preparation keeps the settings it is handed, its run saves one pass as the trainer saves one and, when ``halt``,
    stops like a Ctrl-C right after that save, and its end gives no element spread."""
    halt = False
    draws = SimpleNamespace(theta_mean=None, theta_std=None)
    encoder = estimator = None

    def __init__(self, **_kwargs):
        self.settings, self.kernels, self.passes, self.best, self.stop = {}, _KERNEL, 1, 1.0, "max_passes"

    def prepare(self, settings, _resume_pair, _kernel):
        self.settings = dict(settings)

    def run(self, session):
        summary = {"training_loss": [1.0], "validation_loss": [1.0], "epoch_durations_sec": [1.0]}
        session.save_pass(lambda: ({"passes": 1, "summary": summary},
                                   {"settings": self.settings, "network": "0" * 16, "started": time.time()}))
        if self.halt:
            raise KeyboardInterrupt

    def finish(self):
        return None

    def elapsed(self) -> float:
        return 1.0

    def training_block(self, _session, _spread) -> dict:
        return {}

    def release(self) -> None:
        pass


def test_a_kept_training_records_its_place_in_an_average(cfg, store, monkeypatch):
    """A training handed its place in an average records the place's own block under ``averaging`` in its kept
    training's record and in its posterior's record; one handed none records none. The trainer runs on the processor,
    its training standing in (``_SavingTraining``), each run saving one pass: stopped right after it, the kept training
    is read back; let run, the posterior's record is handed the block. A kept training of an average resumed without its
    place, or in another, is refused under the kept training, before anything is built."""
    prior, experiment = _prior(store, cfg), _experiment()
    written = []
    monkeypatch.setattr(set_training, "_Training", _SavingTraining)
    monkeypatch.setattr(set_training.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(set_training.rng, "seeded", lambda *_args, **_kwargs: contextlib.nullcontext())
    monkeypatch.setattr(set_records, "write_set_posterior",
                        lambda *_args, **kwargs: written.append(kwargs["config"]) or SimpleNamespace(id="p", name=""))
    place = set_training.Averaging("avg", 3, 2, (4, 5, 6), ("20260101T000000",), ("avg_1", "", "avg_3"), "avg")
    block = place.as_config()
    assert block == {"average": "avg", "trainings": 3, "member": 2, "seeds": [4, 5, 6], "finished": ["20260101T000000"],
                     "names": ["avg_1", "", "avg_3"], "asked": "avg"}
    assert set_training.Averaging.from_config(json.loads(json.dumps(block))) == place
    for broken in ({**block, "names": ["avg_1", "avg_2"]}, {**block, "names": ["avg_1", 2, "avg_3"]},
                   {**block, "asked": None}, {key: value for key, value in block.items() if key != "asked"}):
        with pytest.raises(Refusal) as refused:
            set_training.Averaging.from_config(broken)
        assert refused.value.field == "resume_fit" and "cannot be read" in str(refused.value), str(refused.value)

    def train(averaging, resume_fit=None):
        return set_training.trained_posterior(
            cfg, prior, experiment, sets=(("generic", None),), learned=True, seed=5, wall_s=None, pass_rows=64,
            validation_rows=32, batch_frames=4096, call_frames=2 ** 19, max_passes=2, device="cuda", name="",
            note="", store=store, resume_fit=resume_fit, if_name_taken="refuse", averaging=averaging)

    for averaging in (place, None):
        held = None if averaging is None else averaging.as_config()
        monkeypatch.setattr(_SavingTraining, "halt", True)
        with pytest.raises(KeyboardInterrupt) as stop:
            train(averaging)
        (kept,) = set_fit_state.kept_set_fits(store)
        assert kept.id == stop.value.kept_fit.id and kept.config.get("averaging") == held
        store.delete("fit", kept.id)
        monkeypatch.setattr(_SavingTraining, "halt", False)
        train(averaging)
        assert written[-1].get("averaging") == held
        assert set_fit_state.kept_set_fits(store) == []
    monkeypatch.setattr(_SavingTraining, "halt", True)
    with pytest.raises(KeyboardInterrupt):
        train(place)
    (kept,) = set_fit_state.kept_set_fits(store)
    monkeypatch.setattr(set_training, "_Training", None)
    for other in (None, replace(place, member=3, finished=("20260101T000000", "20260101T000001"))):
        with pytest.raises(Refusal) as refused:
            train(other, resume_fit=kept.id)
        assert refused.value.field == "resume_fit" and "average" in str(refused.value), str(refused.value)


def test_seeded_restores_the_callers_rng():
    """Seed ONCE, let the stream run on inside the block, and hand the caller's RNG back on the way out. The tool's
    own tests call main(argv) in-process, so a leaked seed would make one test's numbers depend on which tests ran
    before it; and a set training's call draws its parameters inside such a block, so the caller's own streams must
    come back as they went in."""
    dev = config.cpu_device().device
    torch.manual_seed(1234)
    np.random.seed(1234)
    before_t, before_n = torch.randn(3), np.random.rand(3)

    torch.manual_seed(1234)
    np.random.seed(1234)
    with rng.seeded(7, dev):
        a_t, a_n = torch.randn(3), np.random.rand(3)
        onward_t = torch.randn(3)                     # the stream RUNS ON inside the block
    after_t, after_n = torch.randn(3), np.random.rand(3)
    assert torch.equal(after_t, before_t) and np.array_equal(after_n, before_n), \
        "seeded() did not hand the caller's RNG back"

    with rng.seeded(7, dev):
        b_t, b_n = torch.randn(3), np.random.rand(3)
        assert torch.equal(torch.randn(3), onward_t), "the same seed must replay the same stream"
    assert torch.equal(a_t, b_t) and np.array_equal(a_n, b_n)
    assert not torch.equal(a_t, before_t), "the seed inside the block must actually take effect"


@pytest.mark.gpu
def test_a_cpu_seeded_block_leaves_every_cuda_generator_alone():
    """``torch.manual_seed`` reseeds EVERY CUDA device as well as the CPU, and a CPU block forks no CUDA generator --
    ``fork_rng(devices=[cpu])`` raises -- so a ``seeded(seed, cpu)`` that called it would leave each card's generator
    pinned at the block's seed: two CPU blocks at seed 5, each followed by a CUDA draw, would draw identical CUDA
    numbers, through the context whose whole job is to hand the caller's streams back. A CPU block seeds the CPU
    generator and numpy only."""
    cpu = config.cpu_device().device
    before = [torch.cuda.get_rng_state(i) for i in range(torch.cuda.device_count())]
    with rng.seeded(5, cpu):
        first = torch.randn(3)
    with rng.seeded(5, cpu):
        assert torch.equal(torch.randn(3), first), "the CPU seed must still take effect"
    after = [torch.cuda.get_rng_state(i) for i in range(torch.cuda.device_count())]
    assert all(torch.equal(a, b) for a, b in zip(before, after)), \
        "a CPU seeded() block reseeded a CUDA generator and did not restore it"
