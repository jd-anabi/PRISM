"""The set trainer (core/SBI/set_training.py), its kept trainings (core/SBI/set_fit_state.py) and its posterior's record
(core/SBI/set_records.py): a posterior trained on fresh rows every batch, each row a set of recordings drawn from an
experiment's family and simulated on the card, its fit saved after every pass and resumed to the same bits.

WHAT THESE LOCK DOWN.
On the card, for the typed 3D model on its master box and its development family cut to recordings of 1 to 2 s:
    * the frames a batch holds, measured where the memory limit leaves 256 MiB beside the statistics' graphs, are a
      power of two, and a batch of that many frames of the shortest recordings, its results with it, fits that room;
    * at a pass of 64 rows, a validation of 32 rows and two passes, a training writes its posterior, a record of the
      mode "sets" that loads back whole, and removes its kept fit;
    * the validation set is simulated again every pass and once more for the element spread, the same bits each time,
      and the first pass's recordings, which the scaling is fitted on, are simulated twice, the same bits;
    * a training stopped after its first pass resumes, its frames budget read from the kept fit while the card's memory
      reads otherwise, to the same bits as the training that never stopped;
    * a row none of whose recordings is finite is left out of the loss and counted, and so is each recording that is
      not finite.
On the processor:
    * a resume refuses a kept training whose code, family or prior differs, before anything is built or simulated;
    * a family too short for the readers chosen is refused before anything runs;
    * a pass's batches hold their frames budget, a row at least, in the order drawn, and the pass its rows;
    * today's lists of kept trainings skip a set fit, which the set trainer's own list holds;
    * a kept set training's lines name no simulation set: a stop before its first pass and a resume say their own;
    * today's posterior loader refuses a set posterior by its mode, and the set loader refuses another mode, model, box,
      simulator, record clock or set version;
    * the posterior's record holds the family, the sets with their versions, the simulator and the clock;
    * time scales that would take a row's longest recording past the fine-step guard are drawn again, and counted;
    * the parameters are z-scored by the mean and spread of 65,536 seeded draws;
    * the code a kept set training is held to names every function and class of the trainer.

Everything is written to the suites' temp store; the models are registered from their files and taken out again.
"""
import ast
import hashlib
import inspect
import json
import logging
import math
import time
from collections import Counter, defaultdict
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from core import cli, config, experiments, registry, rng
from core.artifacts import ArtifactStore, use_store
from core.experiments import Box, read_experiment
from core.refusals import Refusal
from core.SBI import (clock, design_draws, fit_state, hybrid, hybrid_training, pipeline, reparam, set_fit_state,
                      set_records, set_simulation, set_training, statistic_sets)
from core.SBI.set_encoder import flags_of
from core.Solvers import fused
from tests._fixtures import _prior_artifact

_NAME = "HAIRBUNDLEGATINGSPRING3D"
_SEED = 11
# A tiny training: a pass of 64 rows, a validation of 32, two passes.
_TINY = dict(pass_rows=64, validation_rows=32, max_passes=2)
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
        for name in ("present", "frames", "condition", "kind", "entry", "settings", "sign"):
            _hashed(h, getattr(value, name))
        h.update(repr(value.entry_points).encode())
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
                     for name in ("frames", "row", "slot", "traces", "drive", "statistics", "offset", "log_scale",
                                  "finite")])


@pytest.fixture(scope="module")
def tiny(cfg, tmp_path_factory):
    """A tiny training on the card, in a store of its own, every simulation call it made recorded: what it was handed
    and what it gave."""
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
        loaded = set_training.train_sets(cfg, prior, _experiment(), seed=_SEED, name="tiny", **_TINY)
        yield SimpleNamespace(store=store, prior=prior, loaded=loaded, calls=list(calls))


# ── on the card ──────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_a_batch_of_the_frames_measured_fits_the_room_it_was_measured_in(cfg, monkeypatch):
    """The frames a batch holds, measured where the memory limit leaves 256 MiB beside the statistics' graphs, are a
    power of two, and the encoder's and the flow's forward and backward over a batch of that many frames of the
    family's shortest recordings, where a frame weighs the most, with the batch's results, stay inside that room."""
    room = 2 ** 28
    monkeypatch.setattr(pipeline, "sim_memory_budget_elements",
                        lambda device, dtype: (set_simulation.STATISTICS_BYTES + room) // 4)
    experiment, card = _experiment(), torch.device("cuda")
    n = len(cfg.params_dict) + len(cfg.rescale_params)
    grid = design_draws.length_grid(experiment.family.length, experiment.frame_interval)
    with rng.seeded(_SEED, card):
        encoder, estimator = set_records.build_networks(
            set_training.encoder_shape(experiment, _GENERIC, learned=True, n_params=n), flags_of(_GENERIC), card)
        frames = set_training.measured_batch_frames(encoder, estimator, experiment.family, grid, n_params=n,
                                                    card=card)
        count = frames // grid[0]
        assert frames & (frames - 1) == 0 and count >= 1, frames
        peak = set_training._peak(encoder, estimator, experiment.family, grid[0], count, n, card)
    results = count * (grid[0] * 4 * (1 + len(experiment.family.entry_points)) + 4 * encoder.n_numbers + 25)
    assert peak + results <= room, (frames, peak, results)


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
    frames = training["batch_frames"]
    assert frames >= 1 and frames & (frames - 1) == 0, frames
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
    made, count = defaultdict(set), Counter()
    for given, gave in tiny.calls:
        made[given].add(gave)
        count[given] += 1
    # The same inputs gave the same bits every time.
    assert [given for given, gave in made.items() if len(gave) != 1] == []
    training = tiny.loaded.manifest.body["training"]
    first, second = training["batches"]
    passes = training["passes"]
    # The validation's batches, simulated once a pass and once more for the element spread; the first pass's, at its
    # preparation (the scaling's numbers) and again to train on; the second pass's, once.
    held = Counter(count.values())
    assert set(held) <= {1, 2, passes + 1}, held
    assert (held[2], held[1]) == (first, second), (held, training["batches"])
    assert held[passes + 1] >= 1


@pytest.mark.gpu
def test_a_training_stopped_after_a_pass_resumes_to_the_same_bits(cfg, store, monkeypatch):
    prior, experiment = _prior(store, cfg), _experiment()
    # The card's memory, as the budget reads it: enough beside the statistics' graphs for several batches a pass.
    reading = int((set_simulation.STATISTICS_BYTES + 0.4 * 2 ** 30) / 4)
    monkeypatch.setattr(pipeline, "sim_memory_budget_elements", lambda device, dtype: reading)
    save_pass = set_fit_state.SetFitSession.save_pass

    def stop_after_the_first(self, take):
        save_pass(self, take)
        if self.passes == 1:
            raise KeyboardInterrupt

    with monkeypatch.context() as stopping:
        stopping.setattr(set_fit_state.SetFitSession, "save_pass", stop_after_the_first)
        with pytest.raises(KeyboardInterrupt) as stopped:
            set_training.train_sets(cfg, prior, experiment, seed=_SEED, name="resumed", **_TINY)
    note = stopped.value.kept_fit
    assert (note.passes, note.resumed) == (1, False)
    (kept,) = set_fit_state.kept_set_fits(store)
    assert (kept.id, kept.can_resume, kept.passes) == (note.id, True, 1)
    recorded = kept.identity["settings"]["batch_frames"]
    whole = set_training.train_sets(cfg, prior, experiment, seed=_SEED, name="whole", batch_frames=recorded, **_TINY)
    assert whole.manifest.body["training"]["batches"][0] >= 2, whole.manifest.body["training"]["batches"]
    # The card's memory now reads otherwise, twice as much, which a measurement would read as a larger budget of frames.
    monkeypatch.setattr(pipeline, "sim_memory_budget_elements", lambda device, dtype: 2 * reading)
    resumed = set_training.train_sets(cfg, prior, experiment, seed=_SEED, name="resumed", resume_fit=kept.id,
                                      **_TINY)
    training = resumed.manifest.body["training"]
    assert (training["batch_frames"], training["resumed_fit"], training["passes"]) == (recorded, True, 2)
    assert training["batches"] == whole.manifest.body["training"]["batches"]
    _same_state(resumed.encoder, whole.encoder)
    _same_state(resumed.estimator, whole.estimator)
    assert training["best_validation_loss"] == whole.manifest.body["training"]["best_validation_loss"]
    assert set_fit_state.kept_set_fits(store) == []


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
    loaded = set_training.train_sets(cfg, _prior(store, cfg), _experiment(), seed=_SEED, batch_frames=2 ** 17,
                                     **_TINY)
    training = loaded.manifest.body["training"]
    dropped, batches = training["dropped"], training["batches"]
    # Every simulation call is counted once by the training: the first pass's at its preparation and again to train
    # on, and the validation's once a pass and once more for the element spread, beside the second pass's.
    passes = training["passes"]
    for what in ("recordings", "rows"):
        each = dropped[what]
        assert blanked[what] == 2 * each[0] + each[1] + (passes + 1) * dropped["validation_" + what], (what, dropped)
    assert all(rows >= count for rows, count in zip(dropped["rows"], batches)), (dropped, batches)
    assert dropped["validation_rows"] >= 1
    assert trained["rows"] == passes * 64 - sum(dropped["rows"])


# ── a kept set training, by hand ─────────────────────────────────────────────────────────────────────────────────────
def _identity(cfg, prior, experiment):
    return set_training.fit_identity(cfg, prior, experiment, sets=(("generic", None),), learned=True, seed=_SEED,
                                     batch_frames=4096, **_TINY)


def _kept_set_fit(store, cfg, prior, experiment) -> str:
    """A kept set training of ``prior`` and ``experiment``, stopped after its first pass, as the trainer keeps one."""
    identity = _identity(cfg, prior, experiment)
    session = set_fit_state.SetFitSession(store, identity={k: v for k, v in identity.items() if k != "settings"},
                                          region=None, posterior_name="", note="", cfg=cfg, config={},
                                          parents={"prior": prior.id}, fingerprints={})
    summary = {"training_loss": [1.0], "validation_loss": [1.0], "epoch_durations_sec": [1.0]}
    session.save_pass(lambda: ({"passes": 1, "summary": summary},
                               {"settings": identity["settings"], "network": "0" * 16, "started": time.time()}))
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


def test_a_family_too_short_for_its_readers_is_refused_before_anything_runs(cfg, store, nothing_built):
    prior = _prior(store, cfg)
    # 400 frames, fewer than the learned part's spectrogram reads; 2, fewer than the generic set reads.
    for (lo, hi), learned, fewest in (((0.4, 0.5), True, "513"), ((0.002, 0.003), False, "4")):
        with pytest.raises(Refusal) as refused:
            set_training.train_sets(cfg, prior, _experiment(lo, hi), learned=learned, seed=_SEED, **_TINY)
        assert refused.value.field == "experiment"
        assert fewest in str(refused.value), str(refused.value)
    assert [row for row in store.list("posterior")] == [] and [row for row in store.list("fit")] == []


def test_batches_hold_their_frames_budget_and_a_pass_its_rows():
    family = _experiment().family
    grid = design_draws.length_grid(family.length, 1e-3)
    generator = torch.Generator().manual_seed(3)
    drawn = []

    def draw():
        first = len(drawn) * set_training.CHUNK_ROWS
        rows = set_training.CHUNK_ROWS
        made = set_training.Rows(theta=torch.arange(first, first + rows, dtype=torch.float32)[:, None],
                                 nd=torch.zeros(rows, 1), rescale=torch.zeros(rows, 1),
                                 designs=design_draws.draw_designs(family, rows, generator, grid))
        drawn.append(made)
        return made

    budget = 90_000
    for _pass in range(2):
        start = len(drawn) * set_training.CHUNK_ROWS
        batches = list(set_training.pass_batches(draw, 150, budget))
        assert sum(batch.count for batch in batches) == 150
        # The rows in the order drawn, a pass starting at the first row of the first chunk it drew.
        order = torch.cat([batch.theta[:, 0] for batch in batches])
        assert torch.equal(order, torch.arange(start, start + 150, dtype=torch.float32))
        for batch, after in zip(batches, batches[1:]):
            held = int(batch.frames().sum())
            # Within the budget, a row at least; and no longer, or the next row would have fitted.
            assert held <= budget or batch.count == 1, (held, batch.count)
            assert held + int(after.frames()[0]) > budget
        assert int(batches[-1].frames().sum()) <= budget or batches[-1].count == 1
    # A row alone past the budget is a batch of its own.
    assert set_training.batch_length(torch.tensor([5, 3, 2]), 4, 10) == 1
    assert set_training.batch_length(torch.tensor([1, 3, 2]), 4, 10) == 2
    assert set_training.batch_length(torch.tensor([1, 1, 1]), 4, 2) == 2


def test_todays_lists_of_kept_trainings_skip_a_set_fit(cfg, store):
    prior = _prior(store, cfg)
    kept = _kept_set_fit(store, cfg, prior, _experiment())
    assert fit_state.kept_fits(store) == []
    assert fit_state.matching_kept_fits(store, {}) == []
    with pytest.raises(Refusal) as refused:
        fit_state.kept_fit(store, kept)
    assert refused.value.field == "resume_fit"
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


def test_todays_posterior_loader_refuses_a_set_posterior(cfg, store):
    loaded = _written_posterior(store, cfg, _prior(store, cfg))
    with pytest.raises(Refusal) as refused:
        store.load_posterior(cfg, loaded.id)
    assert refused.value.field == "posterior"
    assert "SETS mode" in str(refused.value), str(refused.value)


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


@pytest.mark.parametrize("edit, said", [
    (lambda m: m["body"].update(mode="spontaneous"), "mode"),
    (lambda m: m["config"].update(model="NADROWSKI"), "model"),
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
                fused.refuse_past_the_guard(clock.frame_clock(1.0, t, frames, 2.5e-5, 0, frames))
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


def test_the_code_a_kept_set_training_is_held_to_names_every_function_of_the_trainer():
    tree = ast.parse(inspect.getsource(set_training))
    defined = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    named = {name.rpartition(".")[2] for name in set_fit_state.SET_FIT_CODE if name.startswith("core.SBI.set_training.")}
    assert defined - named == set(), sorted(defined - named)
    assert set(set_fit_state.present_code()) == set(set_fit_state.SET_FIT_CODE)
    assert "unreadable" not in set(set_fit_state.present_code().values())
