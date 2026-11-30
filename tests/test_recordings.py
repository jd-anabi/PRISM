"""An observation's recordings, simulated for a model of one's own from an experiment (core/SBI/recordings.py), and the
memory planner's count of a long settling.

WHAT THESE LOCK DOWN
    * One spontaneous recording of one row is today's simulated observation, bit for bit: the observation that
      orchestrator.generate_observations itself makes of the cell, from a simulation on the same record clock.
    * A driven recording hands the simulator today's forced drive for its condition's settings, bit for bit, the drive
      generate_observations hands its forced run, and traces that run; its drive at the frames is its condition's, in
      the entry point's unit, newtons. A drive of a step and a tone is handed as it is returned: at the frames, times
      the entry point's scale, the one is the other.
    * Each recording has its own length, and so its own count of frames, found by rounding.
    * A measurement noise of 0 draws nothing and leaves every channel as the noiseless path makes it, bit for bit; a
      noise above 0 is white and Gaussian, of that standard deviation, drawn from one generator of its own for the
      call, so that each recording's noise is its own and the simulations draw as they would without it. The channels
      are made out of place: the kept states and the parameters are as they were after them.
    * What the model, its box or its units cannot take is refused before anything is simulated: a condition on an entry
      point the model does not declare, or any condition for a model that declares none, under the experiment, naming
      the condition, the entry point and the model; a channel scaled or offset by a parameter the box does not declare,
      under the bounds, naming the channel and the parameter; a channel's expression naming an entry point; units that
      cannot express a setting; a drive whose scale the box gives neither way; a box that declares t_offset or
      f_offset, which the forced mode applies to its drive and an experiment's drive never reads, for a design that
      drives a recording, under the bounds, naming the column; and a settling too long to simulate.
    * Each recording draws its own starts, in order, unless starts are given, and then every recording starts there.
    * Many rows run on the clock of a step per row, in one simulation of them all, each at its own time scale, with one
      count of frames.
    * The memory planner counts the settling as the one segment it is: a run's settling is integrated in one segment of
      steady_idx + 1 rows however long it is, and its recorded part in segments of at most CHUNK_LEN steps, so the
      largest segment the solver holds is whichever of the two is the larger, as the record clock's own plan says. A
      settling of 200,000 steps is counted as 200,001 rows. Every box on disk whose settling fits in a segment is
      planned exactly as it was, at its shortest and at its longest recording: every shipped box but those of the two
      test models, SHM and SHM2, which are planned larger.
    * Only the recordings path reaches the drives of an experiment: under core/, only core/SBI/recordings.py and the
      fused simulator it runs import core.drives, directly or through each other, and nothing imports
      core.SBI.recordings.

Nothing here writes a file but today's observations, which generate_observations writes into a store of the test's own.
The models of one's own are registered from their files, as the window registers them, and the one model written here
is registered in memory; each is taken out again. Where what is simulated does not matter, a stand-in for gen_obs
simulates nothing, and the tests stay fast.
"""
import ast
import inspect
import math
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core import cli, config, forcing, orchestrator, registry
from core.experiments import Channel, ComponentSpec, Condition, Recording, read_experiment
from core.Helpers import file_manager, helpers, model_store, units
from core.Models import user_model
from core.refusals import Refusal
from core.rng import seeded
from core.SBI import clock, pipeline, recordings
from core.SBI.Priors.user_prior import drawn_inits

REPO = Path(__file__).resolve().parents[1]
_NAME = "HAIRBUNDLEGATINGSPRING3D"
# The two test models of one's own, whose boxes have time scales in seconds and so a settling of 200,000 steps.
_TEST_MODELS = ("shm", "shm2")
_CPU = torch.device("cpu")
_F32, _F64 = torch.float32, torch.float64
_SEED = 20261126                              # the seed of torch's and numpy's streams wherever a seed is set


@pytest.fixture(scope="module")
def models():
    """Every model of one's own registered from its file, the typed 3D model and the test models SHM and SHM2 among
    them, as the window and the command line register them. The models this registered are taken out again when the
    module ends."""
    before = set(registry.user_model_names())
    registry.load_user_models()
    try:
        assert {_NAME, "SHM", "SHM2"} <= set(registry.user_model_names()), registry.load_errors
        yield
    finally:
        for name in set(registry.user_model_names()) - before:
            registry.unregister(name)


@pytest.fixture
def typed(models):
    """The typed 3D model's registry entry."""
    return registry.get(_NAME)


def _config(bounds: str, cell: str, *, model: str = _NAME):
    """A configuration of ``model`` made from its bounds file ``bounds``, as the inference steps make one, on the CPU in
    single precision, with its cell ``cell`` put in."""
    labels = config.VALID_LABELS[config.VALID_MODELS.index(model)]
    hw = config.DeviceConfig(device=_CPU, dtype=_F32, batch_size=8)
    cfg = cli.make_sim_config(model, labels, registry.state_dep_drift(model), str(config.bounds_folder(model) / bounds),
                              hw=hw)
    cli.load_and_validate_gt(cfg, str(config.cells_folder(model) / cell))
    return cfg


def _acceptance():
    """The typed 3D model's shipped acceptance experiment: the channel x at x_scale, and the tone, 2 pN at 31.64 Hz."""
    return read_experiment(config.experiments_folder(_NAME) / "acceptance.json")


def _cell_rescale(cfg) -> torch.Tensor:
    """The loaded cell's dimensional values as one row, in the box's order."""
    return torch.tensor([[value for value, _limits in cfg.rescale_params.values()]], dtype=cfg.hw.dtype)


def _run(spec, experiment, cfg, **given):
    """``simulate_recordings`` of ``experiment`` at the loaded cell of ``cfg``, one row from the cell's initial
    conditions, in the box's units, at its longest time scale and in the configuration's dtype, but for what ``given``
    says otherwise."""
    kwargs = dict(nd=cfg.params_tensor, rescale=_cell_rescale(cfg), rescale_idx=cfg.rescale_idx, inits=cfg.inits_tensor,
                  tokens=cfg.units_dict, t_scale_hi=cfg.t_scale_bounds[1], dtype=cfg.hw.dtype)
    kwargs.update(given)
    nd, rescale, rescale_idx = kwargs.pop("nd"), kwargs.pop("rescale"), kwargs.pop("rescale_idx")
    return recordings.simulate_recordings(spec, experiment, nd, cfg.nd_idx, rescale, rescale_idx, **kwargs)


def _closed(title, figure):
    """A figure sink that closes each figure it is handed, so that none is left open."""
    import matplotlib.pyplot as plt
    plt.close(figure)


def _today(cfg, seconds: float, store):
    """Today's simulated observation of ``seconds`` of the loaded cell: made by orchestrator.generate_observations
    itself, written to ``store``, a store of the test's own, and read back. Its trace is (1, frames)."""
    cfg.T_obs = seconds * cfg.get_unit_conversion_factor("s")
    return orchestrator.generate_observations(cfg, fig_sink=_closed, store=store)


def _spied(monkeypatch) -> list:
    """A pass-through spy on ``pipeline.gen_obs``: every simulation runs as it would, and the list returned keeps, in
    order, what each was handed and made: its drive, its clock, the variable it keeps, and its frames, (variables kept,
    rows, frames)."""
    real, made = pipeline.gen_obs, []

    def gen_obs(**kwargs):
        out = real(**kwargs)
        made.append(SimpleNamespace(force=kwargs["force"], clock=kwargs["clock"], var_idx=kwargs["var_idx"],
                                    frames=kwargs["clock"].frames(out)))
        return out

    monkeypatch.setattr(pipeline, "gen_obs", gen_obs)
    return made


def _stand_in(seen: list):
    """A stand-in for ``pipeline.gen_obs`` that simulates nothing. It checks what it is handed against its clock, as
    gen_obs does, and returns every variable past the settling, (variables, rows, points), drawn from torch's global
    stream, as a simulation draws from it. What it was handed, and a copy of what it returned, are kept in ``seen``."""
    def gen_obs(*, model, params, t, inits, force, n_segs, steady_idx, state_dep_drift, batch_size, var_idx, dtype,
                device, clock):
        assert var_idx is None and clock is not None
        assert (t.shape[0], steady_idx, n_segs) == (clock.n_fine, clock.n_transient, clock.n_segments)
        assert params.shape[0] == inits.shape[0] == batch_size and force.shape[-1] == clock.n_fine
        out = torch.randn((inits.shape[-1], batch_size, clock.n_fine - clock.n_transient), dtype=dtype, device=device)
        seen.append(SimpleNamespace(model=model, inits=inits, force=force, clock=clock, out=out.clone()))
        return out
    return gen_obs


def _never(*args, **kwargs):
    """A gen_obs that fails the test: nothing may be simulated before a refusal."""
    pytest.fail("a recording was simulated before the refusal")


def test_one_spontaneous_recording_is_today_s_observation(typed, store, monkeypatch):
    """For the typed model at the master_spont cell's values, on its box, one spontaneous recording of 4.5 s and one
    row, under one torch seed, records x at x_scale as today's simulated observation does, bit for bit: the observation
    orchestrator.generate_observations itself makes of the cell, written to a store of the test's own and read back. A
    pass-through spy on gen_obs keeps each simulation: today's one simulation keeps the first variable and the path's
    every variable, on the same record clock, and the first variable's frames are the same to the bit; the path then
    evaluates the channel on the frames, so the channel is today's observation only if its rescale is today's as well.
    Its drive at the frames is 0."""
    cfg = _config("master_spont.txt", "master_spont.txt")
    made = _spied(monkeypatch)
    with seeded(_SEED, _CPU):
        today = _today(cfg, 4.5, store)
    with seeded(_SEED, _CPU):
        (got,) = _run(typed, _acceptance(), cfg, recordings=(Recording(None, 4.5),))
    observed, path = made
    assert (observed.var_idx, path.var_idx) == (0, None) and observed.clock == path.clock
    assert torch.equal(observed.frames[0], path.frames[0])
    assert (got.condition, got.length, got.frame_interval) == (None, 4.5, 0.001)
    assert got.channels.shape == (1, 1, 4500) and got.channels.dtype == _F32 and today.obs_data.shape == (1, 4500)
    assert torch.equal(got.channels[:, 0], today.obs_data)
    assert got.drive.shape == (1, 1, 4500) and not bool(got.drive.any())


def test_a_driven_recording_takes_today_s_forced_drive(typed, store, monkeypatch):
    """The acceptance experiment's tone, 2 pN at 31.64 Hz, is the master_entrained cell's drive in physical units. For
    one tone recording of 0.2 s at that cell's values, on the master box, the drive handed to the simulator is today's
    forced drive for those settings, bit for bit: the drive orchestrator.generate_observations itself hands its forced
    run of the cell, on the same record clock, its times running through the settling, as a pass-through spy on gen_obs
    keeps both. Under one torch seed the recorded x is that forced run, bit for bit: today's observation, written to a
    store of the test's own and read back. And the recording's drive at the frames is the tone in newtons,
    2e-12 * sin(2 pi 31.64 t), t counted in seconds from the first frame."""
    cfg = _config("master.txt", "master_entrained.txt")
    acceptance = _acceptance()
    (tone,) = acceptance.conditions
    assert tone.components[0].settings == {"amp": 2e-12, "freq": 31.64, "phase": 0.0, "offset": 0.0}
    assert {name: value for name, (value, _limits) in cfg.force_params_dict.items()} == {
        "amp": 2.0, "freq": 0.03164, "phase": 0.0, "offset": 0.0}
    made = _spied(monkeypatch)
    with seeded(_SEED, _CPU):
        today = _today(cfg, 0.2, store)
    with seeded(_SEED, _CPU):
        (got,) = _run(typed, acceptance, cfg, recordings=(Recording("tone", 0.2),))
    forced, spontaneous, path = made                     # today's forced run first, then its spontaneous one
    assert bool(forced.force.any()) and not bool(spontaneous.force.any())
    assert path.force.shape == forced.force.shape and path.force.dtype == forced.force.dtype == _F32
    assert torch.equal(path.force, forced.force) and path.clock == forced.clock
    assert got.condition == "tone" and got.channels.shape == (1, 1, 200) and today.obs_data.shape == (1, 200)
    assert torch.equal(got.channels[:, 0], today.obs_data)

    times = torch.arange(200, dtype=_F64) * 0.001
    assert got.drive.shape == (1, 1, 200) and got.drive.dtype == _F32
    torch.testing.assert_close(got.drive[0, 0].double(), 2e-12 * torch.sin(2 * math.pi * 31.64 * times),
                               rtol=1e-5, atol=2e-17)
    assert float(got.drive.abs().max()) > 1.9e-12


def test_a_drive_of_a_step_and_a_tone_is_handed_as_it_is_returned(typed, monkeypatch):
    """The simulator's drive and the recording's own are built apart: the one in the cell's units on the clock's drive
    times, divided by the entry point's scale (drives.entry_drive), the other in physical units at the frames' times in
    seconds (recordings._drive_at_frames). For a condition of two components on F, a step of -1.5 pN from 30.5 ms on,
    between two frames, and the acceptance experiment's tone, 2 pN at 31.64 Hz, over 0.1 s, the drive handed to the
    simulator, read at the frames and times F's scale, the box's f_scale, is the drive the recording returns, put into
    the cell's piconewtons, to float rounding; and the drive returned is the step and the tone summed, in newtons."""
    seen = []
    monkeypatch.setattr(pipeline, "gen_obs", _stand_in(seen))
    cfg = _config("master.txt", "master_entrained.txt")
    acceptance = _acceptance()
    tone = acceptance.conditions[0].components[0]
    step = ComponentSpec("step", "F", {"amp": -1.5e-12, "onset": 0.0305})
    both = replace(acceptance, conditions=(Condition("both", (step, tone)),))
    (got,) = _run(typed, both, cfg, recordings=(Recording("both", 0.1),))
    (simulated,) = seen
    handed = simulated.clock.frames(simulated.force[..., simulated.clock.n_transient:])
    f_scale = _cell_rescale(cfg)[:, cfg.rescale_idx["f_scale"]].reshape(1, 1, 1)
    in_the_cell = got.drive * units.to_cell(1.0, "N", cfg.units_dict)        # newtons put into piconewtons
    assert handed.shape == got.drive.shape == (1, 1, 100)
    torch.testing.assert_close(handed * f_scale, in_the_cell, rtol=1e-5, atol=2e-5)

    times = torch.arange(100, dtype=_F64) * 0.001
    want = -1.5e-12 * (times >= 0.0305).double() + 2e-12 * torch.sin(2 * math.pi * 31.64 * times)
    torch.testing.assert_close(got.drive[0, 0].double(), want, rtol=1e-5, atol=2e-17)


def test_each_recording_has_its_own_length(typed, monkeypatch):
    """A design of recordings of 2.0, 3.5 and 1.0 s gives 2000, 3500 and 1000 frames of 1 ms, in the design's order:
    each recording on a clock of its own length, its channels and its drive at the frames as long, each with its
    condition, its length and the frame interval. The frames are counted by rounding: 0.043 s over 1 ms divides to just
    under 43 and holds 43 frames. A length between two frames is a caller's mistake, not a refusal."""
    seen = []
    monkeypatch.setattr(pipeline, "gen_obs", _stand_in(seen))
    cfg = _config("master.txt", "master_entrained.txt")
    design = (Recording(None, 2.0), Recording("tone", 3.5), Recording(None, 1.0))
    got = _run(typed, _acceptance(), cfg, recordings=design)
    assert [(r.condition, r.length, r.frame_interval) for r in got] == [(None, 2.0, 0.001), ("tone", 3.5, 0.001),
                                                                       (None, 1.0, 0.001)]
    assert [tuple(r.channels.shape) for r in got] == [(1, 1, 2000), (1, 1, 3500), (1, 1, 1000)]
    assert [tuple(r.drive.shape) for r in got] == [(1, 1, 2000), (1, 1, 3500), (1, 1, 1000)]
    assert [s.clock.n_points for s in seen] == [2000, 3500, 1000]
    assert not bool(got[0].drive.any()) and bool(got[1].drive.any()) and not bool(got[2].drive.any())

    assert 0.043 / 0.001 < 43
    (short,) = _run(typed, _acceptance(), cfg, recordings=(Recording(None, 0.043),))
    assert short.channels.shape == (1, 1, 43) and seen[-1].clock.n_points == 43
    with pytest.raises(ValueError) as between:
        _run(typed, _acceptance(), cfg, recordings=(Recording(None, 0.0435),))
    assert not isinstance(between.value, Refusal)


def test_noise_of_zero_draws_nothing(typed, monkeypatch):
    """With a measurement noise of 0, the channel is the noiseless one, x_scale * x + 0 at the frames of what was
    simulated, bit for bit, and the noise's own generator is left as it was seeded. With a noise of 2.0 nm, the
    difference from the noiseless channel has a standard deviation within 3% of 2.0 and a mean near 0 over each
    recording's 3500 frames, and the simulations' own draws are unchanged: under one torch seed, the second recording
    is simulated from the same draws as without the noise, and torch's stream ends where it did. And each recording's
    noise is its own: the two recordings' noises differ, and are uncorrelated, drawn on from the one generator of the
    call, never from its seed again."""
    seen, made = [], []
    monkeypatch.setattr(pipeline, "gen_obs", _stand_in(seen))
    real = recordings._noise_generator

    def keep(seed, device):
        made.append(real(seed, device))
        return made[-1]

    monkeypatch.setattr(recordings, "_noise_generator", keep)
    cfg = _config("master_spont.txt", "master_spont.txt")
    acceptance = _acceptance()
    design = (Recording(None, 3.5), Recording(None, 3.5))
    runs, ends = {}, {}
    for noise in (0.0, 2.0):
        experiment = replace(acceptance, channels=(replace(acceptance.channels[0], noise=noise),))
        with seeded(_SEED, _CPU):
            runs[noise] = _run(typed, experiment, cfg, recordings=design, noise_seed=7)
            ends[noise] = torch.get_rng_state()
    quiet, noisy = runs[0.0], runs[2.0]
    assert len(seen) == 4 and len(made) == 2 and all(generator.initial_seed() == 7 for generator in made)

    x_scale = _cell_rescale(cfg)[:, :1]
    for recording, simulated in zip(quiet, seen[:2]):
        assert torch.equal(recording.channels[:, 0], helpers.rescale(simulated.clock.frames(simulated.out)[0], x_scale,
                                                                       0.0))
    assert torch.equal(made[0].get_state(), torch.Generator().manual_seed(7).get_state()), "a noise of 0 drew"

    assert all(torch.equal(a.out, b.out) for a, b in zip(seen[:2], seen[2:])), "the noise moved the simulations' draws"
    assert torch.equal(ends[0.0], ends[2.0])
    for q, n in zip(quiet, noisy):
        difference = (n.channels - q.channels)[0, 0].double()
        assert difference.numel() == 3500
        assert abs(float(difference.std()) - 2.0) < 0.03 * 2.0, float(difference.std())
        assert abs(float(difference.mean())) < 0.15, float(difference.mean())
    assert not torch.equal(made[1].get_state(), torch.Generator().manual_seed(7).get_state())
    # Each recording's noise, read back as the noisy channel less the noiseless one, so to float rounding.
    first, second = ((n.channels - q.channels)[0, 0].double() for q, n in zip(quiet, noisy))
    assert not torch.allclose(first, second, rtol=0.0, atol=1e-3), "each recording's noise was drawn again from the seed"
    assert abs(float(torch.corrcoef(torch.stack([first, second]))[0, 1])) < 0.1


def test_the_channels_leave_the_kept_states_and_the_parameters_as_they_were(typed, monkeypatch):
    """A channel of one variable is a view of the kept states, and one of a parameter a view of the parameters, so each
    channel's scale, offset and noise are applied out of place: over three rows and two recordings, one of them driven,
    with a channel of x at x_scale offset by 1.5 with noise, one of the parameter k at x_scale offset by t_scale with
    noise, and one of xa as it is, every state and parameter a channel is handed is as it was once the channels are
    made. The channel of xa is the frames of xa, bit for bit: gen_obs returns (variables, rows, points) and a channel
    reads (rows, variables, frames), and with three rows, as many as the model's variables, the channel's own check of
    its shape cannot tell the two orders apart, so only this equality pins the reordering."""
    seen, handed = [], []
    monkeypatch.setattr(pipeline, "gen_obs", _stand_in(seen))
    real = user_model.compile_channel

    def compile_spy(compiled, name, expr):
        fn = real(compiled, name, expr)

        def channel(states, params):
            handed.append((states, states.clone(), params, params.clone()))
            return fn(states, params)
        return channel

    monkeypatch.setattr(user_model, "compile_channel", compile_spy)
    cfg = _config("master.txt", "master_entrained.txt")
    channels = (Channel("x", "x", "x_scale", 1.5, 2.0), Channel("k", "k", "x_scale", "t_scale", 2.0),
                Channel("xa", "xa"))
    rows = 3
    got = _run(typed, replace(_acceptance(), channels=channels), cfg,
               recordings=(Recording(None, 0.05), Recording("tone", 0.05)), nd=cfg.params_tensor.expand(rows, -1),
               rescale=_cell_rescale(cfg).expand(rows, -1), inits=cfg.inits_tensor.expand(rows, -1))
    assert len(handed) == 6 and [tuple(r.channels.shape) for r in got] == [(rows, 3, 50), (rows, 3, 50)]
    for states, states_before, params, params_before in handed:
        assert torch.equal(states, states_before) and torch.equal(params, params_before)
    for recording, simulated in zip(got, seen):
        assert torch.equal(recording.channels[:, 2], simulated.clock.frames(simulated.out)[1])


def test_a_condition_the_model_cannot_take_is_refused(typed, monkeypatch):
    """A condition that drives F_y, an entry point the typed model does not declare, is refused under the experiment
    before anything is simulated, the sentence naming the condition, the entry point and the model. So is any condition
    for a model that declares no entry point, the test model SHM, whose drive is the one channel per variable that chi
    mode fills: the acceptance experiment's tone, on F."""
    monkeypatch.setattr(pipeline, "gen_obs", _never)
    acceptance = _acceptance()
    push = Condition("push", (ComponentSpec("sin", "F_y", dict(acceptance.conditions[0].components[0].settings)),))
    experiment = replace(acceptance, conditions=(push,), recordings=(Recording(None, 1.0), Recording("push", 1.0)))
    with pytest.raises(Refusal) as refused:
        _run(typed, experiment, _config("master.txt", "master_entrained.txt"))
    assert refused.value.field == "experiment"
    assert all(word in refused.value.message for word in ("'push'", "'F_y'", f"'{_NAME}'")), refused.value.message

    shm = registry.get("SHM")
    assert shm.compiled.implicit_drive
    with pytest.raises(Refusal) as refused:
        _run(shm, replace(acceptance, model="SHM"), _config("default.txt", "default.txt", model="SHM"))
    assert refused.value.field == "experiment"
    assert all(word in refused.value.message for word in ("'tone'", "'F'", "'SHM'")), refused.value.message


def test_a_channel_scale_the_box_lacks_is_refused(typed, monkeypatch):
    """A channel scaled by i_scale, which the master box does not declare among its dimensional parameters, is refused
    under the bounds before anything is simulated, the sentence naming the channel and i_scale; and so is a channel
    offset by a parameter the box does not declare."""
    monkeypatch.setattr(pipeline, "gen_obs", _never)
    acceptance = _acceptance()
    cfg = _config("master.txt", "master_entrained.txt")
    for channel, named in ((Channel("i", "x", "i_scale"), "i_scale"), (Channel("i", "x", "x_scale", "i_offset"),
                                                                      "i_offset")):
        with pytest.raises(Refusal) as refused:
            _run(typed, replace(acceptance, channels=(acceptance.channels[0], channel)), cfg)
        assert refused.value.field == "bounds"
        assert "'i'" in refused.value.message and f"'{named}'" in refused.value.message, refused.value.message


def test_a_box_s_offsets_are_refused_for_a_driven_recording(typed, monkeypatch):
    """The forced mode adds a box's t_offset to its drive's times and takes its f_offset off its drive; an experiment's
    drive reads neither, so on a box that declares either the column would be inferred and never read, and a driven
    recording driven otherwise than the forced mode's run at the same settings. The master box with t_offset, and then
    with f_offset, among its dimensional parameters is refused under the bounds for a design that drives a recording,
    the sentence naming the column, before anything is simulated, though a spontaneous recording comes first in the
    design; and the same box with a design of a spontaneous recording alone, which no drive reads, simulates."""
    cfg = _config("master.txt", "master_entrained.txt")
    acceptance = _acceptance()
    real = pipeline.gen_obs
    for column in ("t_offset", "f_offset"):
        box = dict(rescale=torch.cat([_cell_rescale(cfg), torch.zeros((1, 1), dtype=_F32)], dim=1),
                   rescale_idx={**cfg.rescale_idx, column: len(cfg.rescale_idx)})
        monkeypatch.setattr(pipeline, "gen_obs", _never)
        with pytest.raises(Refusal) as refused:
            _run(typed, acceptance, cfg, recordings=(Recording(None, 0.05), Recording("tone", 0.05)), **box)
        assert refused.value.field == "bounds", refused.value.message
        assert f"'{column}'" in refused.value.message and "experiment" in refused.value.message, refused.value.message
        monkeypatch.setattr(pipeline, "gen_obs", real)
        (spontaneous,) = _run(typed, acceptance, cfg, recordings=(Recording(None, 0.05),), **box)
        assert spontaneous.channels.shape == (1, 1, 50) and bool(torch.isfinite(spontaneous.channels).all()), column


def test_what_the_box_or_the_units_cannot_take_is_refused_before_anything_is_simulated(typed, monkeypatch):
    """Before anything is simulated: a channel's expression that names the entry point F is refused under the
    experiment, naming the channel and F; units without a force unit, which cannot express the tone's amplitude in
    newtons, are refused under the units, naming the force unit they lack, the newtons it is for and the units given; a
    tone recording on the spontaneous box, which gives F's scale neither as f_scale nor through the bath temperature,
    is refused under the bounds though a spontaneous recording comes first in the design; and a box whose longest time
    scale, 4000 ms at frames of 1 ms, would settle for more than N_ND_MAX steps is refused under the experiment, naming
    the frame interval and the time scale."""
    monkeypatch.setattr(pipeline, "gen_obs", _never)
    acceptance = _acceptance()
    master = _config("master.txt", "master_entrained.txt")
    spontaneous = _config("master_spont.txt", "master_spont.txt")
    cases = (
        ("experiment", ("'pull'", "'F'"), master, replace(acceptance, channels=(Channel("pull", "x + F"),)), {}),
        ("units", ("a force unit", "to express N", "'nm ms'"), master, acceptance, {"tokens": ("nm", "ms")}),
        ("bounds", ("'F'", "'f_scale'"), spontaneous, acceptance,
         {"recordings": (Recording(None, 1.0), Recording("tone", 1.0))}),
        ("experiment", ("0.001 s", "4000 ms"), master, acceptance, {"t_scale_hi": 4000.0}),
    )
    for field, named, cfg, experiment, given in cases:
        with pytest.raises(Refusal) as refused:
            _run(typed, experiment, cfg, **given)
        assert refused.value.field == field, (field, refused.value.message)
        assert all(word in refused.value.message for word in named), refused.value.message


def test_starts_are_drawn_per_recording(typed, monkeypatch):
    """Without starts, each recording draws its own, in the design's order: under one RandomState, the first recording
    starts at the first draw of drawn_inits for its four rows and the second at the second, and so on; with no generator
    given, they are drawn from numpy's global stream. With starts given, every recording starts there, and nothing is
    drawn."""
    seen = []
    monkeypatch.setattr(pipeline, "gen_obs", _stand_in(seen))
    cfg = _config("master.txt", "master_entrained.txt")
    rows, acceptance = 4, _acceptance()
    design = (Recording(None, 0.1), Recording("tone", 0.1), Recording(None, 0.1))
    box = dict(nd=cfg.params_tensor.expand(rows, -1), rescale=_cell_rescale(cfg).expand(rows, -1))

    _run(typed, acceptance, cfg, recordings=design, inits=None, rng=np.random.RandomState(3), **box)
    generator = np.random.RandomState(3)
    want = [drawn_inits(typed, rows, generator) for _recording in design]
    assert len(seen) == len(design) and all(torch.equal(s.inits, w) for s, w in zip(seen, want))
    assert not torch.equal(want[0], want[1]) and not torch.equal(want[1], want[2])

    seen.clear()
    with seeded(_SEED, _CPU):
        _run(typed, acceptance, cfg, recordings=design, inits=None, **box)
    with seeded(_SEED, _CPU):
        want = [drawn_inits(typed, rows, np.random) for _recording in design]
    assert all(torch.equal(s.inits, w) for s, w in zip(seen, want))

    seen.clear()
    given = torch.tensor([[0.5, -1.0, 0.2], [1.0, 2.0, 0.4], [-3.0, 0.0, 0.6], [2.5, 1.5, 0.8]])
    generator = np.random.RandomState(3)
    held = generator.get_state()
    _run(typed, acceptance, cfg, recordings=design, inits=given, rng=generator, **box)
    now = generator.get_state()
    assert np.array_equal(now[1], held[1]) and now[2:] == held[2:], "starts were drawn though they were given"
    assert len(seen) == len(design) and all(torch.equal(s.inits, given) for s in seen)


def test_many_rows_run_on_the_per_row_clock(monkeypatch):
    """Three rows at time scales of 2, 3.73 and 20 ms run on the clock of a step per row, its one stride from the
    shortest time scale: their channels have one count of frames, each recording's own, and each row's first recording
    is its own one-row run's, on the clock of one step, to 1e-5. The model, written here and registered in memory, has a
    constant drift and no noise, so its trace is exact on either clock: x grows at its rate through the settling's 100
    units of its own time and then by 1/t_scale of them per 1 ms frame, so each row runs at its own time scale. Since
    rows run one at a time on clocks of one step would give the same numbers, a pass-through spy on gen_obs keeps each
    simulation's rows and clock: each recording of the three rows is one simulation of all three, on a clock with a
    step per row, and each row alone one simulation of its own, on a clock of one step."""
    real, simulated = pipeline.gen_obs, []

    def spy(**kwargs):
        simulated.append((kwargs["params"].shape[0], kwargs["batch_size"], kwargs["clock"].per_row))
        return real(**kwargs)

    monkeypatch.setattr(pipeline, "gen_obs", spy)
    variables = [{"name": "x", "drift": "rate", "D": "0", "init": 0.0}]
    compiled = model_store.compile_model({"variables": variables})
    name = "UMTESTRECORDINGROWS"
    experiment = replace(_acceptance(), model=name, conditions=(), recordings=(Recording(None, 0.2),
                                                                               Recording(None, 0.1)))
    t_scales = (2.0, 3.73, 20.0)
    nd = torch.full((3, 1), 0.01, dtype=_F64)
    rescale = torch.tensor([[62.14, t_scale] for t_scale in t_scales], dtype=_F64)
    inits = torch.zeros((3, 1), dtype=_F64)
    box = dict(nd_idx={"rate": 0}, rescale_idx={"x_scale": 0, "t_scale": 1}, tokens=("nm", "ms"), t_scale_hi=20.0,
               dtype=_F64)
    registry.register(registry.ModelSpec(name, list(compiled.param_names), state_dep_drift=compiled.state_dep_noise,
                                         is_user_model=True, n_vars=1, variables=variables, compiled=compiled))
    try:
        spec = registry.get(name)
        with seeded(_SEED, _CPU):
            together = recordings.simulate_recordings(spec, experiment, nd=nd, rescale=rescale, inits=inits, **box)
            alone = [recordings.simulate_recordings(spec, experiment, nd=nd[r:r + 1], rescale=rescale[r:r + 1],
                                                    inits=inits[r:r + 1], recordings=experiment.recordings[:1],
                                                    **box)[0]
                     for r in range(3)]
    finally:
        registry.unregister(name)
    assert simulated == [(3, 3, True), (3, 3, True), (1, 1, False), (1, 1, False), (1, 1, False)], simulated
    assert [tuple(r.channels.shape) for r in together] == [(3, 1, 200), (3, 1, 100)]
    assert [tuple(r.drive.shape) for r in together] == [(3, 0, 200), (3, 0, 100)]
    frames = torch.arange(200, dtype=_F64)
    for row, (one, t_scale) in enumerate(zip(alone, t_scales)):
        assert one.channels.shape == (1, 1, 200)
        torch.testing.assert_close(together[0].channels[row], one.channels[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(one.channels[0, 0], 62.14 * 0.01 * (100.0 + frames / t_scale), rtol=1e-9, atol=1e-9)


def _planned_as_before(batch: int, n_fine: int, steady_idx: int, n_vars: int, n_ch: int, n_out: int) -> int:
    """The planner's peak as it was counted before the settling was counted whole: the solver's largest segment taken as
    at most CHUNK_LEN rows, however long the settling."""
    seg = min(n_fine, config.CHUNK_LEN)
    return (n_vars * n_fine + n_ch * n_fine + max(n_vars * seg, n_out * max(0, n_fine - steady_idx))) * batch


def test_the_settling_counts_as_one_segment(models):
    """The solver integrates a run's settling in one segment of steady_idx + 1 rows, however long it is, and its
    recorded part in segments of at most CHUNK_LEN steps, so the largest segment is whichever is the larger. At a
    settling of 200,000 steps the planner counts that segment as 200,001 rows of every variable, for one variable kept
    or every one, where it counted CHUNK_LEN.

    Every box on disk with a time scale is planned at its shortest recording (the shortest length at its longest time
    scale) and at its longest (the longest length at its shortest time scale): exactly as it was, the earlier count
    written out here, wherever its settling fits in a segment, steady_idx + 1 at most CHUNK_LEN, and never smaller where
    it does not. The shipped boxes are among them: every one but those of the test models SHM and SHM2 fits, and those
    two, whose time scales are in seconds, settle in 200,000 steps and are planned larger. A box a person adds, to the
    folder of a model the registry knows, is planned by the same rule; one in a folder the registry does not know, or
    one the bounds reader cannot read, fails the test, as it always has. The boxes of the built-in BP model declare no
    time scale, so no record clock is ever planned on them. And each of the three places the planner counts the largest
    segment counts it so."""
    n_fine, steady, n_vars, n_ch = 260_000, 200_000, 2, 2
    assert pipeline.largest_segment(n_fine, steady) == steady + 1
    for n_out in (1, n_vars):
        want = n_vars * n_fine + n_ch * n_fine + max(n_vars * (steady + 1), n_out * (n_fine - steady))
        assert pipeline.peak_sim_elements(1, n_fine, steady, n_vars, n_ch, n_out) == want
        assert pipeline.peak_sim_elements(64, n_fine, steady, n_vars, n_ch, n_out) == 64 * want
        assert want > _planned_as_before(1, n_fine, steady, n_vars, n_ch, n_out)
    assert pipeline.largest_segment(5_000, 4_000) == 5_000                     # a run shorter than a segment
    assert pipeline.largest_segment(2_404_000, 4_000) == config.CHUNK_LEN       # a recorded segment, the larger

    paths = sorted(config.MODELS_PATH.glob("*/bounds/*.txt"))
    timeless = [p for p in paths if "t_scale" not in file_manager.parse_bounds_file(str(p))[1]]
    assert "bp" in {p.parent.parent.name for p in timeless}, timeless
    planned = [p for p in paths if p not in timeless]
    assert {"hairbundlegatingspring3d", "hopf", "nadrowski", *_TEST_MODELS} <= {p.parent.parent.name for p in planned}
    for path in planned:
        model = path.parent.parent.name.upper()
        cfg = cli.make_sim_config(model, config.VALID_LABELS[config.VALID_MODELS.index(model)],
                                  registry.state_dep_drift(model), str(path), hw=config.cpu_device())
        shipped_test_box = path.parent.parent.name in _TEST_MODELS and path.name == "default.txt"
        if shipped_test_box:
            assert cfg.steady_idx == 200_000, path
        lo, hi = cfg.t_scale_bounds
        n_vars = registry.get(model).n_vars
        n_ch = forcing.n_force_channels(model, cfg.forcing_idx, n_vars)
        for t_scale, length in ((hi, cfg.t_min_exp), (lo, cfg.t_max_exp)):
            clk = clock.frame_clock(cfg.dt_exp, t_scale, round(length / cfg.dt_exp), cfg.dt_nd_min, cfg.steady_idx,
                                    config.CHUNK_LEN)
            for n_out in (1, n_vars):
                now = pipeline.peak_sim_elements(2048, clk.n_fine, cfg.steady_idx, n_vars, n_ch, n_out)
                before = _planned_as_before(2048, clk.n_fine, cfg.steady_idx, n_vars, n_ch, n_out)
                where = (path.parent.parent.name, path.name, t_scale, length, n_out)
                if cfg.steady_idx + 1 > config.CHUNK_LEN:          # a settling longer than a recorded segment
                    assert now >= before, where
                    if shipped_test_box and t_scale == hi:         # the settling is the largest segment there
                        assert now > before, where
                else:
                    assert cfg.steady_idx + 1 <= config.CHUNK_LEN and now == before, where

    # The other two places: the charge an out-of-memory teaches the learned cap, and a training batch's cost per row.
    held = re.findall(r"min\([^()]*,\s*CHUNK_LEN\)", inspect.getsource(pipeline))
    assert held == ["min(n_fine, CHUNK_LEN)"], held
    for place in (pipeline._gen_obs_retry, pipeline.gen_training_data):
        assert "largest_segment(" in inspect.getsource(place), place.__name__


def test_the_planner_counts_the_largest_segment_of_the_clock():
    """The planner's largest segment is the largest one the record clock hands the solver (FrameClock.segments), so
    that a change to the clock's plan cannot leave the planner counting another. After a settling of 200,000 steps the
    largest is the settling's own segment, its steady_idx + 1 points; after one of 4,000, in a recording too long for
    one segment, it is a recorded segment of CHUNK_LEN steps, which the planner counts at its CHUNK_LEN steps, one point
    fewer than it holds, as it always has, so that no plan of today's moves."""
    settling = clock.frame_clock(0.001, 2.0, 60_000, 0.0005, 200_000, config.CHUNK_LEN)
    points = [b - a + 1 for a, b, _step in settling.segments()]
    assert settling.segments()[0][:2] == (0, 200_000) and max(points) == points[0] == 200_001, points
    assert pipeline.largest_segment(settling.n_fine, settling.n_transient) == max(points)

    long = clock.frame_clock(0.001, 2.0, 2_400_000, 0.0005, 4_000, config.CHUNK_LEN)
    steps = [b - a for a, b, _step in long.segments()]
    assert steps[0] == 4_000 and max(steps[1:]) == max(steps) == config.CHUNK_LEN, steps
    assert pipeline.largest_segment(long.n_fine, long.n_transient) == max(steps)


def _imported(path: Path) -> set:
    """Every module a file imports, by its full dotted name, however the import is written: ``import a.b``; ``from a
    import b``, kept as ``a`` and as ``a.b``, for ``b`` may be a module or a name in it; a relative import, read from
    the file's own package; and a name handed to ``importlib.import_module``."""
    package = path.relative_to(REPO).with_suffix("").parts[:-1]
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = list(package[:len(package) - node.level + 1]) if node.level else []
            module = ".".join(base + (node.module.split(".") if node.module else []))
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            called = getattr(node.func, "attr", getattr(node.func, "id", None))
            if called == "import_module" and isinstance(node.args[0].value, str):
                names.add(node.args[0].value)
    return names


def _module(name: str) -> str:
    """The dotted name of the module a file under the repository is, ``core/SBI/clock.py`` as ``core.SBI.clock`` and a
    package's ``__init__.py`` as the package."""
    parts = name.removesuffix(".py").split("/")
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def test_only_the_recordings_path_reaches_the_drives_of_an_experiment():
    """STANDING, until a front end takes experiments. An entry point's step and exponential start at their onset and
    take no offset (core/drives.py), where the forced mode's keep both, and the fused simulator packs a condition's
    drive by the same rules, so the promise that nothing the window or the command line runs computes anything
    different rests on core.drives being reached only through core.SBI.recordings and the fused simulator it runs, and
    those through nothing else under core/: under core/, the files that import core.drives, directly or through other
    files that do, are core/SBI/recordings.py and the fused simulator's two modules, core/Solvers/fused.py and
    core/Solvers/cpu_kernel.py, and no file imports core.SBI.recordings, however the import is written."""
    files = sorted((REPO / "core").rglob("*.py"))
    assert len(files) >= 100, len(files)
    imported = {path.relative_to(REPO).as_posix(): _imported(path) for path in files}
    assert _imported(REPO / "core" / "SBI" / "recordings.py") >= {"core.drives", "core.SBI.clock", "core.SBI.pipeline"}
    reach = {"core.drives"}
    while True:
        more = {_module(name) for name, modules in imported.items() if modules & reach} - reach
        if not more:
            break
        reach |= more
    reach_the_drives = sorted(name for name in imported if _module(name) in reach - {"core.drives"})
    reach_the_path = sorted(name for name, modules in imported.items() if "core.SBI.recordings" in modules)
    want = ["core/SBI/recordings.py", "core/Solvers/cpu_kernel.py", "core/Solvers/fused.py"]
    assert (reach_the_drives, reach_the_path) == (want, []), (reach_the_drives, reach_the_path)
