"""An observation's recordings, simulated for a model of one's own from an experiment (core/SBI/recordings.py), and the
memory planner's count of a long settling.

WHAT THESE LOCK DOWN, on today's simulator, asked for by name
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
    * Each recording draws its own starts, in order, unless starts are given, and then every recording starts there.
    * Many rows run on the clock of a step per row, in one simulation of them all, each at its own time scale, with one
      count of frames.

ON EVERY ENGINE, the default among them
    * What the model, its box or its units cannot take is refused before anything is simulated: a condition on an entry
      point the model does not declare, or any condition for a model that declares none, under the experiment, naming
      the condition, the entry point and the model; a channel scaled or offset by a parameter the box does not declare,
      under the bounds, naming the channel and the parameter; a channel's expression naming an entry point; units that
      cannot express a setting; a drive whose scale the box gives neither way; a box that declares t_offset or
      f_offset, which the forced mode applies to its drive and an experiment's drive never reads, for a design that
      drives a recording, under the bounds, naming the column; and a settling too long to simulate. Nothing is
      simulated or built first, on today's simulator or on a kernel.
    * The card's kernel, the processor's copy and today's simulator give each recording the same shapes and its own
      count of frames, its drive at the frames in the entry point's unit, and the name of the simulator that made it.
      An engine none of the four, double precision asked of a kernel and a seed asked of today's simulator are a
      caller's mistakes.

ON THE KERNELS
    * The card's kernel records what today's simulator records, in law, and so does the processor's copy against the
      card's: the typed 3D model at three parameter sets, spontaneous and at the tone, statistic by statistic, the
      card's side on the card's kernel, with no fallback.
    * The default engine is the card's kernel on a CUDA device and the processor's copy on any other, and a kernel's
      recordings are on the device asked for.
    * A kernel takes the step today's simulator takes for its model: the corrected step, unless a variable's noise
      names that variable.
    * Each row is put on its own time scale and recorded at its own channel scales and offsets, from the box; a launch
      that mixes a tone and a spontaneous recording is read slot by slot.
    * The starts are drawn as on today's simulator, recording by recording in the design's order, and each recording
      starts at its own.
    * A seed fixes the recordings, bit for bit; the measurement noise is keyed by its own seed, never moves the
      dynamics and is normal in shape; recordings of different lengths are launched apart, at global indices that do
      not meet, and draw different noise.
    * Before anything is spent: a recording past the fine-step guard is refused under the experiment, a constant the
      printer refuses in a channel under the experiment, the whole call is counted against the memory budget, and a
      kernel is built and test-launched for every launch. A call past the budget raises an out-of-memory error
      before anything is built or drawn, counted on the processor's budget after a fallback, and on the card a call
      holds no more than its count. A card's kernel that cannot be built, whose PTX the scan refuses or whose
      test-launch fails, and a card whose free memory cannot be read, send a small job to the processor's copy with one
      warning record, logged once the copy runs, or are refused under the model without the fallback; but an
      out-of-memory error in the card's test launch, or in reading its free memory, is raised as it is, with the
      fallback or without it. The card is prepared by one function, which the trainer's call shares. A processor's copy
      that cannot be built is refused under the model, naming both failures after a fallback, with no warning. A launch
      that fails after that stops the call, naming its engine, and an out-of-memory error or a ValueError reaches the
      caller as it was raised.

AND ELSEWHERE
    * The memory planner counts the settling as the one segment it is: a run's settling is integrated in one segment of
      steady_idx + 1 rows however long it is, and its recorded part in segments of at most CHUNK_LEN steps, so the
      largest segment the solver holds is whichever of the two is the larger, as the record clock's own plan says. A
      settling of 200,000 steps is counted as 200,001 rows. Every box on disk whose settling fits in a segment is
      planned exactly as it was, at its shortest and at its longest recording: every shipped box but those of the two
      test models, SHM and SHM2, which are planned larger.
    * Only the recordings path reaches the drives of an experiment: under core/, only core/SBI/recordings.py, the
      trainer's simulation call and the set simulation call that reuse its helpers (core/SBI/training_rows.py,
      core/SBI/set_simulation.py), the design draws and the fused simulator they run, and the set trainer and its
      records (core/SBI/set_training.py, core/SBI/set_records.py) import core.drives, directly or through each other;
      only the two calls and the set trainer import core.SBI.recordings, and only the set trainer imports the
      trainer's call.
    * No module of the trainer's path (the recordings call, the trainer's call, the set simulation call, what they
      hand back, the network, the trainers, the set trainer's kept fits and records, and the fused simulator) reads
      another module's private name, but today's training module's helpers.

Nothing here writes a file but today's observations, which generate_observations writes into a store of the test's own,
and the processor's copy of the kernel, which writes its sources, its libraries and Zig's caches into a folder of the
process's own under the temporary folder, removed as the process exits. The models of one's own are registered from
their files, as the window registers them, and the models written here are registered in memory; each is taken out
again. Where what is simulated does not matter, a stand-in for gen_obs simulates nothing, and the tests stay fast. The
tests that run the card's kernel are marked for the card; the processor's copy runs everywhere, its first compile in a
process building Zig's C library for the processor, which takes several seconds.
"""
import ast
import contextlib
import inspect
import logging
import math
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy import signal, stats

from core import cli, config, forcing, orchestrator, registry
from core.experiments import Channel, ComponentSpec, Condition, Recording, read_experiment
from core.Helpers import file_manager, helpers, model_store, units
from core.Models import user_model
from core.refusals import Refusal
from core.rng import seeded
from core.SBI import clock, pipeline, recordings
from core.SBI.Priors.user_prior import drawn_inits
from core.Simulator.simulator import SimulationError
from core.Solvers import cpu_kernel, fused, nvrtc

REPO = Path(__file__).resolve().parents[1]
_NAME = "HAIRBUNDLEGATINGSPRING3D"
# The two test models of one's own, whose boxes have time scales in seconds and so a settling of 200,000 steps.
_TEST_MODELS = ("shm", "shm2")
_CPU, _CARD = torch.device("cpu"), torch.device("cuda")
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
    """A stand-in that fails the test: nothing may be simulated, nor a kernel built, before a refusal."""
    pytest.fail("a recording was simulated, or a kernel built, before the refusal")


def _nothing_simulated(monkeypatch) -> None:
    """Nothing may be simulated on any engine, nor a kernel built: today's gen_obs, and each kernel's build and
    simulate, fail the test."""
    for module, name in ((pipeline, "gen_obs"), (fused, "build"), (fused, "simulate"), (cpu_kernel, "build"),
                         (cpu_kernel, "simulate")):
        monkeypatch.setattr(module, name, _never)


def _launches(monkeypatch, rows: int, error: BaseException | None = None, module=cpu_kernel) -> list:
    """A spy on a kernel's calls of ``rows`` rows, the processor's copy's unless ``module`` names the card's
    (``fused``): the call's own launches rather than its test-launches, which run two rows. Each such call's arguments
    are kept, in order, and the call runs as it would, or raises ``error`` when one is given. The test-launches run as
    they would."""
    real, kept = module.simulate, []

    def simulate(kernel, **kwargs):
        if kwargs["params"].shape[0] == rows:
            kept.append(kwargs)
            if error is not None:
                raise error
        return real(kernel, **kwargs)

    monkeypatch.setattr(module, "simulate", simulate)
    return kept


def _fails_to_launch(why: str):
    """A kernel's simulate whose every launch fails, saying ``why``."""
    def simulate(kernel, **kwargs):
        raise RuntimeError(f"The kernel could not be launched: {why}")
    return simulate


def _card_fails(monkeypatch, why: str = "refused for the test", at: str = "compile") -> str:
    """The card's kernel cannot be built and test-launched: at "absent", torch finds no CUDA device; at "compile", NVRTC
    refuses every source, saying ``why``, the kernels built earlier in the process set aside for the test, so that each
    is compiled again; at "scan", likewise each source compiles, and the scan of its PTX finds a line computing in
    double precision, which says ``why``; at "launch", the kernel is built and loaded, and its every launch fails,
    saying ``why``, its test-launch first. Returns a word the reason given for the failure holds. Compiling and
    launching need the card."""
    if at == "absent":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        return "CUDA"
    if at == "launch":
        monkeypatch.setattr(fused, "simulate", _fails_to_launch(why))
        return why
    monkeypatch.setattr(fused, "_BUILT", {})
    monkeypatch.setattr(fused, "_LAYOUTS", {})
    if at == "scan":
        monkeypatch.setattr(nvrtc, "unexpected_double_precision", lambda ptx: [f"add.f64 %fd3, %fd1, %fd2; // {why}"])
        return why

    def refuse(source, name, **kwargs):
        raise nvrtc.CompileError(f"NVRTC could not compile {name}:\n{why}", why)

    monkeypatch.setattr(nvrtc, "compile_ptx", refuse)
    return why


# Where a card's kernel fails: with no card, which any machine can stand in for, and at compiling it, at the scan of its
# PTX and at launching it, which take the card.
_CARD_FAILURES = ["absent", pytest.param("compile", marks=pytest.mark.gpu), pytest.param("scan", marks=pytest.mark.gpu),
                  pytest.param("launch", marks=pytest.mark.gpu)]


def _processor_fails(monkeypatch, why: str = "refused for the test", at: str = "compile") -> None:
    """The processor's copy cannot be built and test-launched, saying ``why``: at "compile", Zig's C compiler refuses
    every source, the copies built earlier in the process set aside for the test, so that each is compiled again; at
    "launch", the copy is built and loaded, and its every launch fails, its test-launch first."""
    if at == "launch":
        monkeypatch.setattr(cpu_kernel, "simulate", _fails_to_launch(why))
        return
    monkeypatch.setattr(cpu_kernel, "_BUILT", {})
    monkeypatch.setattr(cpu_kernel, "_LAYOUTS", {})

    def refuse(self, source):
        raise cpu_kernel.CompileError(f"Zig's C compiler could not compile the kernel for the processor:\n{why}", why)

    monkeypatch.setattr(cpu_kernel._Workspace, "load", refuse)


@contextlib.contextmanager
def _model_of_one_s_own(name: str, variables: list[dict]):
    """A model of one's own written here, ``variables`` its variables' texts, registered in memory under ``name`` and
    taken out again as the block ends."""
    compiled = model_store.compile_model({"variables": variables})
    registry.register(registry.ModelSpec(name, list(compiled.param_names), state_dep_drift=compiled.state_dep_noise,
                                         is_user_model=True, n_vars=len(variables), variables=variables,
                                         compiled=compiled))
    try:
        yield registry.get(name)
    finally:
        registry.unregister(name)


@contextlib.contextmanager
def _rate_model():
    """A model of one's own written here and registered in memory, taken out again as the block ends: x grows at its
    rate, a constant drift, with no noise, so that its trace is exact on any clock."""
    with _model_of_one_s_own("UMTESTRECORDINGROWS", [{"name": "x", "drift": "rate", "D": "0", "init": 0.0}]) as spec:
        yield spec


def test_one_spontaneous_recording_is_today_s_observation(typed, store, monkeypatch):
    """For the typed model at the master_spont cell's values, on its box, one spontaneous recording of 4.5 s and one
    row, on today's simulator, asked for by name, under one torch seed, records x at x_scale as today's simulated
    observation does, bit for bit: the observation orchestrator.generate_observations itself makes of the cell, written
    to a store of the test's own and read back. A pass-through spy on gen_obs keeps each simulation: today's one
    simulation keeps the first variable and the path's every variable, on the same record clock, and the first
    variable's frames are the same to the bit; the path then evaluates the channel on the frames, so the channel is
    today's observation only if its rescale is today's as well. Its drive at the frames is 0, and it names today's
    simulator as the one that made it."""
    cfg = _config("master_spont.txt", "master_spont.txt")
    made = _spied(monkeypatch)
    with seeded(_SEED, _CPU):
        today = _today(cfg, 4.5, store)
    with seeded(_SEED, _CPU):
        (got,) = _run(typed, _acceptance(), cfg, recordings=(Recording(None, 4.5),), engine="today")
    observed, path = made
    assert (observed.var_idx, path.var_idx) == (0, None) and observed.clock == path.clock
    assert torch.equal(observed.frames[0], path.frames[0])
    assert (got.condition, got.length, got.frame_interval, got.simulator) == (None, 4.5, 0.001, "today")
    assert got.channels.shape == (1, 1, 4500) and got.channels.dtype == _F32 and today.obs_data.shape == (1, 4500)
    assert torch.equal(got.channels[:, 0], today.obs_data)
    assert got.drive.shape == (1, 1, 4500) and not bool(got.drive.any())


def test_a_driven_recording_takes_today_s_forced_drive(typed, store, monkeypatch):
    """The acceptance experiment's tone, 2 pN at 31.64 Hz, is the master_entrained cell's drive in physical units. For
    one tone recording of 0.2 s at that cell's values, on the master box, on today's simulator, asked for by name, the
    drive handed to the simulator is today's forced drive for those settings, bit for bit: the drive
    orchestrator.generate_observations itself hands its forced run of the cell, on the same record clock, its times
    running through the settling, as a pass-through spy on gen_obs keeps both. Under one torch seed the recorded x is
    that forced run, bit for bit: today's observation, written to a store of the test's own and read back. And the
    recording's drive at the frames is the tone in newtons, 2e-12 * sin(2 pi 31.64 t), t counted in seconds from the
    first frame."""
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
        (got,) = _run(typed, acceptance, cfg, recordings=(Recording("tone", 0.2),), engine="today")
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
    """On today's simulator, asked for by name, the simulator's drive and the recording's own are built apart: the one
    in the cell's units on the clock's drive times, divided by the entry point's scale (drives.entry_drive), the other
    in physical units at the frames' times in seconds (recordings.drive_at_frames). For a condition of two components
    on F, a step of -1.5 pN from 30.5 ms on, between two frames, and the acceptance experiment's tone, 2 pN at 31.64
    Hz, over 0.1 s, the drive handed to the simulator, read at the frames and times F's scale, the box's f_scale, is the
    drive the recording returns, put into the cell's piconewtons, to float rounding; and the drive returned is the step
    and the tone summed, in newtons. (A kernel's drive at the frames is the one the kernel read, which
    test_each_engine_gives_the_same_shapes_and_frames checks against the tone itself.)"""
    seen = []
    monkeypatch.setattr(pipeline, "gen_obs", _stand_in(seen))
    cfg = _config("master.txt", "master_entrained.txt")
    acceptance = _acceptance()
    tone = acceptance.conditions[0].components[0]
    step = ComponentSpec("step", "F", {"amp": -1.5e-12, "onset": 0.0305})
    both = replace(acceptance, conditions=(Condition("both", (step, tone)),))
    (got,) = _run(typed, both, cfg, recordings=(Recording("both", 0.1),), engine="today")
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
    under 43 and holds 43 frames. A length between two frames is a caller's mistake, not a refusal. On today's
    simulator, asked for by name, whose gen_obs a stand-in replaces here, so that each recording's clock is seen and
    nothing is simulated."""
    seen = []
    monkeypatch.setattr(pipeline, "gen_obs", _stand_in(seen))
    cfg = _config("master.txt", "master_entrained.txt")
    design = (Recording(None, 2.0), Recording("tone", 3.5), Recording(None, 1.0))
    got = _run(typed, _acceptance(), cfg, recordings=design, engine="today")
    assert [(r.condition, r.length, r.frame_interval) for r in got] == [(None, 2.0, 0.001), ("tone", 3.5, 0.001),
                                                                       (None, 1.0, 0.001)]
    assert [tuple(r.channels.shape) for r in got] == [(1, 1, 2000), (1, 1, 3500), (1, 1, 1000)]
    assert [tuple(r.drive.shape) for r in got] == [(1, 1, 2000), (1, 1, 3500), (1, 1, 1000)]
    assert [s.clock.n_points for s in seen] == [2000, 3500, 1000]
    assert not bool(got[0].drive.any()) and bool(got[1].drive.any()) and not bool(got[2].drive.any())

    assert 0.043 / 0.001 < 43
    (short,) = _run(typed, _acceptance(), cfg, recordings=(Recording(None, 0.043),), engine="today")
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
    call, never from its seed again. On today's simulator, asked for by name, whose noise generator this is; a kernel
    draws its measurement noise in the kernel, from a stream of its own (core/Solvers/fused.py and its suite)."""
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
            runs[noise] = _run(typed, experiment, cfg, recordings=design, noise_seed=7, engine="today")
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
    its shape cannot tell the two orders apart, so only this equality pins the reordering. On today's simulator, asked
    for by name, which makes the channels out of the kept states; a kernel computes them in the kernel."""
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
               rescale=_cell_rescale(cfg).expand(rows, -1), inits=cfg.inits_tensor.expand(rows, -1), engine="today")
    assert len(handed) == 6 and [tuple(r.channels.shape) for r in got] == [(rows, 3, 50), (rows, 3, 50)]
    for states, states_before, params, params_before in handed:
        assert torch.equal(states, states_before) and torch.equal(params, params_before)
    for recording, simulated in zip(got, seen):
        assert torch.equal(recording.channels[:, 2], simulated.clock.frames(simulated.out)[1])


def test_a_condition_the_model_cannot_take_is_refused(typed, monkeypatch):
    """A condition that drives F_y, an entry point the typed model does not declare, is refused under the experiment
    before anything is simulated or built, on the default engine, the sentence naming the condition, the entry point
    and the model. So is any condition for a model that declares no entry point, the test model SHM, whose drive is the
    one channel per variable that chi mode fills: the acceptance experiment's tone, on F."""
    _nothing_simulated(monkeypatch)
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
    under the bounds before anything is simulated or built, on the default engine, the sentence naming the channel and
    i_scale; and so is a channel offset by a parameter the box does not declare."""
    _nothing_simulated(monkeypatch)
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
    the sentence naming the column, before anything is simulated or built, on the default engine, though a spontaneous
    recording comes first in the design; and the same box with a design of a spontaneous recording alone, which no
    drive reads, simulates."""
    cfg = _config("master.txt", "master_entrained.txt")
    acceptance = _acceptance()
    for column in ("t_offset", "f_offset"):
        box = dict(rescale=torch.cat([_cell_rescale(cfg), torch.zeros((1, 1), dtype=_F32)], dim=1),
                   rescale_idx={**cfg.rescale_idx, column: len(cfg.rescale_idx)})
        with monkeypatch.context() as guarded:
            _nothing_simulated(guarded)
            with pytest.raises(Refusal) as refused:
                _run(typed, acceptance, cfg, recordings=(Recording(None, 0.05), Recording("tone", 0.05)), **box)
        assert refused.value.field == "bounds", refused.value.message
        assert f"'{column}'" in refused.value.message and "experiment" in refused.value.message, refused.value.message
        (spontaneous,) = _run(typed, acceptance, cfg, recordings=(Recording(None, 0.05),), **box)
        assert spontaneous.channels.shape == (1, 1, 50) and bool(torch.isfinite(spontaneous.channels).all()), column


def test_what_the_box_or_the_units_cannot_take_is_refused_before_anything_is_simulated(typed, monkeypatch):
    """Before anything is simulated or built, on the default engine: a channel's expression that names the entry point
    F is refused under the experiment, naming the channel and F; units without a force unit, which cannot express the
    tone's amplitude in newtons, are refused under the units, naming the force unit they lack, the newtons it is for
    and the units given; a tone recording on the spontaneous box, which gives F's scale neither as f_scale nor through
    the bath temperature, is refused under the bounds though a spontaneous recording comes first in the design; and a
    box whose longest time scale, 4000 ms at frames of 1 ms, would settle for more than N_ND_MAX steps is refused under
    the experiment, naming the frame interval and the time scale."""
    _nothing_simulated(monkeypatch)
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
    drawn. On today's simulator, asked for by name, whose gen_obs a stand-in replaces here, so that each recording's
    starts are seen and nothing is simulated; the kernels' are test_the_kernel_starts_each_recording_at_its_own."""
    seen = []
    monkeypatch.setattr(pipeline, "gen_obs", _stand_in(seen))
    cfg = _config("master.txt", "master_entrained.txt")
    rows, acceptance = 4, _acceptance()
    design = (Recording(None, 0.1), Recording("tone", 0.1), Recording(None, 0.1))
    box = dict(nd=cfg.params_tensor.expand(rows, -1), rescale=_cell_rescale(cfg).expand(rows, -1), engine="today")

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
    step per row, and each row alone one simulation of its own, on a clock of one step. On today's simulator, asked for
    by name, in double precision, which the kernels do not compute in; theirs is
    test_a_kernel_puts_each_row_on_its_own_time_scale_scale_and_offset."""
    real, simulated = pipeline.gen_obs, []

    def spy(**kwargs):
        simulated.append((kwargs["params"].shape[0], kwargs["batch_size"], kwargs["clock"].per_row))
        return real(**kwargs)

    monkeypatch.setattr(pipeline, "gen_obs", spy)
    t_scales = (2.0, 3.73, 20.0)
    nd = torch.full((3, 1), 0.01, dtype=_F64)
    rescale = torch.tensor([[62.14, t_scale] for t_scale in t_scales], dtype=_F64)
    inits = torch.zeros((3, 1), dtype=_F64)
    box = dict(nd_idx={"rate": 0}, rescale_idx={"x_scale": 0, "t_scale": 1}, tokens=("nm", "ms"), t_scale_hi=20.0,
               dtype=_F64, engine="today")
    with _rate_model() as spec:
        experiment = replace(_acceptance(), model=spec.name, conditions=(), recordings=(Recording(None, 0.2),
                                                                                    Recording(None, 0.1)))
        with seeded(_SEED, _CPU):
            together = recordings.simulate_recordings(spec, experiment, nd=nd, rescale=rescale, inits=inits, **box)
            alone = [recordings.simulate_recordings(spec, experiment, nd=nd[r:r + 1], rescale=rescale[r:r + 1],
                                                    inits=inits[r:r + 1], recordings=experiment.recordings[:1],
                                                    **box)[0]
                     for r in range(3)]
    assert simulated == [(3, 3, True), (3, 3, True), (1, 1, False), (1, 1, False), (1, 1, False)], simulated
    assert [tuple(r.channels.shape) for r in together] == [(3, 1, 200), (3, 1, 100)]
    assert [tuple(r.drive.shape) for r in together] == [(3, 0, 200), (3, 0, 100)]
    frames = torch.arange(200, dtype=_F64)
    for row, (one, t_scale) in enumerate(zip(alone, t_scales)):
        assert one.channels.shape == (1, 1, 200)
        torch.testing.assert_close(together[0].channels[row], one.channels[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(one.channels[0, 0], 62.14 * 0.01 * (100.0 + frames / t_scale), rtol=1e-9, atol=1e-9)


# ── the engines ───────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("engine, simulator", [pytest.param("card", "fused/1", marks=pytest.mark.gpu),
                                               ("processor", "fused/1"), ("today", "today")])
def test_each_engine_gives_the_same_shapes_and_frames(typed, monkeypatch, engine, simulator):
    """The card's kernel, the processor's copy and today's simulator each give three rows' recordings of the tone for
    0.2 s, of nothing for 0.2 s and of the tone again for 0.15 s the same shapes, in the design's order, single
    precision on the device asked for, the processor's here, wherever they were simulated: channels (rows, channels,
    frames) and a drive (rows, entry points, frames) of each recording's own count of frames. Each recording names the
    simulator that made it, fused/1 on either kernel and today on today's. The drive at the frames is in the entry
    point's unit, newtons, on every engine: the tone, 2e-12 sin(2 pi 31.64 t) at the frames' times t, counted from the
    first, and 0 through the spontaneous recording, which a kernel simulates in one launch with the first tone, so that
    each slot of that launch is read from its own place in the launch's output. With no fallback, each kernel's
    recordings are its own: its simulate is seen to make the call's two launches."""
    cfg = _config("master.txt", "master_entrained.txt")
    rows = 3
    launches = {"card": _launches(monkeypatch, rows, module=fused), "processor": _launches(monkeypatch, rows)}
    design = (Recording("tone", 0.2), Recording(None, 0.2), Recording("tone", 0.15))
    got = _run(typed, _acceptance(), cfg, recordings=design, nd=cfg.params_tensor.expand(rows, -1),
               rescale=_cell_rescale(cfg).expand(rows, -1), inits=cfg.inits_tensor.expand(rows, -1), engine=engine,
               fallback=False)
    assert {name: len(calls) for name, calls in launches.items()} == {"card": 2 * (engine == "card"),
                                                                      "processor": 2 * (engine == "processor")}
    assert [(r.condition, r.length, r.frame_interval, r.simulator) for r in got] == [
        ("tone", 0.2, 0.001, simulator), (None, 0.2, 0.001, simulator), ("tone", 0.15, 0.001, simulator)]
    assert [tuple(r.channels.shape) for r in got] == [(rows, 1, 200), (rows, 1, 200), (rows, 1, 150)]
    assert [tuple(r.drive.shape) for r in got] == [(rows, 1, 200), (rows, 1, 200), (rows, 1, 150)]
    for r in got:
        assert (r.channels.device, r.drive.device, r.channels.dtype, r.drive.dtype) == (_CPU, _CPU, _F32, _F32)
        assert bool(torch.isfinite(r.channels).all())
    times = torch.arange(200, dtype=_F64) * 0.001
    tone = (2e-12 * torch.sin(2 * math.pi * 31.64 * times)).expand(rows, -1)
    torch.testing.assert_close(got[0].drive[:, 0].double(), tone, rtol=1e-5, atol=2e-17)
    torch.testing.assert_close(got[2].drive[:, 0].double(), tone[:, :150], rtol=1e-5, atol=2e-17)
    assert not bool(got[1].drive.any())


@pytest.mark.parametrize("engine, device, ran_on", [
    ("auto", "cpu", "processor"), pytest.param("auto", "cuda", "card", marks=pytest.mark.gpu),
    pytest.param("processor", "cuda", "processor", marks=pytest.mark.gpu)])
def test_auto_takes_the_card_on_a_cuda_device_and_the_processor_s_copy_elsewhere(typed, monkeypatch, engine, device,
                                                                                  ran_on):
    """The default engine simulates on the card's kernel on a CUDA device and on the processor's copy on any other, the
    processor here; and a kernel's recordings are on the device asked for wherever they were simulated, the processor's
    copy's moved to the card when the card is asked for. Three rows of two recordings of 0.05 s are one launch."""
    rows = 3
    launches = {"card": _launches(monkeypatch, rows, module=fused), "processor": _launches(monkeypatch, rows)}
    cfg = _config("master.txt", "master_entrained.txt")
    got = _run(typed, _acceptance(), cfg, recordings=(Recording(None, 0.05), Recording("tone", 0.05)),
               nd=cfg.params_tensor.expand(rows, -1), rescale=_cell_rescale(cfg).expand(rows, -1),
               inits=cfg.inits_tensor.expand(rows, -1), device=device, engine=engine)
    assert {name: len(calls) for name, calls in launches.items()} == {"card": int(ran_on == "card"),
                                                                      "processor": int(ran_on == "processor")}
    for recording in got:
        assert recording.simulator == "fused/1"
        assert recording.channels.device.type == recording.drive.device.type == device


def test_a_constant_the_printer_refuses_is_refused_before_anything_is_simulated(typed, monkeypatch):
    """On a kernel, a recorded channel holding a constant single precision cannot hold, x times 1e39, is refused under
    the experiment, which holds the channels, the sentence naming the channel, before anything is simulated or drawn:
    the printer that writes every kernel, the card's and the processor's copy, refuses it before anything is compiled,
    and the refusal reaches the caller as the printer made it."""
    for module, name in ((pipeline, "gen_obs"), (fused, "simulate"), (cpu_kernel, "simulate")):
        monkeypatch.setattr(module, name, _never)
    generator = np.random.RandomState(3)
    held = generator.get_state()
    with pytest.raises(Refusal) as refused:
        _run(typed, replace(_acceptance(), channels=(Channel("big", "x*1e39"),)),
             _config("master.txt", "master_entrained.txt"), recordings=(Recording(None, 0.05),), inits=None,
             rng=generator, engine="processor")
    assert refused.value.field == "experiment" and "'big'" in refused.value.message, refused.value.message
    now = generator.get_state()
    assert np.array_equal(now[1], held[1]) and now[2:] == held[2:], "starts were drawn before the refusal"


def test_what_the_engines_cannot_take_is_a_caller_s_mistake(typed, monkeypatch):
    """A ValueError, not a refusal, before anything is simulated or built: an engine none of auto, card, processor and
    today; double precision asked of a kernel, which simulates in single precision alone; and a seed asked of today's
    simulator, which draws its noise from torch's global generators and has no key a seed could make."""
    _nothing_simulated(monkeypatch)
    cfg = _config("master.txt", "master_entrained.txt")
    for given in ({"engine": "gpu"}, {"engine": "auto", "dtype": _F64}, {"engine": "processor", "dtype": _F64},
                  {"engine": "today", "seed": 7}):
        with pytest.raises(ValueError) as mistake:
            _run(typed, _acceptance(), cfg, recordings=(Recording(None, 0.05),), **given)
        assert not isinstance(mistake.value, Refusal), given


def test_the_call_builds_the_step_today_s_simulator_takes(typed, monkeypatch):
    """A kernel takes the step today's simulator takes for its model: the corrected step, unless some variable's noise
    names that variable, where averaging the noise over a step would integrate another equation than the one typed.
    Through calls on the processor's copy, a spy on its build sees the typed 3D model's kernel built on the corrected
    step, and the kernel of a model whose noise strength is its own variable's square, D = x^2, on the plain one."""
    built, real = [], cpu_kernel.build

    def build(compiled, channels, *, corrected):
        built.append(corrected)
        return real(compiled, channels, corrected=corrected)

    monkeypatch.setattr(cpu_kernel, "build", build)
    _run(typed, _acceptance(), _config("master.txt", "master_entrained.txt"), recordings=(Recording(None, 0.05),),
         engine="processor", seed=1)
    with _model_of_one_s_own("UMTESTOWNNOISE", [{"name": "x", "drift": "-x", "D": "x^2", "init": 0.5}]) as spec:
        assert spec.compiled.self_dependent_noise and not typed.compiled.self_dependent_noise
        experiment = replace(_acceptance(), model=spec.name, conditions=(), recordings=(Recording(None, 0.05),))
        (got,) = recordings.simulate_recordings(spec, experiment, torch.zeros((1, 0)), {},
                                                torch.tensor([[62.14, 3.73]]), {"x_scale": 0, "t_scale": 1},
                                                inits=torch.full((1, 1), 0.5), tokens=("nm", "ms"), t_scale_hi=20.0,
                                                engine="processor", seed=1)
    assert built == [True, False], built
    assert bool(torch.isfinite(got.channels).all())


def test_a_kernel_puts_each_row_on_its_own_time_scale_scale_and_offset(monkeypatch):
    """On the processor's copy, three rows at time scales of 2, 3.73 and 20 ms and x_scales of 62.14, 50 and 30 nm are
    simulated in one launch, on the clock of a step per row, and each channel is made from its own row's parameters:
    "scaled", x at x_scale offset by t_scale, two columns of the box, and "raw", x as it is offset by 1.5. The model's
    trace is exact on any clock, x growing at its rate, 0.01, through the settling's 100 units of its own time and then
    by 1/t_scale of them per 1 ms frame, with no noise; so at frame f each row's "scaled" is x_scale 0.01 (100 + f /
    t_scale) + t_scale and its "raw" 0.01 (100 + f / t_scale) + 1.5, to single precision's rounding over the run's
    steps, where a scale, an offset or a time scale taken from another row would be off by a hundredth or more."""
    t_scales, x_scales = (2.0, 3.73, 20.0), (62.14, 50.0, 30.0)
    launches = _launches(monkeypatch, 3)
    with _rate_model() as spec:
        channels = (Channel("scaled", "x", "x_scale", "t_scale"), Channel("raw", "x", None, 1.5))
        experiment = replace(_acceptance(), model=spec.name, channels=channels, conditions=(),
                             recordings=(Recording(None, 0.2),))
        (got,) = recordings.simulate_recordings(
            spec, experiment, torch.full((3, 1), 0.01), {"rate": 0},
            torch.tensor([[x_scale, t_scale] for x_scale, t_scale in zip(x_scales, t_scales)]),
            {"x_scale": 0, "t_scale": 1}, inits=torch.zeros((3, 1)), tokens=("nm", "ms"), t_scale_hi=20.0,
            engine="processor", seed=1)
    assert len(launches) == 1 and launches[0]["clk"].per_row
    assert (got.simulator, tuple(got.channels.shape), tuple(got.drive.shape)) == ("fused/1", (3, 2, 200), (3, 0, 200))
    frames = torch.arange(200, dtype=_F64)
    for row, (x_scale, t_scale) in enumerate(zip(x_scales, t_scales)):
        x = 0.01 * (100.0 + frames / t_scale)
        torch.testing.assert_close(got.channels[row, 0].double(), x_scale * x + t_scale, rtol=1e-3, atol=0.0)
        torch.testing.assert_close(got.channels[row, 1].double(), x + 1.5, rtol=1e-3, atol=0.0)


def test_the_kernel_starts_each_recording_at_its_own(typed, monkeypatch):
    """On the processor's copy, as on today's simulator: without starts, each recording of the design draws its own for
    its four rows, in the design's order, from the numpy generator given, and is simulated from them, the three
    recordings of 0.1 s in one launch, each row's recordings together; with starts given, every recording starts there
    and nothing is drawn, by the test-launch either."""
    rows = 4
    launches = _launches(monkeypatch, rows)
    cfg = _config("master.txt", "master_entrained.txt")
    design = (Recording(None, 0.1), Recording("tone", 0.1), Recording(None, 0.1))
    box = dict(recordings=design, nd=cfg.params_tensor.expand(rows, -1), rescale=_cell_rescale(cfg).expand(rows, -1),
               engine="processor")
    _run(typed, _acceptance(), cfg, inits=None, rng=np.random.RandomState(3), **box)
    generator = np.random.RandomState(3)
    want = [drawn_inits(typed, rows, generator) for _recording in design]
    assert not torch.equal(want[0], want[1]) and not torch.equal(want[1], want[2])
    (launch,) = launches
    assert launch["recordings_per_row"] == 3 and launch["inits"].shape == (rows * 3, 3)
    starts = launch["inits"].reshape(rows, 3, 3)
    assert all(torch.equal(starts[:, slot], want[slot]) for slot in range(3))

    launches.clear()
    given = torch.tensor([[0.5, -1.0, 0.2], [1.0, 2.0, 0.4], [-3.0, 0.0, 0.6], [2.5, 1.5, 0.8]])
    generator = np.random.RandomState(3)
    held = generator.get_state()
    _run(typed, _acceptance(), cfg, inits=given, rng=generator, **box)
    now = generator.get_state()
    assert np.array_equal(now[1], held[1]) and now[2:] == held[2:], "starts were drawn though they were given"
    (launch,) = launches
    assert all(torch.equal(launch["inits"].reshape(rows, 3, 3)[:, slot], given) for slot in range(3))


def test_a_seed_fixes_the_recordings(typed):
    """On the processor's copy, two calls with the seed 7, the starts of each drawn from a numpy generator seeded alike,
    give the same recordings, bit for bit, their channels and their drives, and leave torch's processor generator as it
    was. The seed 8 gives other recordings from the same starts; and two calls without a seed draw two keys from
    torch's processor generator, and differ."""
    cfg = _config("master.txt", "master_entrained.txt")
    rows = 3
    box = dict(recordings=(Recording(None, 0.1), Recording("tone", 0.1)), nd=cfg.params_tensor.expand(rows, -1),
               rescale=_cell_rescale(cfg).expand(rows, -1), inits=None, engine="processor")
    held = torch.get_rng_state()
    first, again = (_run(typed, _acceptance(), cfg, seed=7, rng=np.random.RandomState(5), **box) for _call in range(2))
    assert torch.equal(torch.get_rng_state(), held), "a seeded call drew from torch's processor generator"
    for one, other in zip(first, again):
        assert torch.equal(one.channels, other.channels) and torch.equal(one.drive, other.drive)
    eight = _run(typed, _acceptance(), cfg, seed=8, rng=np.random.RandomState(5), **box)
    assert not any(torch.equal(one.channels, other.channels) for one, other in zip(first, eight))
    unseeded = [_run(typed, _acceptance(), cfg, rng=np.random.RandomState(5), **box) for _call in range(2)]
    assert not any(torch.equal(one.channels, other.channels) for one, other in zip(*unseeded))


def test_the_measurement_noise_is_keyed_by_its_own_seed(typed):
    """On the processor's copy, the measurement noise is drawn under a key of its own, made from noise_seed. With x
    recorded twice, with a noise of 2.0 nm and without, two calls of one seed and one noise seed are the same bit for
    bit; another noise seed changes the noisy channel and leaves the noiseless one, and so the dynamics, bit for bit as
    they were; and the noisy channel less the noiseless one, the noise, has a mean near 0 and a spread near 2.0 nm over
    four rows of 500 frames, and the shape of a normal law: over its 2,000 draws, under the fixed seeds, the
    Kolmogorov-Smirnov test does not tell it from one (p above 0.01)."""
    cfg = _config("master.txt", "master_entrained.txt")
    acceptance = _acceptance()
    x = acceptance.channels[0]
    experiment = replace(acceptance, channels=(replace(x, name="noisy", noise=2.0), replace(x, name="quiet")))
    rows = 4
    box = dict(recordings=(Recording(None, 0.5),), nd=cfg.params_tensor.expand(rows, -1),
               rescale=_cell_rescale(cfg).expand(rows, -1), inits=cfg.inits_tensor.expand(rows, -1), engine="processor",
               seed=3)
    (one,), (again,), (other,) = (_run(typed, experiment, cfg, noise_seed=noise_seed, **box)
                                  for noise_seed in (7, 7, 8))
    assert torch.equal(one.channels, again.channels)
    assert torch.equal(one.channels[:, 1], other.channels[:, 1]), "the measurement noise moved the dynamics"
    assert not torch.equal(one.channels[:, 0], other.channels[:, 0]), "the noise seed did not change the noise"
    noise = (one.channels[:, 0] - one.channels[:, 1]).double()
    assert abs(float(noise.mean())) < 0.2 and abs(float(noise.std()) - 2.0) < 0.15, (noise.mean(), noise.std())
    shape = stats.kstest((noise / 2.0).flatten().numpy(), "norm")
    assert shape.pvalue > 0.01, shape


def test_recordings_of_different_lengths_draw_different_noise(typed, monkeypatch):
    """Recordings of one count of frames are simulated in one launch, and recordings of other lengths in launches of
    their own, every launch of a call drawing from counters no other launch of it uses. For three rows of one start on
    the processor's copy, spontaneous recordings of 1, 2, 2, 1 and 1 s are two launches, the three of 1 s together and
    the two of 2 s, whose recordings' global indices do not meet: the first launch takes 0 to 8, so the second begins
    at its row 5, 10 to 15, where a row found by rounding 9 over 2 down would begin at 8, the first launch's last. And
    no two of the fifteen recordings have the same first frame, as two drawing the same normals through the settling
    would."""
    rows = 3
    launches = _launches(monkeypatch, rows)
    cfg = _config("master_spont.txt", "master_spont.txt")
    lengths = (1.0, 2.0, 2.0, 1.0, 1.0)
    got = _run(typed, _acceptance(), cfg, recordings=tuple(Recording(None, length) for length in lengths),
               nd=cfg.params_tensor.expand(rows, -1), rescale=_cell_rescale(cfg).expand(rows, -1),
               inits=cfg.inits_tensor.expand(rows, -1), engine="processor", seed=11)
    assert [(launch["recordings_per_row"], launch["clk"].n_points, launch["row0"]) for launch in launches] == [
        (3, 1000, 0), (2, 2000, 5)]
    indices = [{(launch["row0"] + row) * launch["recordings_per_row"] + slot for row in range(rows)
                for slot in range(launch["recordings_per_row"])} for launch in launches]
    assert indices == [set(range(0, 9)), set(range(10, 16))] and not indices[0] & indices[1], indices
    firsts = [float(recording.channels[row, 0, 0]) for recording in got for row in range(rows)]
    assert len(set(firsts)) == len(lengths) * rows, firsts


def test_a_recording_past_the_guard_is_refused_before_anything_is_spent(typed, monkeypatch):
    """On a kernel, every recording of the design is held to the fine-step guard before anything is built, simulated or
    drawn: at a time scale of 1 ms on the master box, whose longest is 40 ms, a frame takes 40 fine steps, so a
    recording of 420 s takes 16,799,960 after its first frame, past 2^24, and a design of a recording of 0.05 s and then
    that one is refused under the experiment, though its first recording would fit."""
    _nothing_simulated(monkeypatch)
    cfg = _config("master.txt", "master_entrained.txt")
    rescale = _cell_rescale(cfg).clone()
    rescale[0, cfg.rescale_idx["t_scale"]] = 1.0
    generator = np.random.RandomState(3)
    held = generator.get_state()
    with pytest.raises(Refusal) as refused:
        _run(typed, _acceptance(), cfg, recordings=(Recording(None, 0.05), Recording(None, 420.0)), rescale=rescale,
             inits=None, rng=generator, engine="processor")
    assert refused.value.field == "experiment" and "16,799,960" in refused.value.message, refused.value.message
    now = generator.get_state()
    assert np.array_equal(now[1], held[1]) and now[2:] == held[2:], "starts were drawn before the refusal"


@pytest.mark.parametrize("at", _CARD_FAILURES)
def test_a_card_kernel_that_cannot_be_built_falls_back_for_a_small_job(typed, monkeypatch, caplog, at):
    """A card's kernel that cannot be built and test-launched, because there is no card, because NVRTC refuses its
    source, because the scan of its PTX finds double precision or because its test-launch fails, sends a small job, an
    observation's recordings, to the processor's copy, as the fallback allows by default: the recordings are simulated
    there and name the fused simulator, and the call logs exactly one warning record, saying that the card's kernel
    could not be built and why, and that the recordings are simulated on the processor's copy."""
    reason = _card_fails(monkeypatch, at=at)
    launches = _launches(monkeypatch, 1)
    cfg = _config("master.txt", "master_entrained.txt")
    with caplog.at_level(logging.INFO, logger="core"):
        got = _run(typed, _acceptance(), cfg, recordings=(Recording(None, 0.05), Recording("tone", 0.05)),
                   engine="card")
    said = [record for record in caplog.records if record.name.startswith("core") and record.levelno >= logging.WARNING]
    assert [(record.name, record.levelname) for record in said] == [("core.SBI.recordings", "WARNING")], said
    assert all(word in said[0].getMessage() for word in ("card", reason, "processor")), said
    assert [recording.simulator for recording in got] == ["fused/1", "fused/1"] and len(launches) == 1
    assert all(bool(torch.isfinite(recording.channels).all()) for recording in got)


@pytest.mark.parametrize("at", _CARD_FAILURES)
def test_a_card_kernel_that_cannot_be_built_refuses_without_fallback(typed, monkeypatch, at):
    """Without the fallback, a card's kernel that cannot be built and test-launched, because there is no card, because
    NVRTC refuses its source, because the scan of its PTX finds double precision or because its test-launch fails, is
    refused under the model before anything is simulated or drawn, the processor's copy not even built, the sentence
    naming the card's kernel and why."""
    for module, name in ((pipeline, "gen_obs"), (fused, "simulate"), (cpu_kernel, "build"), (cpu_kernel, "simulate")):
        monkeypatch.setattr(module, name, _never)
    reason = _card_fails(monkeypatch, at=at)             # at "launch", the card's every launch fails, not _never
    generator = np.random.RandomState(3)
    held = generator.get_state()
    with pytest.raises(Refusal) as refused:
        _run(typed, _acceptance(), _config("master.txt", "master_entrained.txt"),
             recordings=(Recording(None, 0.05), Recording("tone", 0.05)), inits=None, rng=generator, engine="card",
             fallback=False)
    assert refused.value.field == "model"
    assert all(word in refused.value.message for word in ("card", reason)), refused.value.message
    now = generator.get_state()
    assert np.array_equal(now[1], held[1]) and now[2:] == held[2:], "starts were drawn before the refusal"


@pytest.mark.gpu
def test_a_card_whose_memory_cannot_be_read_falls_back_to_the_processor(typed, monkeypatch, caplog):
    """A card whose free memory cannot be read (torch.cuda.mem_get_info failing, a stand-in here) is a card that cannot
    run its kernel. With the fallback, a small job runs on the processor's copy, with one warning record saying that the
    card's kernel could not be built and test-launched, why, and that the recordings are simulated on the processor's
    copy, rather than on the card against the small budget the planner keeps for a card it cannot read. Without it, the
    call is refused under the model before anything is simulated or drawn, the sentence naming the card and why."""
    why = "the card's free memory could not be read, for the test"

    def unreadable(*args, **kwargs):
        raise RuntimeError(why)

    monkeypatch.setattr(torch.cuda, "mem_get_info", unreadable)
    cfg = _config("master.txt", "master_entrained.txt")
    launches = {"card": _launches(monkeypatch, 1, module=fused), "processor": _launches(monkeypatch, 1)}
    with caplog.at_level(logging.INFO, logger="core"):
        got = _run(typed, _acceptance(), cfg, recordings=(Recording(None, 0.05),), engine="card")
    said = [record for record in caplog.records if record.name.startswith("core") and record.levelno >= logging.WARNING]
    assert [(record.name, record.levelname) for record in said] == [("core.SBI.recordings", "WARNING")], said
    assert all(word in said[0].getMessage() for word in ("card", why, "processor")), said
    assert {name: len(calls) for name, calls in launches.items()} == {"card": 0, "processor": 1}
    assert got[0].simulator == "fused/1" and bool(torch.isfinite(got[0].channels).all())
    _nothing_simulated(monkeypatch)
    generator = np.random.RandomState(3)
    held = generator.get_state()
    with pytest.raises(Refusal) as refused:
        _run(typed, _acceptance(), cfg, recordings=(Recording(None, 0.05),), inits=None, rng=generator, engine="card",
             fallback=False)
    assert refused.value.field == "model"
    assert all(word in refused.value.message for word in ("card", why)), refused.value.message
    now = generator.get_state()
    assert np.array_equal(now[1], held[1]) and now[2:] == held[2:], "starts were drawn before the refusal"


@pytest.mark.gpu
@pytest.mark.parametrize("fallback", [True, False])
def test_an_out_of_memory_error_in_the_test_launch_is_an_out_of_memory_error(typed, monkeypatch, caplog, fallback):
    """An out-of-memory error in the card's two-row test launch says that the card is short of memory, not that it
    cannot run its kernel: with the fallback and without it, the call raises it as it is, for its caller to simulate
    fewer rows, as it raises an out-of-memory error from a launch: no refusal, no warning, and the processor's copy not
    even built."""
    for module, name in ((pipeline, "gen_obs"), (cpu_kernel, "build"), (cpu_kernel, "simulate")):
        monkeypatch.setattr(module, name, _never)

    def short(kernel, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 MiB, for the test")

    monkeypatch.setattr(fused, "simulate", short)
    with caplog.at_level(logging.INFO, logger="core"), pytest.raises(torch.OutOfMemoryError) as caught:
        _run(typed, _acceptance(), _config("master.txt", "master_entrained.txt"),
             recordings=(Recording(None, 0.05), Recording("tone", 0.05)), engine="card", fallback=fallback)
    assert not isinstance(caught.value, Refusal) and "for the test" in str(caught.value), repr(caught.value)
    said = [record for record in caplog.records if record.name.startswith("core") and record.levelno >= logging.WARNING]
    assert said == [], [record.getMessage() for record in said]


@pytest.mark.gpu
@pytest.mark.parametrize("fallback", [True, False])
def test_an_out_of_memory_error_reading_the_card_s_memory_is_an_out_of_memory_error(typed, monkeypatch, caplog,
                                                                                     fallback):
    """A reading of the card's free memory that fails for want of memory, as such a reading fails on a card refusing
    service (the driver's error, which torch raises as a plain RuntimeError), says that the card is short of memory, not
    that it cannot run its kernel: with the fallback and without it, the call raises it as it was raised, as the
    trainer's call does, for its caller to simulate fewer rows: no refusal, no warning, and nothing built."""
    for module, name in ((pipeline, "gen_obs"), (fused, "build"), (fused, "simulate"), (cpu_kernel, "build"),
                         (cpu_kernel, "simulate")):
        monkeypatch.setattr(module, name, _never)
    short = RuntimeError("CUDA error: out of memory, for the test")

    def unreadable(*args, **kwargs):
        raise short

    monkeypatch.setattr(torch.cuda, "mem_get_info", unreadable)
    with caplog.at_level(logging.INFO, logger="core"), pytest.raises(RuntimeError) as caught:
        _run(typed, _acceptance(), _config("master.txt", "master_entrained.txt"), recordings=(Recording(None, 0.05),),
             engine="card", fallback=fallback)
    assert caught.value is short and pipeline._is_oom(caught.value), repr(caught.value)
    said = [record for record in caplog.records if record.name.startswith("core") and record.levelno >= logging.WARNING]
    assert said == [], [record.getMessage() for record in said]


@pytest.mark.parametrize("at", ["compile", "launch"])
def test_a_processor_copy_that_cannot_be_built_is_refused(typed, monkeypatch, caplog, at):
    """A processor's copy that cannot be built and test-launched, because Zig's C compiler refuses its source or because
    its test-launch fails, is refused under the model before anything is simulated, the sentence naming the processor's
    copy and why; nothing falls to today's simulator. A card's kernel that cannot be built, here for want of a card,
    with the fallback, whose processor's copy cannot be built and test-launched either, is refused the same way, the
    sentence naming both failures; and the call logs no warning, since the warning that its recordings are simulated on
    the copy is logged only once the copy is built and test-launched."""
    for module, name in ((pipeline, "gen_obs"), (fused, "simulate"), (cpu_kernel, "simulate")):
        monkeypatch.setattr(module, name, _never)
    _processor_fails(monkeypatch, "the processor's refusal", at=at)  # at "launch", every launch fails, not _never
    cfg = _config("master.txt", "master_entrained.txt")
    design = (Recording(None, 0.05), Recording("tone", 0.05))
    with pytest.raises(Refusal) as refused:
        _run(typed, _acceptance(), cfg, recordings=design, engine="processor")
    assert refused.value.field == "model"
    assert all(word in refused.value.message for word in ("processor", "the processor's refusal")), refused.value
    reason = _card_fails(monkeypatch, at="absent")
    with caplog.at_level(logging.INFO, logger="core"), pytest.raises(Refusal) as refused:
        _run(typed, _acceptance(), cfg, recordings=design, engine="card")
    assert refused.value.field == "model"
    assert all(word in refused.value.message for word in ("card", reason, "the processor's refusal")), (
        refused.value.message)
    said = [record for record in caplog.records if record.name.startswith("core") and record.levelno >= logging.WARNING]
    assert said == [], [record.getMessage() for record in said]


@pytest.mark.parametrize("engine", ["processor", pytest.param("card", marks=pytest.mark.gpu)])
def test_every_launch_s_drive_layout_is_test_launched_before_any_launch(typed, monkeypatch, caplog, engine):
    """Each of a call's launches is test-launched, its drive layout built and run, before any is launched for real, so
    that a layout that cannot be built fails before anything is spent, whichever launch needs it. A spontaneous
    recording of 0.05 s and then a tone of 0.1 s are two launches, the spontaneous one first, and only the second's
    layout packs a drive. With every source holding a drive layout refused, the processor's copy is refused under the
    model, and the card's kernel falls back to the processor's copy, with its one warning, neither after any real
    launch of the kernel that could not be built."""
    rows, layout = 3, "dl[q] = drv[q]"             # a driven layout's source copies its settings into registers so
    cfg = _config("master.txt", "master_entrained.txt")
    box = dict(recordings=(Recording(None, 0.05), Recording("tone", 0.1)), nd=cfg.params_tensor.expand(rows, -1),
               rescale=_cell_rescale(cfg).expand(rows, -1), inits=cfg.inits_tensor.expand(rows, -1))
    launches = {"card": _launches(monkeypatch, rows, module=fused), "processor": _launches(monkeypatch, rows)}
    if engine == "processor":
        load = cpu_kernel._Workspace.load

        def refuse_layouts(self, source):
            if layout in source:
                raise cpu_kernel.CompileError("a source holding a drive layout, refused for the test")
            return load(self, source)

        monkeypatch.setattr(cpu_kernel, "_BUILT", {})
        monkeypatch.setattr(cpu_kernel, "_LAYOUTS", {})
        monkeypatch.setattr(cpu_kernel._Workspace, "load", refuse_layouts)
        with pytest.raises(Refusal) as refused:
            _run(typed, _acceptance(), cfg, engine="processor", **box)
        assert refused.value.field == "model" and "drive layout" in refused.value.message, refused.value.message
        assert {name: len(calls) for name, calls in launches.items()} == {"card": 0, "processor": 0}
        return
    compile_ptx = nvrtc.compile_ptx

    def refuse_card_layouts(source, name, **kwargs):
        if layout in source:
            raise nvrtc.CompileError(f"NVRTC could not compile {name}: a source holding a drive layout, refused for "
                                     f"the test")
        return compile_ptx(source, name, **kwargs)

    monkeypatch.setattr(fused, "_BUILT", {})
    monkeypatch.setattr(fused, "_LAYOUTS", {})
    monkeypatch.setattr(nvrtc, "compile_ptx", refuse_card_layouts)
    with caplog.at_level(logging.INFO, logger="core"):
        got = _run(typed, _acceptance(), cfg, engine="card", **box)
    said = [record for record in caplog.records if record.name.startswith("core") and record.levelno >= logging.WARNING]
    assert len(said) == 1 and "drive layout" in said[0].getMessage(), [record.getMessage() for record in said]
    assert {name: len(calls) for name, calls in launches.items()} == {"card": 0, "processor": 2}
    assert all(bool(torch.isfinite(recording.channels).all()) for recording in got)


def test_a_launch_that_fails_after_the_test_launch_stops_the_call_naming_its_engine(typed, monkeypatch):
    """Once the kernel is built and test-launched, a launch that fails stops the call with a SimulationError naming the
    engine it failed on, the error chained; but a ValueError, a refusal or a caller's mistake the kernel's checks find
    before anything is launched, reaches the caller as it was raised, and so does an out-of-memory error, for the
    caller to simulate fewer rows."""
    rows = 3
    cfg = _config("master.txt", "master_entrained.txt")
    box = dict(recordings=(Recording(None, 0.05),), nd=cfg.params_tensor.expand(rows, -1),
               rescale=_cell_rescale(cfg).expand(rows, -1), inits=cfg.inits_tensor.expand(rows, -1), engine="processor")
    with monkeypatch.context() as failing:
        _launches(failing, rows, RuntimeError("the launch failed, for the test"))
        with pytest.raises(SimulationError) as failed:
            _run(typed, _acceptance(), cfg, **box)
    assert "processor" in str(failed.value) and isinstance(failed.value.__cause__, RuntimeError), str(failed.value)
    mistake = ValueError("a caller's mistake the kernel's checks found, for the test")
    with monkeypatch.context() as checked:
        _launches(checked, rows, mistake)
        with pytest.raises(ValueError) as caught:
            _run(typed, _acceptance(), cfg, **box)
    assert caught.value is mistake, repr(caught.value)
    _launches(monkeypatch, rows, torch.OutOfMemoryError("Out of memory, for the test"))
    with pytest.raises(torch.OutOfMemoryError):
        _run(typed, _acceptance(), cfg, **box)


def _budget(monkeypatch, elements: list) -> list:
    """The memory budget every call and every launch is checked against, on any device, made ``elements[0]`` by a
    stand-in for ``pipeline.sim_memory_budget_elements``, so that a test may change it between calls. The list returned
    keeps each device the budget was read for, in order."""
    asked = []

    def budget(device, dtype):
        asked.append(torch.device(device))
        return elements[0]

    monkeypatch.setattr(pipeline, "sim_memory_budget_elements", budget)
    return asked


def test_a_call_past_its_memory_budget_is_refused_whole_before_anything_is_spent(typed, monkeypatch, caplog):
    """On a kernel the whole call is counted before anything is built, drawn or launched, against the budget its
    kernel's own check reads on the kernel's device (pipeline.sim_memory_budget_elements, made small here by a
    stand-in): the largest of its launches while it runs and its recordings are cut from it (its outputs, starts, final
    states and packed drive, and one slot's channels copied and its drive twice in double), with every recording once
    cut and every start drawn, which are kept on that device. Four rows of a tone recording of 0.05 s and a spontaneous
    one of 0.2 s, on the processor's copy, hold 1,912 elements a row at the call's peak: the spontaneous launch's 406
    (its channel and its drive at 200 frames, its start and its final state) and 1,000 while it is cut (200 frames of
    one channel and of a drive twice in double), and 500 elements of kept recordings and 6 of starts. One element short
    of four such rows the call raises an out-of-memory error today's halving recognises, naming the 4 rows asked for and
    the 3 that fit, though its longest launch alone fits the kernel's own count: nothing is built or simulated, no start
    is drawn, torch's processor generator is as it was, the budget is read for the processor alone, and the learned
    cap, which only an allocation that fails feeds, is untouched. At four rows' count the call runs, in its two
    launches. And a call whose card's kernel cannot be built, here for want of a card, is counted against the
    processor's budget, where its fallback would run it, the error naming the card's failure, with no warning that its
    recordings were simulated there."""
    cfg = _config("master.txt", "master_entrained.txt")
    rows, channels, entries, n_vars = 4, 1, 1, 3
    tone, quiet = 50, 200                                                 # the frames of the call's two launches
    # Each launch's hold while it runs and is cut (the tone's packs one component), and what the call keeps.
    quiet_launch = (channels + entries) * quiet + 2 * n_vars + quiet * (channels + 4 * entries)
    tone_launch = (channels + entries) * tone + 2 * n_vars + entries * (1 + 9) + tone * (channels + 4 * entries)
    kept = (channels + entries) * (tone + quiet) + 2 * n_vars
    per_row = max(quiet_launch, tone_launch) + kept
    assert (quiet_launch, tone_launch, kept, per_row) == (1406, 366, 506, 1912)
    elements = [rows * per_row - 1]
    asked = _budget(monkeypatch, elements)
    monkeypatch.setattr(pipeline, "_BUDGET_CAP_ELEMENTS", None)
    monkeypatch.setattr(pipeline, "_budget_clean_runs", pipeline._budget_clean_runs)
    box = dict(recordings=(Recording("tone", 0.05), Recording(None, 0.2)), nd=cfg.params_tensor.expand(rows, -1),
               rescale=_cell_rescale(cfg).expand(rows, -1), inits=None)
    generator, torch_state = np.random.RandomState(3), torch.get_rng_state()
    held = generator.get_state()
    with monkeypatch.context() as guarded:
        _nothing_simulated(guarded)
        with pytest.raises(torch.OutOfMemoryError) as refused:
            _run(typed, _acceptance(), cfg, rng=generator, engine="processor", **box)
    assert pipeline._is_oom(refused.value)
    assert re.search(r"\b4 rows\b", str(refused.value)) and re.search(r"\b3 rows\b", str(refused.value)), refused.value
    assert asked == [_CPU], asked
    now = generator.get_state()
    assert np.array_equal(now[1], held[1]) and now[2:] == held[2:], "starts were drawn before the refusal"
    assert torch.equal(torch.get_rng_state(), torch_state) and pipeline._BUDGET_CAP_ELEMENTS is None
    assert fused.rows_that_fit(rows, 1, channels, entries, quiet, n_vars, _CPU) == rows

    elements[0] = rows * per_row
    launches = _launches(monkeypatch, rows)
    got = _run(typed, _acceptance(), cfg, rng=np.random.RandomState(3), engine="processor", **box)
    assert [launch["clk"].n_points for launch in launches] == [tone, quiet]
    assert all(bool(torch.isfinite(recording.channels).all()) for recording in got)

    elements[0] = rows * per_row - 1
    reason = _card_fails(monkeypatch, at="absent")
    asked.clear()
    with monkeypatch.context() as guarded, caplog.at_level(logging.INFO, logger="core"):
        _nothing_simulated(guarded)
        with pytest.raises(torch.OutOfMemoryError) as refused:
            _run(typed, _acceptance(), cfg, rng=np.random.RandomState(3), engine="card", **box)
    assert asked == [_CPU], asked
    assert reason in str(refused.value) and re.search(r"\b3 rows\b", str(refused.value)), refused.value
    said = [record for record in caplog.records if record.name.startswith("core") and record.levelno >= logging.WARNING]
    assert said == [], [record.getMessage() for record in said]


@pytest.mark.gpu
def test_a_call_holds_no_more_on_the_card_than_its_count(typed, monkeypatch):
    """The whole call's count bounds what a call holds on the card, where its kernel's own count does not. For 64 rows
    of a tone recording of 1 s, a spontaneous one of 1 s and a tone recording of 0.5 s on the card, kept there, the
    count is read from the out-of-memory error a budget of 0 raises; then, the kernel and its layouts built by a first
    call, the peak of the memory allocated over a second (torch.cuda.max_memory_allocated, above what was allocated
    before it) passes the kernel's own count of its larger launch (its outputs, starts, final states and packed drive),
    since the call cuts each recording out of that launch's outputs while they are held, and stays within the call's."""
    cfg = _config("master.txt", "master_entrained.txt")
    rows = 64
    box = dict(recordings=(Recording("tone", 1.0), Recording(None, 1.0), Recording("tone", 0.5)),
               nd=cfg.params_tensor.expand(rows, -1), rescale=_cell_rescale(cfg).expand(rows, -1),
               inits=cfg.inits_tensor.expand(rows, -1), device=_CARD, engine="card", fallback=False, seed=5)
    with monkeypatch.context() as small:
        small.setattr(pipeline, "sim_memory_budget_elements", lambda device, dtype: 0)
        with pytest.raises(torch.OutOfMemoryError) as refused:
            _run(typed, _acceptance(), cfg, **box)
    counted = int(re.search(r"would hold ([\d,]+) elements", str(refused.value)).group(1).replace(",", ""))
    _run(typed, _acceptance(), cfg, **box)
    torch.cuda.synchronize(_CARD)
    torch.cuda.reset_peak_memory_stats(_CARD)
    before = torch.cuda.memory_allocated(_CARD)
    got = _run(typed, _acceptance(), cfg, **box)
    torch.cuda.synchronize(_CARD)
    peak = torch.cuda.max_memory_allocated(_CARD) - before
    kernel = fused.peak_elements(rows, 2, 1, 1, 1000, 3, components=1)    # the larger launch: two slots of 1,000 frames
    assert 4 * kernel < peak <= 4 * counted, (kernel, peak // 4, counted)
    assert all(recording.channels.device.type == "cuda" for recording in got)


# ── the law ───────────────────────────────────────────────────────────────────────────────────────────────────────────
# Three parameter sets of the typed 3D model: the master cell's, and two drawn from the master box that the stability
# screen of the built-in 3D model keeps.
_LAW_SETS = (
    {"k": 0.8, "lam": 3.57, "f_max": 1.32, "tau": 0.027, "tau_c": 0.268, "s": 0.95, "delta_E": 10.0, "beta": 14.1,
     "n": 50.0, "temp": 1.5},
    {"k": 3.655738592147827, "lam": 28.873687744140625, "f_max": 17.184675216674805, "tau": 0.9780533909797668,
     "tau_c": 1.5882688760757446, "s": 2.370668411254883, "delta_E": 18.359975814819336, "beta": 41.458473205566406,
     "n": 221.56393432617188, "temp": 0.507429838180542},
    {"k": 0.25367191433906555, "lam": 32.767635345458984, "f_max": 2.569251298904419, "tau": 0.6860252022743225,
     "tau_c": 4.080554485321045, "s": 0.7883877754211426, "delta_E": 0.5846701264381409, "beta": 90.14832305908203,
     "n": 285.8075866699219, "temp": 6.888027191162109},
)
_LAW_ROWS, _LAW_SECONDS, _Z_LIMIT = 1024, 4.0, 4.5
_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
_N_BANDS, _BAND_LO, _BAND_HI = 12, 1.0, 450.0          # the spectrum's bands, spaced evenly in log frequency, in Hz


def _band_edges() -> np.ndarray:
    return np.logspace(math.log10(_BAND_LO), math.log10(_BAND_HI), _N_BANDS + 1)


def _band_weights(freqs: np.ndarray) -> np.ndarray:
    """``(bands, bins)``: the share of each band each bin of the spectrum covers, the bin centred on its frequency and
    as wide as the spacing, over the band's width, so that each band's weights sum to 1."""
    width, edges = float(freqs[1] - freqs[0]), _band_edges()
    lo, hi = freqs - width / 2.0, freqs + width / 2.0
    weights = np.stack([np.clip(np.minimum(b, hi) - np.maximum(a, lo), 0.0, None) / (b - a)
                        for a, b in zip(edges[:-1], edges[1:])])
    assert np.allclose(weights.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
    return weights


def _law_names(driven: bool) -> list[str]:
    edges = _band_edges()
    names = [f"log power {a:.3g}-{b:.3g} Hz" for a, b in zip(edges[:-1], edges[1:])]
    names += [f"quantile {q:g}" for q in _QUANTILES] + ["mean", "spread"]
    return names + (["lock-in amplitude", "lock-in phase"] if driven else [])


def _law_statistics(x: np.ndarray, rate: float, cycles: float | None) -> np.ndarray:
    """Each recording's statistics, ``(recordings, statistics)``, in ``_law_names``' order, from its frames ``x``
    (recordings, frames) taken at ``rate`` frames a second: the log of its spectrum (Welch's, Hann windows of one
    second overlapping by half) in each band, its quantiles, its mean and its spread; and, driven by a tone of
    ``cycles`` cycles a frame, the amplitude and the phase of its lock-in at the tone."""
    per = int(round(rate))
    freqs, power = signal.welch(x, fs=rate, window="hann", nperseg=per, noverlap=per // 2, axis=-1)
    mean = x.mean(axis=-1)
    columns = [np.log(power) @ _band_weights(freqs).T, np.quantile(x, _QUANTILES, axis=-1).T, mean[:, None],
               x.std(axis=-1)[:, None]]
    if cycles is not None:
        theta = 2.0 * math.pi * cycles * np.arange(x.shape[-1])
        centred = x - mean[:, None]
        lock_in = (2.0 / x.shape[-1]) * (centred @ np.cos(theta) - 1j * (centred @ np.sin(theta)))
        columns += [np.abs(lock_in)[:, None], np.angle(lock_in)[:, None]]
    return np.concatenate(columns, axis=1)


def _z(a: np.ndarray, b: np.ndarray, phase: int | None) -> np.ndarray:
    """For each statistic, ``b``'s mean less ``a``'s over the standard error of the difference; the column ``phase``,
    an angle, first wrapped on both sides about their pooled circular mean."""
    if phase is not None:
        a, b = a.copy(), b.copy()
        middle = np.angle(np.exp(1j * np.concatenate([a[:, phase], b[:, phase]])).mean())
        for side in (a, b):
            side[:, phase] = middle + np.angle(np.exp(1j * (side[:, phase] - middle)))
    error = np.sqrt(a.var(axis=0, ddof=1) / len(a) + b.var(axis=0, ddof=1) / len(b))
    difference = b.mean(axis=0) - a.mean(axis=0)
    return np.divide(difference, error, out=np.where(difference == 0.0, 0.0, np.inf), where=error > 0.0)


def _law_figures(spec, monkeypatch) -> dict:
    """The law check's figures: for each comparison, the card's kernel against today's simulator and the processor's
    copy against the card's, each parameter set and each condition, the statistics' names and their z. Each side
    simulates _LAW_ROWS rows of a spontaneous recording and a recording at the acceptance experiment's tone, 2 pN at
    31.64 Hz, each _LAW_SECONDS long, at the master cell's scales (x_scale 62.14 nm, t_scale 3.73 ms, f_scale 10 pN) on
    the master box, its starts drawn by the model's own rule and its noise drawn under a seed of its own, so that the
    sides are independent samples; every recording of every side is finite. The card's side runs with no fallback, and
    each kernel's simulate is seen to launch once a set, so that a side is its kernel's or the check fails."""
    cfg = _config("master.txt", "master_entrained.txt")
    acceptance = _acceptance()
    design = (Recording(None, _LAW_SECONDS), Recording("tone", _LAW_SECONDS))
    rate, cycles = 1.0 / acceptance.frame_interval, 31.64 * acceptance.frame_interval
    rescale = _cell_rescale(cfg).expand(_LAW_ROWS, -1)
    launches = {"card": _launches(monkeypatch, _LAW_ROWS, module=fused), "processor": _launches(monkeypatch, _LAW_ROWS)}
    figures = {}
    for k, values in enumerate(_LAW_SETS):
        nd = cfg.params_tensor.clone()
        for name, value in values.items():
            nd[0, cfg.nd_idx[name]] = value
        box = dict(recordings=design, nd=nd.expand(_LAW_ROWS, -1), rescale=rescale, inits=None)
        with seeded(1000 + k, _CARD):
            today = _run(spec, acceptance, cfg, rng=np.random.RandomState(1000 + k), device=_CARD, engine="today",
                         **box)
        card = _run(spec, acceptance, cfg, rng=np.random.RandomState(2000 + k), device=_CARD, engine="card",
                    fallback=False, seed=2000 + k, **box)
        processor = _run(spec, acceptance, cfg, rng=np.random.RandomState(3000 + k), engine="processor",
                         seed=3000 + k, **box)
        statistics = {}
        for side, made in (("today", today), ("card", card), ("processor", processor)):
            x = [recording.channels[:, 0].double().cpu().numpy() for recording in made]
            assert all(np.isfinite(frames).all() for frames in x), (side, k)
            statistics[side] = [_law_statistics(frames, rate, None if recording.condition is None else cycles)
                                for frames, recording in zip(x, made)]
        for slot, condition in enumerate(("spontaneous", "tone")):
            names = _law_names(condition == "tone")
            phase = names.index("lock-in phase") if condition == "tone" else None
            figures[("card against today", k, condition)] = (
                names, _z(statistics["today"][slot], statistics["card"][slot], phase))
            figures[("processor against card", k, condition)] = (
                names, _z(statistics["card"][slot], statistics["processor"][slot], phase))
    assert {name: len(calls) for name, calls in launches.items()} == {"card": len(_LAW_SETS),
                                                                      "processor": len(_LAW_SETS)}, launches.keys()
    return figures


@pytest.mark.gpu
def test_the_kernel_records_what_today_records_in_law(typed, monkeypatch):
    """The card's kernel records what today's simulator records, in law, and so does the processor's copy against the
    card's kernel: for the typed 3D model at three parameter sets, 1,024 recordings of 4 s a side, spontaneous and at
    the tone, each statistic of a recording (the log of its spectrum in 12 bands from 1 to 450 Hz, 5 quantiles, its
    mean, its spread and, at the tone, its lock-in's amplitude and phase) has the same mean on both sides: the
    difference of the means over its standard error is below 4.5 in size, 240 statistics in all. The card's side is
    the card's kernel's, run with no fallback."""
    figures = _law_figures(typed, monkeypatch)
    assert sum(len(z) for _names, z in figures.values()) == 2 * len(_LAW_SETS) * (19 + 21)
    failing = [(key, name, float(value)) for key, (names, z) in figures.items() for name, value in zip(names, z)
               if not abs(value) < _Z_LIMIT]
    assert not failing, failing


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


def _is_module(dotted: str) -> bool:
    """Whether ``dotted`` names a module of the repository: a file of that name, or a package's folder."""
    where = REPO.joinpath(*dotted.split("."))
    return where.with_suffix(".py").is_file() or (where / "__init__.py").is_file()


def _imported(path: Path) -> set:
    """Every module a file imports, by its full dotted name, however the import is written: ``import a.b``; ``from a
    import b``, kept as ``a.b`` when ``b`` is a module of the repository and as ``a`` when it is a name in ``a``, so
    that a module taken from a package names that module and not every other its package imports; a relative import,
    read from the file's own package; and a name handed to ``importlib.import_module``."""
    package = path.relative_to(REPO).with_suffix("").parts[:-1]
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = list(package[:len(package) - node.level + 1]) if node.level else []
            module = ".".join(base + (node.module.split(".") if node.module else []))
            for alias in node.names:
                taken = f"{module}.{alias.name}"
                names.add(taken if _is_module(taken) else module)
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
    """An entry point's step and exponential start at their onset and take no offset (core/drives.py), where the
    forced mode's keep both, and the fused simulator packs a condition's drive by the same rules, so the promise that
    nothing else the window or the command line runs computes anything different rests on core.drives being reached
    only through core.SBI.recordings, the trainer's simulation call and the set simulation call that reuse its
    helpers, the fused simulator they run, the design draws, which give a drawn design's components as a drive's and
    simulate nothing, the set trainer, which runs the set simulation call, its records, which read the simulator's
    version, the inference from sets of recordings, which reads a bench recording's drive at its frames as the
    recordings call does, the calibration of a set posterior at a design, which runs the set simulation call, the
    readable predictive check, which runs it too, the step check and the use of each part of the input, which run it
    too, the pass rule, which runs the calibration and the predictive check, the narrowing round, which runs the set
    trainer, and the average of set posteriors, which reads their records; and, of the front ends, through the command
    line's family of sets of recordings, which runs the set trainer, the average, the inference, the calibration, the
    predictive check, the pass rule, the step check, the input use and the narrowing round, and the window's steps that
    run the set path where a press runs. Under
    core/, the files that import core.drives, directly or through other files that do, are core/SBI/recordings.py, the
    trainer's call core/SBI/training_rows.py, the set simulation call core/SBI/set_simulation.py, the design draws
    core/SBI/design_draws.py, the set trainer core/SBI/set_training.py, its records core/SBI/set_records.py, the average
    core/SBI/set_average.py, the inference core/SBI/set_inference.py, the calibration core/SBI/set_calibration.py, the
    predictive check core/SBI/set_predictive.py, the pass rule core/SBI/set_pass_rule.py, the step check and the input
    use core/SBI/set_checks.py, the narrowing round core/SBI/set_rounds.py, the fused simulator's two modules,
    core/Solvers/fused.py and core/Solvers/cpu_kernel.py, and the command line's family core/tool/sets.py, with, through
    it, the tool's package core/tool/__init__.py, which registers it, and the tool's entry core/__main__.py,
    which takes the tool's entry from the package. Of the window's files, seven enter the drives' path, each where a
    press runs: the card test of sets of recordings, through core/SBI/set_records.py, whose configuration of the twin
    it reads, and core/tool/sets.py, the command line's own run of it, which it runs in a scratch store; the Prior step, through core/SBI/set_records.py, as its build or its load of the prior a training on
    sets of recordings draws from runs, which reads no drive for either; the Inference step, through
    core/SBI/set_inference.py, which its inference on recordings, of a bench experiment's drives, or on a simulated cell
    at a design runs, and core/SBI/set_predictive.py, which the predictive check of the observation it made runs; the
    Training step, through
    core/SBI/set_average.py, which its averaged training and its average of saved trainings run, core/SBI/set_records.py,
    which its load of a set posterior runs, and core/SBI/set_rounds.py, which the Continue of a narrowing round's
    unfinished average runs; and the reading of what a reopened window offers, and the help each step's Continue of an
    average takes from it, through core/SBI/set_average.py, which lists the averages begun and not finished and
    simulates nothing, and core/SBI/set_records.py with core/SBI/set_inference.py, which read the posterior a round of
    an average narrows and the observation it narrows around before either step's Continue of it; the Checks step, through core/SBI/set_pass_rule.py, which its designs' presses run,
    core/SBI/set_checks.py, which the step check's and the use of each part of the input's run, and
    core/SBI/set_training.py, which the timing of a short fit runs; and the Narrowing round step, through
    core/SBI/set_rounds.py, which its round and its kept rounds' Resume and Continue run, core/SBI/set_inference.py,
    which its load of the observation a round narrows around runs, and core/SBI/set_records.py, which the load of the
    posterior a kept round narrows runs. The rest of the window reaches it through those. A module taken from a package names that
    module alone, so the tool's other modules, which
    take their siblings from the package, are not counted through it, and one that imported the drives' path itself
    would be. The two
    calls, the set trainer, which reads a family's settling as they do, and the inference are the files that import
    core.SBI.recordings, and the set trainer, the calibration and the predictive check, which draw their keys as the
    trainer's call does, are the three files that import the trainer's call, however the import is written."""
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
    window = [name for name in reach_the_drives if name.startswith("core/gui/")]
    entered = {name: sorted(module for module in imported[name] & reach if not module.startswith("core.gui"))
               for name in window}
    entered = {name: modules for name, modules in entered.items() if modules}
    assert entered == {
        "core/gui/check_scratch.py": ["core.SBI.set_records", "core.tool.sets"],
        "core/gui/panels/inference/prior_tab.py": ["core.SBI.set_records"],
        "core/gui/panels/inference/infer_tab.py": ["core.SBI.set_inference", "core.SBI.set_predictive"],
        "core/gui/panels/inference/posterior_tab.py": ["core.SBI.set_average", "core.SBI.set_records",
                                                       "core.SBI.set_rounds"],
        "core/gui/panels/inference/resume.py": ["core.SBI.set_average", "core.SBI.set_inference",
                                                "core.SBI.set_records"],
        "core/gui/panels/inference/tsnpe_tab.py": ["core.SBI.set_inference", "core.SBI.set_records",
                                                   "core.SBI.set_rounds"],
        "core/gui/panels/inference/validate_tab.py": ["core.SBI.set_checks", "core.SBI.set_pass_rule",
                                                      "core.SBI.set_training"]}, (window, entered)
    reach_the_drives = [name for name in reach_the_drives if not name.startswith("core/gui/")]
    reach_the_path = sorted(name for name, modules in imported.items() if "core.SBI.recordings" in modules)
    reach_the_call = sorted(name for name, modules in imported.items() if "core.SBI.training_rows" in modules)
    want = ["core/SBI/design_draws.py", "core/SBI/recordings.py", "core/SBI/set_average.py",
            "core/SBI/set_calibration.py", "core/SBI/set_checks.py", "core/SBI/set_inference.py",
            "core/SBI/set_pass_rule.py", "core/SBI/set_predictive.py", "core/SBI/set_records.py",
            "core/SBI/set_rounds.py",
            "core/SBI/set_simulation.py", "core/SBI/set_training.py", "core/SBI/training_rows.py",
            "core/Solvers/cpu_kernel.py", "core/Solvers/fused.py", "core/__main__.py", "core/tool/__init__.py",
            "core/tool/sets.py"]
    calls = ["core/SBI/set_inference.py", "core/SBI/set_simulation.py", "core/SBI/set_training.py",
             "core/SBI/training_rows.py"]
    keys = ["core/SBI/set_calibration.py", "core/SBI/set_predictive.py", "core/SBI/set_training.py"]
    assert (reach_the_drives, reach_the_path, reach_the_call) == (want, calls, keys), (
        reach_the_drives, reach_the_path, reach_the_call)


# The modules that read no other module's private name, by their paths under the repository. A module of the path that
# trains a posterior on recordings simulated on the card joins the list as it lands.
_KEEP_TO_PUBLIC_NAMES = ("core/SBI/reduced.py", "core/SBI/training_rows.py", "core/SBI/hybrid.py",
                         "core/SBI/hybrid_training.py", "core/SBI/recordings.py", "core/Solvers/fused.py",
                         "core/SBI/generic_set.py", "core/SBI/statistic_sets.py", "core/SBI/statistics_graphs.py",
                         "core/SBI/design_draws.py", "core/SBI/set_simulation.py", "core/SBI/set_encoder.py",
                         "core/SBI/set_training.py", "core/SBI/set_fit_state.py", "core/SBI/set_records.py",
                         "core/SBI/set_inference.py", "core/SBI/set_calibration.py", "core/SBI/set_predictive.py",
                         "core/SBI/set_checks.py", "core/SBI/set_rounds.py", "core/SBI/set_average.py",
                         "core/SBI/set_pass_rule.py", "core/SBI/set_models.py", "core/tool/sets.py")
# Today's training module is left as it stands while today's training runs on it: the helpers of its learned memory cap
# and of its out-of-memory handling, which the modules above read, keep their names.
_TODAY_S_TRAINING_HELPERS = frozenset(f"core.SBI.pipeline.{name}" for name in (
    "_budget_note_ok", "_budget_note_oom", "_is_oom", "_release_device_memory", "_short_err"))


def _private(name: str) -> bool:
    """Whether ``name`` is private: one leading underscore, not a dunder."""
    return name.startswith("_") and not name.startswith("__")


def _dotted(node, bound: dict) -> str | None:
    """The full dotted name of ``node``, a name or a chain of attributes from one, read through ``bound`` (each name a
    file binds by an import, to what it imports); None for anything else."""
    if isinstance(node, ast.Name):
        return bound.get(node.id)
    if isinstance(node, ast.Attribute):
        owner = _dotted(node.value, bound)
        return None if owner is None else f"{owner}.{node.attr}"
    return None


def _private_reads(source: str, package: tuple) -> set:
    """Every private name a file's ``source``, of the package ``package``, reads from a module under core/, each by its
    full dotted name, however the import is written (``import a.b``, ``import a.b as c``, ``from a import b``, a
    relative import read from the package, an import inside a function): an attribute of a name it imports from core/
    (``fused._x``, ``recordings.Class._y``, ``core.SBI.pipeline._z``), and a private name it imports by name."""
    tree = ast.parse(source)
    bound, found = {}, set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                bound[alias.asname or root] = alias.name if alias.asname else root
        elif isinstance(node, ast.ImportFrom):
            base = list(package[:len(package) - node.level + 1]) if node.level else []
            module = ".".join(base + (node.module.split(".") if node.module else []))
            for alias in node.names:
                bound[alias.asname or alias.name] = f"{module}.{alias.name}"
                if _private(alias.name) and module.split(".")[0] == "core":
                    found.add(f"{module}.{alias.name}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and _private(node.attr):
            owner = _dotted(node.value, bound)
            if owner is not None and owner.split(".")[0] == "core":
                found.add(f"{owner}.{node.attr}")
    return found


def test_no_module_reads_another_modules_private_name():
    """A module's private names are its own: none of the modules listed reads another module's private name, however it
    imports it, but today's training module's helpers, which keep their names while today's training runs on it. The
    scan is not blind: in a file written for it, it finds a read of each kind it looks for, and nothing else."""
    seen = _private_reads("import core.SBI.pipeline\n"
                          "import torch\n"
                          "from core.Solvers import fused as f\n"
                          "from . import clock\n"
                          "from core.drives import _scale\n"
                          "def read(self):\n"
                          "    from core.SBI import recordings\n"
                          "    return (recordings._why, recordings.Peak._kept, f._x, clock._BELOW_ONE, self._own,\n"
                          "            core.SBI.pipeline._is_oom, torch._C, recordings.__name__)\n", ("core", "SBI"))
    assert seen == {"core.SBI.pipeline._is_oom", "core.Solvers.fused._x", "core.SBI.clock._BELOW_ONE",
                    "core.drives._scale", "core.SBI.recordings._why", "core.SBI.recordings.Peak._kept"}, seen
    missing = [name for name in _KEEP_TO_PUBLIC_NAMES if not (REPO / name).is_file()]
    strays = {}
    for name in _KEEP_TO_PUBLIC_NAMES:
        if name not in missing:
            path = REPO / name
            read = _private_reads(path.read_text(encoding="utf-8"), path.relative_to(REPO).parts[:-1])
            if read - _TODAY_S_TRAINING_HELPERS:
                strays[name] = sorted(read - _TODAY_S_TRAINING_HELPERS)
    assert (strays, missing) == ({}, []), (strays, missing)
