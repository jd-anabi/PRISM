"""An observation's recordings: what an experiment records of a model of one's own, simulated by the fused simulator, on
the card or on the processor, or by today's simulator.

An experiment (core/experiments.py) says what is recorded of a cell, its channels; under which drives, its conditions;
and in which recordings, each a condition (none, for a spontaneous recording) and a length. ``simulate_recordings``
simulates one observation of such a design for each row of a box's parameters: each recording on a record clock of its
own (core/SBI/clock.py), at its own length, driven by its own condition. It writes nothing.

THE ENGINE. ``engine`` names what simulates: "card", the fused simulator's kernel on the card (core/Solvers/fused.py),
one thread a recording, generated from the model and compiled at run time; "processor", the same kernel compiled for the
processor (core/Solvers/cpu_kernel.py); "auto", the default, the card's kernel on a CUDA device and the processor's copy
on any other; and "today", today's simulator (``pipeline.gen_obs``), which runs only when asked for by name: nothing
falls back to it. The kernels simulate in single precision alone, and their recordings are moved to the device asked
for. Each recording names the simulator that made it: ``fused.SIMULATOR_VERSION`` on either kernel, "today" on today's.

ONE RECORDING. Its frames are its length over the experiment's frame interval, both in seconds, rounded: a length that
is a whole number of frames often divides to just under that number (0.043 s over 1 ms is 42.99...). The fine step and
the settling are the configuration's own (``SimConfig.dt_nd_min`` and ``steady_idx``), computed from the experiment's
frame interval: the frame interval in the cell's time unit over the box's longest time scale, and TRANSIENT_ND_UNITS of
the cell's own time at that step. One row runs on the clock of one step (``clock.frame_clock``), as today's simulated
observation runs, so that it is that observation; more rows run on the clock of a step per row (``clock.rows_clock``),
each row at its own time scale, as the predictive check runs them. A driven recording is driven by its condition's
components, converted into the cell's units, at the model's entry points (core/drives.py), each entry point's sum
divided by its scale, so that a tone runs through the settling, its phase counted at the first kept frame, as today's
forced drive does. On today's simulator each recording is one simulation of every row through ``pipeline.gen_obs``, its
drive built at the clock's drive times (``drives.entry_drive``), a spontaneous one's a zero drive as wide as the model
reads one (``forcing.zero_force``). On a kernel the drive is evaluated in the kernel at every fine step from each
recording's packed components (``fused.pack_drive``), a tone's phase formed exactly, and a spontaneous recording
evaluates none.

THE CHANNELS. On today's simulator every variable is kept (``var_idx=None``, which the memory planner counts as one row
per variable), and the frames of all of them are taken. Each channel's expression is evaluated on those frames
(``compile_channel``), times its scale, plus its offset, by today's arithmetic (``helpers.rescale``), plus its
measurement noise, white and Gaussian, one draw per frame. Each of the three makes a new tensor, never writing into the
last: a channel of one variable is a view of the kept states, and one of a parameter a view of the parameters. On a
kernel each channel is computed in the kernel at every frame, times its row's scale plus its row's offset, taken from
the box as today's arithmetic takes them, plus its measurement noise, white and Gaussian, one draw per frame.

WHAT EACH RECORDING RETURNS: its condition's name (None for a spontaneous recording), its length and the frame interval,
in seconds; its channels, ``(rows, channels, frames)``, in their units, a channel's scale's, which a box holds in the
cell's units; its drive at the frames, ``(rows, entry points, frames)``, in each entry point's own unit, the unit the
experiment gives a component's amplitude in (newtons for a force, a length per time on the default scale): on today's
simulator evaluated from its condition at the frames' times, counted from the first; on a kernel the drive the kernel
read at each frame, each entry point's sum over its scale, times that scale and put back into the entry point's unit;
and the name of the simulator that made it.

ON A KERNEL, the recordings that share a count of frames share a clock and are simulated in one launch, each row's
recordings together, in the design's order; recordings of another length are launched apart, in the order the design
first names their length. Every launch of a call draws from counters no other launch of it uses: the global indices of
its recordings, ``(row0 + row) * recordings + slot`` (core/Solvers/fused.py), begin at or past the end of those the
call's earlier launches took, so that no two recordings of a call draw the same normals.

THE CALL'S MEMORY. Before anything is built, drawn or launched, a call on a kernel is counted whole against the budget
its kernel's own check reads on the kernel's device (``_CallPeak``, against ``pipeline.sim_memory_budget_elements``: on
the card the free memory reported, less its headroom; on the processor a fixed budget; either within the learned cap and
the memory limit, which are the card's, so that a cap the card learned or the operator's limit lowers a processor call's
budget too). The count is the most any launch holds while it runs and its recordings are cut from it, each recording
copied out of the launch's frame-major outputs while those are held and its drive put into its unit through double, and,
when the recordings are kept on that device, every recording once cut and every start; at its peak a call holds about
twice what its kernel's own check counts. Past the budget the call raises an out-of-memory error, naming the rows that
fit the whole call, which reaches the caller as it is, for it to simulate fewer rows: nothing splits a call. A launch is
held whole too, every row of it at once (``fused.simulate``). A ValueError from a launch, a refusal or a caller's
mistake, reaches the caller as it was raised, and so does an out-of-memory error from a launch, for the caller to
simulate fewer rows; any other failure of a launch, once the kernel was built and test-launched, stops the call with
``SimulationError``, naming the engine, the error chained.

THE ORDER OF RANDOM DRAWS. The starts, unless the caller gives them, recording by recording in the design's order, each
recording's for every row (``user_prior.drawn_inits``, from the numpy generator given, numpy's global one by default,
as training draws its starts), on either engine. On today's simulator each recording is simulated right after its
starts are drawn, from torch's global generator, as today, and its measurement noise is drawn after it, channel by
channel, from one generator of the call's own, seeded at ``noise_seed``, which the simulations never draw from. On a
kernel every start is drawn once the kernel is built and test-launched, which draws nothing; then the call's key, made
from ``seed`` (``fused.key_from_seed``), a fixed set, or without one drawn from torch's processor generator
(``fused.draw_key``). Each recording's dynamics draw from that key at counters of its own, the fine step and its global
index, and its measurement noise from the key ``noise_seed`` makes, at the frame and its global index, so that the
noise never moves the dynamics. On either engine a noise of 0 draws nothing, and a noise above 0 leaves the
simulations' draws as they would be without it. On a kernel every call's launches take their global indices from 0, so
two calls under one seed draw the same normals at the same places: a seeded set is one call, or parts under seeds of
their own. And on either engine ``noise_seed`` is 0 unless given, so every call left at it draws the same measurement
noise at the same places.

WHAT IS REFUSED, BEFORE ANYTHING IS SIMULATED. A condition on an entry point the model does not declare, and any
condition for a model that declares none, whose drive is the one channel per variable that chi mode fills: under the
experiment, naming the condition, the entry point and the model. A channel's expression that names anything but the
model's variables, intermediates and parameters (``compile_channel``'s refusal, under the experiment). A channel scaled
or offset by a parameter the box does not declare among its dimensional parameters: under the bounds, naming the channel
and the parameter. Units that cannot express a condition's setting, the frame interval or a constant a drive needs:
under the units. A settling of N_ND_MAX steps or more: under the experiment, naming the frame interval and the box's
longest time scale. And whatever the drive of a recording's condition would be refused for on this box (core/drives.py):
a box that declares t_offset or f_offset, which the forced mode applies to its drive and an experiment's drive never
reads, a scale the box gives neither way, or one that is not a finite number above 0 in some row. Each such drive is
built at a single time before the first recording is simulated, so that its refusal comes before anything is spent; a
design of spontaneous recordings alone builds none, and is refused for none of them.

AND ON A KERNEL, after those and before anything is spent or drawn: a recording whose fine steps reach
``fused.MAX_FINE_STEPS`` on either side of its first frame, under the experiment, whichever recording of the design it
is. Then the call is counted whole against the budget of the device its kernel runs on, an out-of-memory error past it
(THE CALL'S MEMORY). Then the kernel is built, from the call's own model, channels and step, and test-launched on two
rows, once for each launch the call will make, so that each launch's drive layout is built and run (``trial_launch``);
the card's by the card's one preparation (``card_kernel``), which the trainer's simulation call
(core/SBI/training_rows.py) and the set simulation call (core/SBI/set_simulation.py) share. The card's kernel that
cannot be built or test-launched (no CUDA device, a card whose free memory cannot be read, NVRTC refusing its source,
the driver refusing to load or launch it) sends the call to the processor's copy with ``fallback``, counted again
against the processor's budget, and the call logs one warning record saying why once the copy is built and
test-launched; without ``fallback`` the call is refused under the model, saying why. A card whose free memory cannot
be read is taken as one that cannot run its kernel, so that a small job runs on the processor's copy rather than on the
card against the small budget the planner keeps for a card it cannot read.
But an out-of-memory error in reading the card's free memory, or in building or test-launching its kernel, says that
the card is short of memory, not that it cannot run the kernel: it is raised as it is, with ``fallback`` or without it,
as a launch's is (a reading fails just so on a card refusing service). The processor's copy
that cannot be built or test-launched (Zig's C compiler missing, or refusing its source) is refused under the model,
saying why, and naming the card's failure too when it came after one. A constant the printer refuses is refused as the
printer refuses it, on either target: under the model, or under the experiment in a recorded channel.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import torch

from core import config, drives, experiments, forcing
from core.Helpers import helpers, units
from core.Models import user_model
from core.refusals import Refusal
from core.SBI import clock, pipeline
from core.SBI.Priors.user_prior import drawn_inits
from core.Simulator.simulator import SimulationError
from core.Solvers import cpu_kernel, fused

log = logging.getLogger(__name__)

#: The engines ``simulate_recordings`` takes, its default first.
ENGINES = ("auto", "card", "processor", "today")
#: The simulator a recording of today's simulator names.
TODAY = "today"

# What building or test-launching a kernel raises when it cannot be done: NVRTC's error and the processor compiler's
# (both RuntimeErrors), the driver's and torch's, an out-of-memory error among them, and a library that cannot be
# loaded. A refusal, a ValueError, is none of them: what the printer refuses is refused on either target.
_FAILURES = (RuntimeError, OSError)
# The clock a kernel is test-launched on: one settling step and two frames one fine step apart.
_TEST_CLOCK = clock.FrameClock(stride=1, step=1e-3, t_scale=1.0, n_transient=1, transient_step=1e-3, n_points=2,
                               dt_exp=1e-3, chunk_len=config.CHUNK_LEN)


@dataclass(frozen=True)
class SimulatedRecording:
    """One simulated recording of an observation: the name of its ``condition``, None for a spontaneous one; its
    ``length`` and the ``frame_interval``, in seconds; its ``channels``, ``(rows, channels, frames)``, in their units;
    its ``drive`` at the frames, ``(rows, entry points, frames)``, in each entry point's unit; and the ``simulator``
    that made it, ``fused.SIMULATOR_VERSION`` on either kernel and ``TODAY`` on today's simulator."""
    condition: str | None
    length: float
    frame_interval: float
    channels: torch.Tensor
    drive: torch.Tensor
    simulator: str


def simulate_recordings(spec, experiment, nd, nd_idx, rescale, rescale_idx, *, recordings=None, inits=None, rng=None,
                        noise_seed=0, tokens, t_scale_hi, device="cpu", dtype=torch.float32, engine: str = "auto",
                        fallback: bool = True, seed: int | None = None) -> list[SimulatedRecording]:
    """One observation of ``experiment``'s design for each row of the parameters, simulated for the model of one's own
    ``spec`` (its registry entry): a ``SimulatedRecording`` for each recording, in the design's order.

    ``nd`` is ``(rows, n_nd)``, the box's non-dimensional parameters, the model's own in its order (as the simulator
    binds them, by position), named by ``nd_idx``; ``rescale`` is ``(rows, n_rescale)``, its dimensional parameters,
    named by ``rescale_idx``, the box's own index (a temperature in place of the force scale stays a temperature), each
    in the cell's units. ``recordings``, when given, stands in for the experiment's own, each naming one of its
    conditions or None, its length a whole number of frames. ``inits``, ``(rows, n_vars)``, are the starts of every
    recording; without them each recording draws its own from ``rng``, a numpy generator (numpy's global one when
    None). ``noise_seed`` seeds the measurement noise. ``tokens`` are the units file's, and ``t_scale_hi`` is the box's
    longest time scale, in the cell's time unit. The recordings are returned on ``device``, in ``dtype``.

    ``engine`` is one of ``ENGINES``, as the module says: "auto" (the card's kernel on a CUDA device, the processor's
    copy on any other), "card", "processor" or "today". On a kernel ``fallback`` lets a call whose card's kernel cannot
    be built or test-launched run on the processor's copy, and ``seed`` makes the dynamics' key, a fixed set
    (``fused.key_from_seed``); without it the key is drawn from torch's processor generator.

    What fixes a set, and what a call returns. On a kernel ``seed`` fixes a set of recordings only with its starts
    fixed too (``inits``, or a seeded ``rng``) and its ``noise_seed``, which is 0 unless given, so that every call left
    at it draws the same measurement noise at the same places. Every call's launches take their recordings' global
    indices from 0, so two calls under one seed draw the same normals at the same places: a seeded set is simulated in
    one call, or in parts under seeds of their own. A call returns the recordings alone, no final state
    (``fused.simulate``'s ``Result.final`` holds a kernel's). On the processor the memory budget is a fixed 4 GiB,
    within the learned cap and the memory limit, which are the card's: a cap the card learned, or the operator's
    limit, lowers a processor call's budget too.

    Everything the model, the box or the units cannot take is refused before anything is simulated, and on a kernel a
    recording past the fine-step guard and a kernel that cannot be built or test-launched, as the module says. A
    ValueError, a caller's mistake rather than a refusal, for a ``spec`` that is not a model of one's own, an engine
    none of ``ENGINES``, a ``dtype`` other than single precision on a kernel, a ``seed`` on today's simulator,
    parameters or starts of the wrong shape, or a recording that names no condition of the experiment or holds no whole
    number of frames. On a kernel, a call whose whole peak, counted before anything is built or drawn, passes the
    memory budget raises an out-of-memory error naming the rows that fit, as the module says, and is never split; an
    out-of-memory error in the card's test launch or in a launch, and a ValueError from a launch, reach the caller as
    they were raised, and any other failure of a launch raises ``SimulationError``."""
    compiled = getattr(spec, "compiled", None)
    if not getattr(spec, "is_user_model", False) or compiled is None:
        raise ValueError(f"The recordings of an experiment are simulated for a model of one's own, compiled from its "
                         f"model file; {getattr(spec, 'name', spec)!r} is not one.")
    model, device = spec.name, torch.device(device)
    _check_engine(engine, dtype, seed)
    design = experiment.recordings if recordings is None else tuple(recordings)

    # What the model, the box and the units cannot take, in that order, before any tensor is built.
    refuse_conditions(compiled, model, experiment.conditions)
    channel_fns = [user_model.compile_channel(compiled, channel.name, channel.expr) for channel in experiment.channels]
    refuse_channel_parameters(experiment.channels, rescale_idx)
    s_to_cell = units.to_cell(1.0, "s", tokens)
    entries = {entry.name: entry for entry in compiled.entry_points}
    physical = {condition.name: drives.condition_components(condition) for condition in experiment.conditions}
    in_cell = {name: [drives.component_in_cell_units(one, entries[one.entry], tokens) for one in components]
               for name, components in physical.items()}
    constants = drives.constants_in_cell_units(compiled, tokens) if in_cell else {}

    # The frame interval in the cell's time unit, as the configuration converts its own (DT_EXP_S times the units'
    # seconds), so that the default experiment's clock is the configuration's to the bit.
    dt_exp = experiment.frame_interval * s_to_cell
    dt_nd_min, steady_idx = settling(dt_exp, t_scale_hi, experiment.frame_interval, units.cell_unit("s", tokens))
    counts = [frame_count(recording, experiment.frame_interval, physical) for recording in design]

    nd = nd.to(dtype=dtype, device=device)
    rescale = rescale.to(dtype=dtype, device=device)
    rows = row_count(nd, rescale, inits, compiled)
    if inits is not None:
        inits = inits.to(dtype=dtype, device=device)
    t_scales = rescale[:, rescale_idx["t_scale"]]

    # Each condition a recording drives, built once at a single time: whatever its drive would be refused for on this
    # box is refused here, before the first recording is simulated rather than when its own recording comes.
    at_one_time = torch.zeros(1, dtype=dtype, device=device)
    for name in dict.fromkeys(recording.condition for recording in design if recording.condition is not None):
        drives.entry_drive(compiled, in_cell[name], nd, nd_idx, rescale, rescale_idx, constants, at_one_time,
                           tokens=tokens)

    clocks = {n_frames: _clock(dt_exp, t_scales, n_frames, dt_nd_min, steady_idx) for n_frames in dict.fromkeys(counts)}
    draws = np.random if rng is None else rng
    if engine == TODAY:
        noise = _noise_generator(noise_seed, device)
        simulated = []
        for recording, n_frames in zip(design, counts):
            starts = drawn_inits(spec, rows, draws, dtype=dtype, device=device) if inits is None else inits
            clk = clocks[n_frames]
            if recording.condition is None:
                force = forcing.zero_force(rows, compiled.n_drive_channels, clk.n_fine, dtype, device)
            else:
                force = drives.entry_drive(compiled, in_cell[recording.condition], nd, nd_idx, rescale, rescale_idx,
                                           constants, clk.drive_times(dtype, device), tokens=tokens)
            trajectory = pipeline.gen_obs(model=model, params=nd, t=clk.grid(dtype, device), inits=starts, force=force,
                                          n_segs=clk.n_segments, steady_idx=clk.n_transient,
                                          state_dep_drift=spec.state_dep_drift, batch_size=rows, var_idx=None,
                                          dtype=dtype, device=device, clock=clk)
            del force
            # gen_obs returns (variables, rows, points past the settling); the channels read (rows, variables, frames).
            # The frames are copied, so that the points between them are let go before the channels are made.
            states = clk.frames(trajectory).permute(1, 0, 2).contiguous()
            del trajectory
            channels = torch.stack([_channel(fn, channel, states, nd, rescale, rescale_idx, noise)
                                    for fn, channel in zip(channel_fns, experiment.channels)], dim=1)
            # The channels are new tensors (helpers.rescale, torch.stack), so the kept states are let go now, rather
            # than held through the next recording's simulation.
            del states
            drive = drive_at_frames(compiled, physical.get(recording.condition, ()), rows, n_frames,
                                    experiment.frame_interval, dtype, device)
            simulated.append(SimulatedRecording(recording.condition, recording.length, experiment.frame_interval,
                                                channels, drive, TODAY))
        return simulated

    # On a kernel: every recording within the fine-step guard, then the whole call counted against the memory budget,
    # and the kernel built and test-launched for each launch, before anything is spent or drawn. A launch for each count
    # of frames, its recordings in the design's order.
    for clk in clocks.values():
        fused.refuse_past_the_guard(clk)
    launches: dict[int, list[int]] = {}
    for slot, n_frames in enumerate(counts):
        launches.setdefault(n_frames, []).append(slot)
    conditions = {n_frames: [None if design[slot].condition is None else in_cell[design[slot].condition]
                             for slot in slots] for n_frames, slots in launches.items()}
    recorded = [(channel.name, channel.expr) for channel in experiment.channels]
    noise = torch.tensor([float(channel.noise) for channel in experiment.channels], dtype=torch.float32)
    peak = _CallPeak(rows, tuple((n_frames, len(slots), _most_components(compiled, conditions[n_frames]))
                                 for n_frames, slots in launches.items()),
                     len(design), len(recorded), len(compiled.entry_points), len(compiled.var_names), device)
    run, kernel = _ready(engine, fallback, compiled, model, recorded, list(conditions.values()), nd[:1], noise, device,
                         peak)

    starts = [drawn_inits(spec, rows, draws, dtype=dtype, device=device) if inits is None else inits
              for _recording in design]
    key = fused.draw_key() if seed is None else fused.key_from_seed(seed)
    noise_key = fused.key_from_seed(noise_seed)
    channel_scale, channel_offset = channel_columns(experiment.channels, rescale, rescale_idx)
    simulated: list = [None] * len(design)
    taken = 0                                      # the global indices the call's earlier launches took, from 0
    for n_frames, slots in launches.items():
        per_row = len(slots)
        row0 = -(-taken // per_row)                # the first row whose recordings' indices are none of those
        taken = (row0 + rows) * per_row
        clk, driven = clocks[n_frames], _driven(compiled, conditions[n_frames])
        scales = entry_scales(compiled, driven, nd, nd_idx, rescale, rescale_idx, constants)
        pack = fused.pack_drive(compiled, conditions[n_frames], scales, clk, rows, per_row) if driven else None
        result = _launched(run, kernel, n_frames, params=nd,
                           inits=torch.stack([starts[slot] for slot in slots], dim=1).reshape(rows * per_row, -1),
                           clk=clk, recordings_per_row=per_row, drive=pack, channel_scale=channel_scale,
                           channel_offset=channel_offset, measurement_noise=noise, key=key, noise_key=noise_key,
                           row0=row0)
        into_units = into_entry_units(compiled, driven, scales, tokens).to(result.drive.device).unsqueeze(-1)
        for j, slot in enumerate(slots):
            recording = design[slot]
            # The recordings of slot j are every per_row-th of the launch's, from the j-th.
            channels = result.channels[j::per_row].to(device=device).contiguous()
            drive = (result.drive[j::per_row].double() * into_units).to(device=device, dtype=dtype)
            simulated[slot] = SimulatedRecording(recording.condition, recording.length, experiment.frame_interval,
                                                 channels, drive, fused.SIMULATOR_VERSION)
        del result
    return simulated


def _check_engine(engine: str, dtype: torch.dtype, seed) -> None:
    """A ValueError, a caller's mistake, for an engine none of ``ENGINES``; for a ``dtype`` other than single precision
    on a kernel, which simulates in single precision alone; and for a ``seed`` on today's simulator, which draws its
    noise from torch's global generators and has no key for a seed to make."""
    if engine not in ENGINES:
        raise ValueError(f"The engine is one of {', '.join(repr(name) for name in ENGINES)}; got {engine!r}.")
    if engine == TODAY:
        if seed is not None:
            raise ValueError("Today's simulator draws its noise from torch's global generators and takes no seed: seed "
                             "those generators to fix its recordings (core.rng.seeded).")
    elif dtype != torch.float32:
        raise ValueError(f"The fused simulator's kernels simulate in single precision alone, so they take dtype "
                         f"torch.float32; got {dtype}. Today's simulator, engine 'today', simulates in {dtype}.")


def refuse_conditions(compiled, model: str, conditions) -> None:
    """Refuse under the experiment a condition with a component on an entry point the model does not declare, and any
    condition for a model that declares none: such a model's drive is one channel per variable, added after that
    variable's drift, which chi mode fills, and a condition must never reach it. The sentence names the condition, the
    entry point and the model."""
    names = compiled.entry_names
    for condition in conditions:
        for component in condition.components:
            if not names:
                raise Refusal(f"The condition '{condition.name}' drives the entry point '{component.entry_point}', but "
                              f"the model '{model}' declares no entry point, so it takes no condition: its drive is "
                              f"one channel per variable ({', '.join(compiled.var_names)}), added after that "
                              f"variable's drift, which chi mode fills.", field="experiment")
            if component.entry_point not in names:
                declared = ", ".join(f"'{name}'" for name in names)
                raise Refusal(f"The condition '{condition.name}' drives the entry point '{component.entry_point}', "
                              f"which the model '{model}' does not declare: its entry points are {declared}.",
                              field="experiment")


def refuse_channel_parameters(channels, rescale_idx: dict) -> None:
    """Refuse under the bounds a channel whose scale, or whose offset given as a name, is no parameter the box declares
    among its dimensional parameters: the channel would have no value to be multiplied by or shifted by. The sentence
    names the channel and the parameter."""
    declared = ", ".join(f"'{name}'" for name in rescale_idx) or "no dimensional parameter"
    for channel in channels:
        for role, name in (("scaled by", channel.scale), ("offset by", channel.offset)):
            if isinstance(name, str) and name not in rescale_idx:
                raise Refusal(f"The channel '{channel.name}' is {role} '{name}', which the bounds file must declare "
                              f"among its dimensional parameters; it declares {declared}.", field="bounds")


def settling(dt_exp: float, t_scale_hi: float, frame_interval: float, time_unit: str) -> tuple[float, int]:
    """The fine step and the settling's steps, as ``SimConfig.dt_nd_min`` and ``SimConfig.steady_idx`` compute them: the
    frame interval ``dt_exp``, in the cell's ``time_unit``, over the box's longest time scale, and TRANSIENT_ND_UNITS of
    the cell's own time at that step. A settling of N_ND_MAX steps or more, which leaves a simulation no step to record
    with, is refused under the experiment, naming the frame interval and the time scale."""
    dt_nd_min = dt_exp / float(t_scale_hi)
    steady_idx = int(config.TRANSIENT_ND_UNITS / dt_nd_min)
    if steady_idx >= config.N_ND_MAX:
        raise Refusal(f"At a frame interval of {frame_interval:g} s and the box's longest time scale, {t_scale_hi:g} "
                      f"{time_unit}, each recording would settle for {steady_idx:,} fine steps before its first frame "
                      f"({config.TRANSIENT_ND_UNITS:g} of the cell's own time units, at the step the frame interval "
                      f"gives at that time scale), and a simulation takes fewer than {config.N_ND_MAX:,}. Lengthen the "
                      f"frame interval, or shorten the box's longest time scale.", field="experiment")
    return dt_nd_min, steady_idx


def frame_count(recording, frame_interval: float, conditions: dict) -> int:
    """The frames of ``recording``: its length over the frame interval, rounded. A ValueError for a recording that names
    no condition of ``conditions``, or whose length is not a whole number of frames, at least
    ``experiments.FEWEST_FRAMES``, by the reader's own rule: a length between two frames would be cut short unseen."""
    if recording.condition is not None and recording.condition not in conditions:
        raise ValueError(f"A recording names the condition {recording.condition!r}, which the experiment does not "
                         f"hold; its conditions are {list(conditions)}.")
    frames = recording.length / frame_interval
    count = round(frames) if math.isfinite(frames) else 0
    if count < experiments.FEWEST_FRAMES or abs(frames - count) > experiments.FRAME_TOLERANCE * frames:
        raise ValueError(f"A recording of {recording.length!r} s does not hold a whole number of frames of "
                         f"{frame_interval!r} s, at least {experiments.FEWEST_FRAMES}: it holds {frames:.12g}.")
    return count


def row_count(nd, rescale, inits, compiled) -> int:
    """The number of rows the parameters give, once ``nd`` and ``rescale`` give one count of them, ``nd`` the model's
    parameters, and ``inits``, when given, one start of every variable for each. A ValueError otherwise."""
    rows = rescale.shape[0] if rescale.dim() == 2 else 0
    if rows < 1 or nd.dim() != 2 or nd.shape[0] != rows:
        raise ValueError(f"The parameters are (rows, n_nd) and (rows, n_rescale), one row for each observation; got "
                         f"{tuple(nd.shape)} and {tuple(rescale.shape)}.")
    if nd.shape[1] != len(compiled.param_names):
        raise ValueError(f"The non-dimensional parameters are the model's own, {len(compiled.param_names)} of them, "
                         f"{compiled.param_names}, in its order; got {nd.shape[1]}.")
    if inits is not None and tuple(inits.shape) != (rows, len(compiled.var_names)):
        raise ValueError(f"The starts are (rows, variables), ({rows}, {len(compiled.var_names)}), one start of "
                         f"{compiled.var_names} for each row; got {tuple(inits.shape)}.")
    return rows


def _clock(dt_exp: float, t_scales: torch.Tensor, n_frames: int, dt_nd_min: float,
           steady_idx: int) -> clock.FrameClock:
    """The record clock of a recording of ``n_frames`` frames: of one step for one row (``clock.frame_clock``), as
    today's simulated observation runs, and of a step per row for more (``clock.rows_clock``), each row at its own time
    scale, ``t_scales``."""
    if t_scales.shape[0] == 1:
        return clock.frame_clock(dt_exp, float(t_scales[0]), n_frames, dt_nd_min, steady_idx, config.CHUNK_LEN)
    return clock.rows_clock(dt_exp, t_scales.double().cpu(), n_frames, dt_nd_min, steady_idx, config.CHUNK_LEN)


def _noise_generator(seed: int, device: torch.device) -> torch.Generator:
    """The measurement noise's own generator on today's simulator, on ``device``, seeded at ``seed``. The simulations
    draw from torch's global one, which the noise therefore never moves."""
    return torch.Generator(device=device).manual_seed(int(seed))


def _column(rescale: torch.Tensor, rescale_idx: dict, name: str) -> torch.Tensor:
    """The box's dimensional parameter ``name`` as a column, ``(rows, 1)``, its row's value at every frame."""
    return rescale[:, rescale_idx[name]].unsqueeze(1)


def _channel(fn, channel, states, params, rescale, rescale_idx, noise) -> torch.Tensor:
    """One channel's frames on today's simulator, ``(rows, frames)``: its expression over the kept ``states`` and the
    parameters, times its scale (1 when it has none), plus its offset (a number, or a column of the box), by
    ``helpers.rescale``, today's arithmetic, plus its measurement noise, drawn from ``noise`` only when the noise is
    above 0. Each step makes a new tensor, so that neither the states nor the parameters, of which the expression's
    value may be a view, are written into."""
    value = fn(states, params)
    scale = 1.0 if channel.scale is None else _column(rescale, rescale_idx, channel.scale)
    offset = _column(rescale, rescale_idx, channel.offset) if isinstance(channel.offset, str) else channel.offset
    value = helpers.rescale(value, scale, offset)
    if channel.noise > 0:
        value = value + channel.noise * torch.randn(value.shape, generator=noise, dtype=value.dtype,
                                                    device=value.device)
    return value


def drive_at_frames(compiled, components, rows: int, n_frames: int, frame_interval: float, dtype,
                    device) -> torch.Tensor:
    """A recording's drive at its frames on today's simulator, ``(rows, entry points, frames)``: at each entry point the
    sum of its ``components``, in their order, each evaluated in the experiment's physical units (``drives.carrier``)
    at the frames' times in seconds, counted from the first frame, so in the unit the experiment gives the entry
    point's amplitudes in. An entry point no component drives, and every entry point of a spontaneous recording, reads
    0."""
    drive = torch.zeros((rows, len(compiled.entry_points), n_frames), dtype=dtype, device=device)
    if not components:
        return drive
    times = (torch.arange(n_frames, dtype=torch.float64) * frame_interval).to(dtype=dtype, device=device)
    for k, entry in enumerate(compiled.entry_points):
        mine = [component for component in components if component.entry == entry.name]
        if not mine:
            continue
        total = drives.carrier(mine[0].kind, mine[0].settings, times, mine[0].sign)
        for component in mine[1:]:
            total = total + drives.carrier(component.kind, component.settings, times, component.sign)
        drive[:, k, :] = total
    return drive


# ── on a kernel ───────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class _CallPeak:
    """What a call on a kernel holds at its peak, counted before anything is built, drawn or launched: ``rows`` rows of
    the design's ``recordings`` recordings, simulated in ``launches``, each (its frames, its recordings a row, the most
    components one of them has at an entry point, the places ``fused.pack_drive`` packs its drive in), on a kernel of
    ``channels`` channels, ``entries`` entry points and ``n_vars`` variables, the recordings put on ``device``."""
    rows: int
    launches: tuple[tuple[int, int, int], ...]
    recordings: int
    channels: int
    entries: int
    n_vars: int
    device: torch.device

    def per_row(self, on: torch.device) -> int:
        """The elements a row of the call holds at the call's peak on ``on``, the device its kernel runs on: the most
        any of its launches holds while it runs and its recordings are cut from it (``fused.peak_elements``: its
        outputs, its starts and final states and its packed drive; and, while one of its slots is cut, that slot's
        channels copied and its drive held twice in double, the copy and its product by the units), and, when the
        recordings are kept on that device, every launch's recordings once cut and every recording's start, drawn
        before the first launch. Left out: the parameters, the scales and the steps, a few numbers a row, as
        ``fused.peak_elements`` leaves them out; and a packed drive's making, in double on the processor, with the pack
        of the launch before still held, which outruns what the count holds to spare only in recordings of a few
        frames driven by several components."""
        largest = max(fused.peak_elements(1, per_row, self.channels, self.entries, frames, self.n_vars,
                                          components=components) + frames * (self.channels + 4 * self.entries)
                      for frames, per_row, components in self.launches)
        if on.type != self.device.type:
            return largest
        kept = sum(per_row * (self.channels + self.entries) * frames for frames, per_row, _ in self.launches)
        return largest + kept + self.recordings * self.n_vars

    def refuse_past_the_budget(self, on: torch.device, card_failure: BaseException | None = None) -> None:
        """Nothing when the call's peak (``per_row``) is within the budget its kernel's own check reads on ``on``
        (``pipeline.sim_memory_budget_elements``, as ``fused.simulate`` reads it). Past it, ``torch.OutOfMemoryError``,
        which ``pipeline._is_oom`` recognises, naming the rows asked for and the rows that fit the whole call, and the
        card's failure, ``card_failure``, when it sends the call to the processor's copy; before anything is built,
        drawn or allocated, and with nothing noted in the learned cap, since no allocation failed."""
        per_row = self.per_row(on)
        budget = pipeline.sim_memory_budget_elements(on, torch.float32)
        held = per_row * self.rows
        if held <= budget:
            return
        fit = max(0, min(self.rows, budget // per_row))
        n = len(self.launches)
        where, reading = (("on the card", "the free memory reported, less its headroom") if on.type == "cuda"
                          else ("in the processor's memory", "the processor's fixed budget"))
        fallen = ("" if card_failure is None else f" The card's simulation kernel could not be built and test-launched "
                  f"({_why(card_failure)}), so the call would run on the processor's copy.")
        raise torch.OutOfMemoryError(
            f"Out of memory: a call of {self.rows:,} rows of {self.recordings} recordings, in {n} "
            f"launch{'' if n == 1 else 'es'}, would hold {held:,} elements {where} at its peak "
            f"({held * 4 / 2 ** 30:.2f} GiB: a launch's outputs while its recordings are cut from them"
            f"{', and every recording once cut' if on.type == self.device.type else ''}), past its memory budget of "
            f"{budget:,} elements ({reading}, within the learned cap and the memory limit), which holds {fit:,} "
            f"rows of them.{fallen} Simulate the rows in calls of at most that many; a seeded set split so takes a "
            f"seed for each call, since two calls under one seed draw the same normals at the same places.")


def _most_components(compiled, slots: list) -> int:
    """The places at each entry point ``fused.pack_drive`` packs a launch's drive in: the most components one recording
    of ``slots`` (each a list of components, or None for a spontaneous recording) has at one entry point; 0 for a launch
    of spontaneous recordings, which packs none."""
    return max((sum(component.entry == name for component in slot) for slot in slots if slot
                for name in compiled.entry_names), default=0)


class _CardCannotRun(Refusal):
    """The refusal under the model of a card that cannot build or test-launch its kernel (``card_kernel``), the card's
    failure its cause: what the recordings call's fallback takes, and nothing else."""


def card_kernel(compiled, model: str, channels: list[tuple[str, str]], noise: torch.Tensor, device, *,
                conditions=((None,),), params: torch.Tensor | None = None,
                peak: _CallPeak | None = None, mixed: bool = False) -> fused.Kernel:
    """The card's kernel of ``compiled`` recording ``channels``, on the step today's simulator takes for the model,
    built on ``device``'s card (torch's current one for a device that is not a card), its entry today's or with
    ``mixed`` the mixed-clock one (``fused.build``), and test-launched (``trial_launch``) for each of ``conditions``,
    each launch's slots' conditions (one launch of a spontaneous recording by default), at ``params``, a row of the
    model's parameters (ones by default), with the measurement ``noise``: the card's one preparation, which the
    recordings call, the trainer's simulation call (core/SBI/training_rows.py) and the set simulation call
    (core/SBI/set_simulation.py) share. The card's free memory is read first: a card whose reading fails cannot run its
    kernel, rather than run against the small budget the planner keeps for a card it cannot read. Then ``peak``, when
    given, is counted against the card's budget, and past it an out-of-memory error is raised as it is
    (``_CallPeak.refuse_past_the_budget``).

    A card that cannot run its kernel (no CUDA device, a free memory that cannot be read, NVRTC refusing the source,
    the driver refusing to load or launch it) is refused under the model, saying why, the card's failure the refusal's
    cause. An out-of-memory error in reading the card's free memory, in building the kernel or in test-launching it
    says that the card is short of memory, not that it cannot run the kernel: it is raised as it is, for the caller to
    simulate fewer rows (a reading fails just so on a card refusing service)."""
    device = torch.device(device)
    failed = None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device is available here")
        with torch.cuda.device(device if device.type == "cuda" else None):
            card = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.mem_get_info(card)
    except _FAILURES as err:
        if pipeline._is_oom(err):
            raise
        failed = err
    else:
        # Out of the try: an out-of-memory error is a RuntimeError, and a call past the card's budget is no failure of
        # the card's kernel.
        if peak is not None:
            peak.refuse_past_the_budget(card)
        try:
            with torch.cuda.device(card):
                kernel = fused.build(compiled, channels, corrected=not compiled.self_dependent_noise, mixed=mixed)
            trial_launch(fused.simulate_mixed if mixed else fused.simulate, kernel, compiled, conditions,
                         torch.ones((1, len(compiled.param_names))) if params is None else params, noise)
            return kernel
        except _FAILURES as err:
            if pipeline._is_oom(err):
                # A card short of memory is no card that cannot run its kernel: raised as it is, for the caller to
                # simulate fewer rows, as a launch's out-of-memory error is.
                raise
            failed = err
    raise _CardCannotRun(f"The card's simulation kernel for the model '{model}' could not be built and test-launched, "
                         f"so nothing was simulated: {_why(failed)}", field="model") from failed


def _ready(engine: str, fallback: bool, compiled, model: str, channels: list[tuple[str, str]], conditions: list,
           params: torch.Tensor, noise: torch.Tensor, device: torch.device, peak: _CallPeak):
    """The function that simulates the call, ``fused.simulate`` for the card's kernel or ``cpu_kernel.simulate`` for
    the processor's copy, and its kernel, built from ``compiled`` recording ``channels`` on the step the model takes,
    and test-launched for each of the call's launches (``conditions``, each launch's slots' conditions;
    ``trial_launch``), before anything is spent. The card's kernel for "card", and for "auto" on a CUDA device, prepared
    by ``card_kernel`` on that device or on torch's current one; the processor's copy otherwise, and when the card's
    cannot be built or test-launched, or the card's free memory cannot be read, and ``fallback`` allows, with one
    warning record saying why, logged once the copy is built and test-launched. Before either kernel is built, the
    whole call, ``peak``, is counted against the budget of the device that kernel runs on, and past it an out-of-memory
    error is raised as it is (``_CallPeak.refuse_past_the_budget``), which no fallback takes; so is an out-of-memory
    error in reading the card's free memory, or in building or test-launching the card's kernel. Refused under the
    model, saying why, when the kernel the call runs on cannot be built or test-launched, naming the card's failure too
    when the processor's copy was the fallback."""
    failed_on_the_card = None
    if engine == "card" or (engine == "auto" and device.type == "cuda"):
        try:
            return fused.simulate, card_kernel(compiled, model, channels, noise, device, conditions=conditions,
                                               params=params, peak=peak)
        except _CardCannotRun as refused:
            if not fallback:
                raise
            failed_on_the_card = refused.__cause__
    corrected = not compiled.self_dependent_noise           # the step today's simulator takes, as the kernel's
    peak.refuse_past_the_budget(torch.device("cpu"), failed_on_the_card)
    try:
        kernel = cpu_kernel.build(compiled, channels, corrected=corrected)
        trial_launch(cpu_kernel.simulate, kernel, compiled, conditions, params, noise)
    except _FAILURES as err:
        if failed_on_the_card is None:
            raise Refusal(f"The processor's copy of the simulation kernel for the model '{model}' could not be built "
                          f"and test-launched, so nothing was simulated: {_why(err)}", field="model") from err
        raise Refusal(f"The card's simulation kernel for the model '{model}' could not be built and test-launched "
                      f"({_why(failed_on_the_card)}), nor could the processor's copy of it ({_why(err)}), so nothing "
                      f"was simulated.", field="model") from err
    if failed_on_the_card is not None:
        # Only now, the copy built and test-launched, is it so: a copy that failed too leaves the refusal alone.
        log.warning(f"The card's simulation kernel for the model '{model}' could not be built and test-launched "
                    f"({_why(failed_on_the_card)}); its recordings are simulated on the processor's copy of the "
                    f"kernel instead.")
    return cpu_kernel.simulate, kernel


def _why(err: BaseException) -> str:
    """What ``err`` says, or its kind when it says nothing."""
    return str(err) or type(err).__name__


def trial_launch(run, kernel, compiled, conditions: list, params: torch.Tensor, noise: torch.Tensor) -> None:
    """``kernel`` launched by ``run`` (``fused.simulate`` or ``cpu_kernel.simulate``, or ``fused.simulate_mixed`` for a
    kernel of the mixed-clock entry) on two rows at ``params``, the call's first row, once for each of the call's
    launches, ``conditions`` holding each launch's slots' conditions, so that each launch's drive layout is built and
    run: on ``_TEST_CLOCK`` (the mixed-clock entry on that clock for each of its recordings, a row each), from starts of
    0, every channel at a scale of 1 and an offset of 0 with the call's measurement ``noise``, and each entry point at a
    scale of 1, under keys of 0. A kernel that cannot be loaded, a layout that cannot be compiled, or a launch that
    fails, fails here, before anything is spent; on the card the launches are waited for, so that a fault in one is
    raised here too. It draws from no generator, and its outputs are let go. Named a trial, not a test, so that a test
    module that imports it by name never has pytest collect it as a test of its own."""
    rows, n_channels = 2, int(noise.shape[0])
    for slots in conditions:
        per_row = len(slots)
        pack = None
        if any(slot is not None for slot in slots):
            pack = fused.pack_drive(compiled, list(slots), torch.ones((rows, len(compiled.entry_points))), _TEST_CLOCK,
                                    rows, per_row)
        inits = torch.zeros((rows * per_row, len(compiled.var_names)))
        if getattr(kernel, "mixed", False):
            count = rows * per_row
            run(kernel, params=params.expand(count, -1), inits=inits, clk=_mixed_test_clock(count), drive=pack,
                channel_scale=torch.ones((count, n_channels)), channel_offset=torch.zeros((count, n_channels)),
                measurement_noise=noise, key=(0, 0), noise_key=(0, 0))
            continue
        run(kernel, params=params.expand(rows, -1), inits=inits, clk=_TEST_CLOCK, recordings_per_row=per_row,
            drive=pack, channel_scale=torch.ones((rows, n_channels)), channel_offset=torch.zeros((rows, n_channels)),
            measurement_noise=noise, key=(0, 0), noise_key=(0, 0))
    if kernel.device.type == "cuda":
        torch.cuda.synchronize(kernel.device)


def _mixed_test_clock(count: int) -> fused.MixedClock:
    """``_TEST_CLOCK`` for each of ``count`` recordings of the mixed-clock entry."""
    return fused.MixedClock(strides=torch.full((count,), _TEST_CLOCK.stride, dtype=torch.int64),
                            frames=torch.full((count,), _TEST_CLOCK.n_points, dtype=torch.int64),
                            step=torch.full((count,), float(_TEST_CLOCK.step), dtype=torch.float64),
                            t_scale=torch.full((count,), float(_TEST_CLOCK.t_scale), dtype=torch.float64),
                            n_transient=_TEST_CLOCK.n_transient, transient_step=_TEST_CLOCK.transient_step,
                            dt_exp=_TEST_CLOCK.dt_exp)


def _launched(run, kernel, n_frames: int, **call) -> fused.Result:
    """One launch of the call, ``run(kernel, **call)``, ``run`` the kernel's simulate, waited for on the card. Once the
    kernel was built and test-launched, a failure stops the call with ``SimulationError``, naming the engine, the error
    chained; but an out-of-memory error (``pipeline._is_oom``) is raised as it is, for the caller to simulate fewer
    rows, and so is a ValueError, a refusal or a caller's mistake that the kernel's checks find before anything is
    launched, which no launch failed on."""
    try:
        result = run(kernel, **call)
        if kernel.device.type == "cuda":
            torch.cuda.synchronize(kernel.device)
        return result
    except ValueError:                             # a refusal (Refusal is one) or a caller's mistake, as it was raised
        raise
    except Exception as err:
        if pipeline._is_oom(err):
            raise
        engine = (f"the card's simulation kernel ({kernel.device})" if kernel.device.type == "cuda"
                  else "the processor's copy of the simulation kernel")
        raise SimulationError(f"The recordings of {n_frames:,} frames failed on {engine}, which had been built and "
                              f"test-launched: {type(err).__name__}: {err}") from err


def channel_columns(channels, rescale: torch.Tensor, rescale_idx: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Each channel's scale and offset for each row, ``(rows, channels)`` each, in the box's dtype, as today's
    arithmetic takes them (``_channel``): the box's column of the scale's name, or 1 for a channel without one; the
    box's column of the offset's name, or the number it is."""
    rows = rescale.shape[0]
    scale = [rescale.new_ones(rows) if channel.scale is None else rescale[:, rescale_idx[channel.scale]]
             for channel in channels]
    offset = [rescale[:, rescale_idx[channel.offset]] if isinstance(channel.offset, str)
              else rescale.new_full((rows,), float(channel.offset)) for channel in channels]
    return torch.stack(scale, dim=1), torch.stack(offset, dim=1)


def _driven(compiled, conditions: list) -> list[int]:
    """The places, in declared order, of the entry points a component of ``conditions`` drives (one list of components a
    slot, None for a spontaneous one)."""
    names = {component.entry for slot in conditions for component in slot or ()}
    return [k for k, entry in enumerate(compiled.entry_points) if entry.name in names]


def entry_scales(compiled, driven: list[int], nd, nd_idx: dict, rescale, rescale_idx: dict,
                  constants: dict) -> torch.Tensor:
    """Each entry point's scale for each row, ``(rows, entry points)`` in the cell's units and the box's dtype, read as
    ``drives.entry_drive`` reads the scale of an entry point its components drive (``drives.scale_source``: the box's
    column, the derived form or x_scale / t_scale) for each entry point in ``driven``. Any other holds 1, which its
    drive of 0 is divided by, so that a box that gives no scale for an entry point nothing drives is not refused for it,
    as it is not on today's simulator."""
    scales = rescale.new_ones((rescale.shape[0], len(compiled.entry_points)))
    for k in driven:
        entry = compiled.entry_points[k]
        scales[:, k] = drives.entry_scale(compiled, entry, drives.scale_source(entry, rescale_idx), nd, nd_idx, rescale,
                                          rescale_idx, constants)
    return scales


def into_entry_units(compiled, driven: list[int], scales: torch.Tensor, tokens) -> torch.Tensor:
    """What a kernel's drive at the frames, each entry point's sum over its scale, is multiplied by to be in that entry
    point's own unit, ``(rows, entry points)`` in double: for each entry point in ``driven`` its ``scales``, which give
    back the sum in the cell's units, over the factor ``drives.component_in_cell_units`` puts a component's amplitude
    on it into the cell's units by. Any other entry point reads 0, and is multiplied by 1."""
    into = torch.ones(scales.shape, dtype=torch.float64, device=scales.device)
    for k in driven:
        entry = compiled.entry_points[k]
        one = drives.component_in_cell_units(drives.Component(entry.name, "step", {"amp": 1.0, "onset": 0.0}), entry,
                                             tokens)
        into[:, k] = scales[:, k].double() / float(one.settings["amp"])
    return into
