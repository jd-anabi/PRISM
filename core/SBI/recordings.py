"""An observation's recordings: what an experiment records of a model of one's own, simulated on today's path.

An experiment (core/experiments.py) says what is recorded of a cell, its channels; under which drives, its conditions;
and in which recordings, each a condition (none, for a spontaneous recording) and a length. ``simulate_recordings``
simulates one observation of such a design for each row of a box's parameters: the recordings one after another, in the
design's order, each through ``pipeline.gen_obs`` on a record clock of its own (core/SBI/clock.py), at its own length,
driven by its own condition. It writes nothing.

ONE RECORDING. Its frames are its length over the experiment's frame interval, both in seconds, rounded: a length that
is a whole number of frames often divides to just under that number (0.043 s over 1 ms is 42.99...). The fine step and
the settling are the configuration's own (``SimConfig.dt_nd_min`` and ``steady_idx``), computed from the experiment's
frame interval: the frame interval in the cell's time unit over the box's longest time scale, and TRANSIENT_ND_UNITS of
the cell's own time at that step. One row runs on the clock of one step (``clock.frame_clock``), as today's simulated
observation runs, so that it is that observation; more rows run on the clock of a step per row (``clock.rows_clock``),
each row at its own time scale, as the predictive check runs them. A spontaneous recording is driven by a zero drive as
wide as the model reads one (``forcing.zero_force``); a driven one by its condition's components, converted into the
cell's units and built at the model's entry points (core/drives.py) at the clock's drive times, so that a tone runs
through the settling, its phase counted at the first kept frame, as today's forced drive does.

THE CHANNELS. Every variable is kept (``var_idx=None``, which the memory planner counts as one row per variable), and
the frames of all of them are taken. Each channel's expression is evaluated on those frames (``compile_channel``), times
its scale, plus its offset, by today's arithmetic (``helpers.rescale``), plus its measurement noise, white and Gaussian,
one draw per frame. Each of the three makes a new tensor, never writing into the last: a channel of one variable is a
view of the kept states, and one of a parameter a view of the parameters.

WHAT EACH RECORDING RETURNS: its condition's name (None for a spontaneous recording), its length and the frame interval,
in seconds; its channels, ``(rows, channels, frames)``, in their units, a channel's scale's, which a box holds in the
cell's units; and its drive at the frames, ``(rows, entry points, frames)``, in each entry point's own unit, the unit
the experiment gives a component's amplitude in (newtons for a force, a length per time on the default scale),
evaluated from its condition at the frames' times, counted from the first.

THE ORDER OF RANDOM DRAWS. Recording by recording, in the design's order; in each, its starts, unless the caller gives
them (``user_prior.drawn_inits``, from the numpy generator given, numpy's global one by default, as training draws its
starts), then the simulation (torch's global generator, as today), then the measurement noise, channel by channel, from
a generator of its own, seeded by the caller. A noise of 0 draws nothing, and a noise above 0 leaves the simulations'
draws as they would be without it.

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
"""
from __future__ import annotations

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


@dataclass(frozen=True)
class SimulatedRecording:
    """One simulated recording of an observation: the name of its ``condition``, None for a spontaneous one; its
    ``length`` and the ``frame_interval``, in seconds; its ``channels``, ``(rows, channels, frames)``, in their units;
    and its ``drive`` at the frames, ``(rows, entry points, frames)``, in each entry point's unit."""
    condition: str | None
    length: float
    frame_interval: float
    channels: torch.Tensor
    drive: torch.Tensor


def simulate_recordings(spec, experiment, nd, nd_idx, rescale, rescale_idx, *, recordings=None, inits=None, rng=None,
                        noise_seed=0, tokens, t_scale_hi, device="cpu",
                        dtype=torch.float32) -> list[SimulatedRecording]:
    """One observation of ``experiment``'s design for each row of the parameters, simulated for the model of one's own
    ``spec`` (its registry entry): a ``SimulatedRecording`` for each recording, in the design's order.

    ``nd`` is ``(rows, n_nd)``, the box's non-dimensional parameters, the model's own in its order (as the simulator
    binds them, by position), named by ``nd_idx``; ``rescale`` is ``(rows, n_rescale)``, its dimensional parameters,
    named by ``rescale_idx``, the box's own index (a temperature in place of the force scale stays a temperature), each
    in the cell's units. ``recordings``, when given, stands in for the experiment's own, each naming one of its
    conditions or None, its length a whole number of frames. ``inits``, ``(rows, n_vars)``, are the starts of every
    recording; without them each recording draws its own from ``rng``, a numpy generator (numpy's global one when
    None). ``noise_seed`` seeds the measurement noise's own generator. ``tokens`` are the units file's, and
    ``t_scale_hi`` is the box's longest time scale, in the cell's time unit. The recordings are simulated on
    ``device``, in ``dtype``.

    Everything the model, the box or the units cannot take is refused before anything is simulated, as the module
    says. A ValueError, a caller's mistake rather than a refusal, for a ``spec`` that is not a model of one's own,
    parameters or starts of the wrong shape, or a recording that names no condition of the experiment or holds no
    whole number of frames."""
    compiled = getattr(spec, "compiled", None)
    if not getattr(spec, "is_user_model", False) or compiled is None:
        raise ValueError(f"The recordings of an experiment are simulated for a model of one's own, compiled from its "
                         f"model file; {getattr(spec, 'name', spec)!r} is not one.")
    model, device = spec.name, torch.device(device)
    design = experiment.recordings if recordings is None else tuple(recordings)

    # What the model, the box and the units cannot take, in that order, before any tensor is built.
    _refuse_conditions(compiled, model, experiment.conditions)
    channel_fns = [user_model.compile_channel(compiled, channel.name, channel.expr) for channel in experiment.channels]
    _refuse_channel_parameters(experiment.channels, rescale_idx)
    s_to_cell = units.to_cell(1.0, "s", tokens)
    entries = {entry.name: entry for entry in compiled.entry_points}
    physical = {condition.name: drives.condition_components(condition) for condition in experiment.conditions}
    in_cell = {name: [drives.component_in_cell_units(one, entries[one.entry], tokens) for one in components]
               for name, components in physical.items()}
    constants = drives.constants_in_cell_units(compiled, tokens) if in_cell else {}

    # The frame interval in the cell's time unit, as the configuration converts its own (DT_EXP_S times the units'
    # seconds), so that the default experiment's clock is the configuration's to the bit.
    dt_exp = experiment.frame_interval * s_to_cell
    dt_nd_min, steady_idx = _settling(dt_exp, t_scale_hi, experiment.frame_interval, units.cell_unit("s", tokens))
    counts = [_frame_count(recording, experiment.frame_interval, physical) for recording in design]

    nd = nd.to(dtype=dtype, device=device)
    rescale = rescale.to(dtype=dtype, device=device)
    rows = _rows(nd, rescale, inits, compiled)
    if inits is not None:
        inits = inits.to(dtype=dtype, device=device)
    t_scales = rescale[:, rescale_idx["t_scale"]]

    # Each condition a recording drives, built once at a single time: whatever its drive would be refused for on this
    # box is refused here, before the first recording is simulated rather than when its own recording comes.
    at_one_time = torch.zeros(1, dtype=dtype, device=device)
    for name in dict.fromkeys(recording.condition for recording in design if recording.condition is not None):
        drives.entry_drive(compiled, in_cell[name], nd, nd_idx, rescale, rescale_idx, constants, at_one_time,
                           tokens=tokens)

    noise = _noise_generator(noise_seed, device)
    draws = np.random if rng is None else rng
    simulated = []
    for recording, n_frames in zip(design, counts):
        starts = drawn_inits(spec, rows, draws, dtype=dtype, device=device) if inits is None else inits
        if rows == 1:
            clk = clock.frame_clock(dt_exp, float(t_scales[0]), n_frames, dt_nd_min, steady_idx, config.CHUNK_LEN)
        else:
            clk = clock.rows_clock(dt_exp, t_scales.double().cpu(), n_frames, dt_nd_min, steady_idx, config.CHUNK_LEN)
        if recording.condition is None:
            force = forcing.zero_force(rows, compiled.n_drive_channels, clk.n_fine, dtype, device)
        else:
            force = drives.entry_drive(compiled, in_cell[recording.condition], nd, nd_idx, rescale, rescale_idx,
                                       constants, clk.drive_times(dtype, device), tokens=tokens)
        trajectory = pipeline.gen_obs(model=model, params=nd, t=clk.grid(dtype, device), inits=starts, force=force,
                                      n_segs=clk.n_segments, steady_idx=clk.n_transient,
                                      state_dep_drift=spec.state_dep_drift, batch_size=rows, var_idx=None, dtype=dtype,
                                      device=device, clock=clk)
        del force
        # gen_obs returns (variables, rows, points past the settling); the channels read (rows, variables, frames). The
        # frames are copied, so that the points between them are let go before the channels are made.
        states = clk.frames(trajectory).permute(1, 0, 2).contiguous()
        del trajectory
        channels = torch.stack([_channel(fn, channel, states, nd, rescale, rescale_idx, noise)
                                for fn, channel in zip(channel_fns, experiment.channels)], dim=1)
        # The channels are new tensors (helpers.rescale, torch.stack), so the kept states are let go now, rather than
        # held through the next recording's simulation.
        del states
        drive = _drive_at_frames(compiled, physical.get(recording.condition, ()), rows, n_frames,
                                 experiment.frame_interval, dtype, device)
        simulated.append(SimulatedRecording(recording.condition, recording.length, experiment.frame_interval,
                                            channels, drive))
    return simulated


def _refuse_conditions(compiled, model: str, conditions) -> None:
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


def _refuse_channel_parameters(channels, rescale_idx: dict) -> None:
    """Refuse under the bounds a channel whose scale, or whose offset given as a name, is no parameter the box declares
    among its dimensional parameters: the channel would have no value to be multiplied by or shifted by. The sentence
    names the channel and the parameter."""
    declared = ", ".join(f"'{name}'" for name in rescale_idx) or "no dimensional parameter"
    for channel in channels:
        for role, name in (("scaled by", channel.scale), ("offset by", channel.offset)):
            if isinstance(name, str) and name not in rescale_idx:
                raise Refusal(f"The channel '{channel.name}' is {role} '{name}', which the bounds file must declare "
                              f"among its dimensional parameters; it declares {declared}.", field="bounds")


def _settling(dt_exp: float, t_scale_hi: float, frame_interval: float, time_unit: str) -> tuple[float, int]:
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


def _frame_count(recording, frame_interval: float, conditions: dict) -> int:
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


def _rows(nd, rescale, inits, compiled) -> int:
    """The number of rows the parameters give, once ``nd`` and ``rescale`` give one count of them, and ``inits``, when
    given, one start of every variable for each. A ValueError otherwise."""
    rows = rescale.shape[0] if rescale.dim() == 2 else 0
    if rows < 1 or nd.dim() != 2 or nd.shape[0] != rows:
        raise ValueError(f"The parameters are (rows, n_nd) and (rows, n_rescale), one row for each observation; got "
                         f"{tuple(nd.shape)} and {tuple(rescale.shape)}.")
    if inits is not None and tuple(inits.shape) != (rows, len(compiled.var_names)):
        raise ValueError(f"The starts are (rows, variables), ({rows}, {len(compiled.var_names)}), one start of "
                         f"{compiled.var_names} for each row; got {tuple(inits.shape)}.")
    return rows


def _noise_generator(seed: int, device: torch.device) -> torch.Generator:
    """The measurement noise's own generator, on ``device``, seeded at ``seed``. The simulations draw from torch's
    global one, which the noise therefore never moves."""
    return torch.Generator(device=device).manual_seed(int(seed))


def _column(rescale: torch.Tensor, rescale_idx: dict, name: str) -> torch.Tensor:
    """The box's dimensional parameter ``name`` as a column, ``(rows, 1)``, its row's value at every frame."""
    return rescale[:, rescale_idx[name]].unsqueeze(1)


def _channel(fn, channel, states, params, rescale, rescale_idx, noise) -> torch.Tensor:
    """One channel's frames, ``(rows, frames)``: its expression over the kept ``states`` and the parameters, times its
    scale (1 when it has none), plus its offset (a number, or a column of the box), by ``helpers.rescale``, today's
    arithmetic, plus its measurement noise, drawn from ``noise`` only when the noise is above 0. Each step makes a new
    tensor, so that neither the states nor the parameters, of which the expression's value may be a view, are written
    into."""
    value = fn(states, params)
    scale = 1.0 if channel.scale is None else _column(rescale, rescale_idx, channel.scale)
    offset = _column(rescale, rescale_idx, channel.offset) if isinstance(channel.offset, str) else channel.offset
    value = helpers.rescale(value, scale, offset)
    if channel.noise > 0:
        value = value + channel.noise * torch.randn(value.shape, generator=noise, dtype=value.dtype,
                                                    device=value.device)
    return value


def _drive_at_frames(compiled, components, rows: int, n_frames: int, frame_interval: float, dtype,
                     device) -> torch.Tensor:
    """A recording's drive at its frames, ``(rows, entry points, frames)``: at each entry point the sum of its
    ``components``, in their order, each evaluated in the experiment's physical units (``drives.carrier``) at the
    frames' times in seconds, counted from the first frame, so in the unit the experiment gives the entry point's
    amplitudes in. An entry point no component drives, and every entry point of a spontaneous recording, reads 0."""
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
