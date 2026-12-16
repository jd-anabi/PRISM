"""The recordings path's helpers: what the set simulation call (core/SBI/set_simulation.py), the set trainer
(core/SBI/set_training.py) and the inference from sets of recordings (core/SBI/set_inference.py) share of what an
experiment records of a model of one's own on the fused simulator's kernel.

THE CARD'S ONE PREPARATION (``card_kernel``). The kernel of the model recording the experiment's channels, on the
corrected step unless some variable's noise names that variable, is built on the card (``fused.build``) and
test-launched on two rows, once for each drive layout the caller will launch, so that each layout is built and run
before anything is spent (``trial_launch``: on a clock of one settling step and two frames, from starts of 0, every
channel at a scale of 1 and an offset of 0 with the call's measurement noise, every entry point at a scale of 1, under
keys of 0; it draws from no generator, and it waits for its launches, so that a fault in one is raised there). The
card's free memory is read first. A card that cannot run its kernel (no CUDA device, a card whose free memory cannot be
read, NVRTC refusing its source, the scan of its PTX finding double precision, the driver refusing to load or launch
it) is refused under the model, saying why: there is no processor's copy to fall back to. A card whose free memory
cannot be read is taken for one that cannot run its kernel, rather than run against the small budget the planner keeps
for a card it cannot read. But an out-of-memory error in reading the card's free memory, or in building or
test-launching its kernel, says that the card is short of memory, not that it cannot run the kernel: it is raised as
it is, for the caller to simulate fewer rows (a reading fails just so on a card refusing service). A constant the
printer refuses is refused as the printer refuses it: under the model, or under the experiment in a recorded channel.

WHAT IS REFUSED, BEFORE THE CARD IS TOUCHED. A condition on an entry point the model does not declare, and any
condition for a model that declares none, whose drive, one channel per variable, stays all zeros: under the experiment,
naming the condition, the entry point and the model (``refuse_conditions``). A channel scaled or offset by a parameter
the box does not declare among its dimensional parameters: under the bounds, naming the channel and the parameter
(``refuse_channel_parameters``). A settling of N_ND_MAX steps or more: under the experiment, naming the frame interval
and the box's longest time scale (``settling``, which gives the fine step and the settling's steps as
``SimConfig.dt_nd_min`` and ``SimConfig.steady_idx`` give theirs).

THE CHANNELS AND THE DRIVE. Each channel is computed in the kernel at every frame, times its row's scale plus its row's
offset, both taken from the box (``channel_columns``), plus its measurement noise. A recording's drive is divided at
each entry point by that entry point's scale for the row, read as ``drives.entry_drive`` reads it (``entry_scales``),
and the drive the kernel read at the frames is put back into each entry point's own unit by ``into_entry_units``. A
recording's drive evaluated outside a kernel, in the experiment's physical units, is ``drive_at_frames``. Nothing here
writes a file.
"""
from __future__ import annotations

import torch

from core import config, drives
from core.refusals import Refusal
from core.SBI import clock, memory
from core.Solvers import fused

# What building or test-launching a kernel raises when it cannot be done: NVRTC's error (a RuntimeError), the driver's
# and torch's, an out-of-memory error among them, and a library that cannot be loaded. A refusal, a ValueError, is none
# of them: what the printer refuses is refused as the printer refuses it.
_FAILURES = (RuntimeError, OSError)
# The clock a kernel is test-launched on: one settling step and two frames one fine step apart.
_TEST_CLOCK = clock.FrameClock(stride=1, step=1e-3, t_scale=1.0, n_transient=1, transient_step=1e-3, n_points=2,
                               dt_exp=1e-3)


def refuse_conditions(compiled, model: str, conditions) -> None:
    """Refuse under the experiment a condition with a component on an entry point the model does not declare, and any
    condition for a model that declares none: such a model's drive is one channel per variable, added after that
    variable's drift and held at zero, and a condition must never reach it. The sentence names the condition, the
    entry point and the model."""
    names = compiled.entry_names
    for condition in conditions:
        for component in condition.components:
            if not names:
                raise Refusal(f"The condition '{condition.name}' drives the entry point '{component.entry_point}', but "
                              f"the model '{model}' declares no entry point, so it takes no condition: its drive is "
                              f"one channel per variable ({', '.join(compiled.var_names)}), added after that "
                              f"variable's drift and held at zero.", field="experiment")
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


def drive_at_frames(compiled, components, rows: int, n_frames: int, frame_interval: float, dtype,
                    device) -> torch.Tensor:
    """A recording's drive at its frames, ``(rows, entry points, frames)``, evaluated outside a kernel: at each entry
    point the sum of its ``components``, in their order, each evaluated in the experiment's physical units
    (``drives.carrier``) at the frames' times in seconds, counted from the first frame, so in the unit the experiment
    gives the entry point's amplitudes in. An entry point no component drives, and every entry point of a spontaneous
    recording, reads 0."""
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


def card_kernel(compiled, model: str, channels: list[tuple[str, str]], noise: torch.Tensor, device, *,
                conditions=((None,),), params: torch.Tensor | None = None, mixed: bool = False) -> fused.Kernel:
    """The card's kernel of ``compiled`` recording ``channels``, on the corrected step wherever the model admits it,
    built on ``device``'s card (torch's current one for a device that is not a card), its entry the one-stride one
    or with ``mixed`` the mixed-clock one (``fused.build``), and test-launched (``trial_launch``) for each of
    ``conditions``, each launch's slots' conditions (one launch of a spontaneous recording by default), at ``params``, a
    row of the model's parameters (ones by default), with the measurement ``noise``: the card's one preparation, which
    the set simulation call (core/SBI/set_simulation.py) runs. The card's free memory is read first: a card whose
    reading fails cannot run its kernel, rather than run against the small budget the planner keeps for a card it
    cannot read.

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
        if memory.is_oom(err):
            raise
        failed = err
    else:
        try:
            with torch.cuda.device(card):
                kernel = fused.build(compiled, channels, corrected=not compiled.self_dependent_noise, mixed=mixed)
            trial_launch(fused.simulate_mixed if mixed else fused.simulate, kernel, compiled, conditions,
                         torch.ones((1, len(compiled.param_names))) if params is None else params, noise)
            return kernel
        except _FAILURES as err:
            if memory.is_oom(err):
                # A card short of memory is no card that cannot run its kernel: raised as it is, for the caller to
                # simulate fewer rows, as a launch's out-of-memory error is.
                raise
            failed = err
    raise Refusal(f"The card's simulation kernel for the model '{model}' could not be built and test-launched, so "
                  f"nothing was simulated: {_why(failed)}", field="model") from failed


def _why(err: BaseException) -> str:
    """What ``err`` says, or its kind when it says nothing."""
    return str(err) or type(err).__name__


def trial_launch(run, kernel, compiled, conditions: list, params: torch.Tensor, noise: torch.Tensor) -> None:
    """``kernel`` launched by ``run`` (``fused.simulate``, or ``fused.simulate_mixed`` for a kernel of the mixed-clock
    entry) on two rows at ``params``, the caller's first row, once for each of the caller's launches, ``conditions``
    holding each launch's slots' conditions, so that each launch's drive layout is built and run: on ``_TEST_CLOCK``
    (the mixed-clock entry on that clock for each of its recordings, a row each), from starts of 0, every channel at a
    scale of 1 and an offset of 0 with the measurement ``noise``, and each entry point at a scale of 1, under keys of
    0. A kernel that cannot be loaded, a layout that cannot be compiled, or a launch that fails, fails here, before
    anything is spent; on the card the launches are waited for, so that a fault in one is raised here too. It draws
    from no generator, and its outputs are let go. Named a trial, not a test, so that a test module that imports it by
    name never has pytest collect it as a test of its own."""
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


def channel_columns(channels, rescale: torch.Tensor, rescale_idx: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Each channel's scale and offset for each row, ``(rows, channels)`` each, in the box's dtype: the box's
    column of the scale's name, or 1 for a channel without one; the
    box's column of the offset's name, or the number it is."""
    rows = rescale.shape[0]
    scale = [rescale.new_ones(rows) if channel.scale is None else rescale[:, rescale_idx[channel.scale]]
             for channel in channels]
    offset = [rescale[:, rescale_idx[channel.offset]] if isinstance(channel.offset, str)
              else rescale.new_full((rows,), float(channel.offset)) for channel in channels]
    return torch.stack(scale, dim=1), torch.stack(offset, dim=1)


def entry_scales(compiled, driven: list[int], nd, nd_idx: dict, rescale, rescale_idx: dict,
                  constants: dict) -> torch.Tensor:
    """Each entry point's scale for each row, ``(rows, entry points)`` in the cell's units and the box's dtype, read as
    ``drives.entry_drive`` reads the scale of an entry point its components drive (``drives.scale_source``: the box's
    column, the derived form or x_scale / t_scale) for each entry point in ``driven``. Any other holds 1, which its
    drive of 0 is divided by, so that a box that gives no scale for an entry point nothing drives is not refused for
    it."""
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
