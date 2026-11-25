"""A typed model's drive: the drive at each of its entry points, built from components, on today's simulation path.

A model of one's own that declares entry points takes one drive channel per entry point, in declared order, each read
where the drifts name it (core/Models/user_model.py). A drive is a sum of components, each a carrier of one of
``forcing.FORCE_KINDS`` with its settings, on one entry point. An entry point's drive is the sum of its components,
in the cell's units, divided by the entry point's scale; an entry point no component drives reads exactly 0.

THE SCALE. The box chooses it (``scale_source``): the box's column of the scale's name when it declares one; failing
that, the entry point's derived expression, evaluated from the box when the box declares every input of it (the
force the bath temperature implies, n*beta*k_B*T/x_scale, on a box that declares T in place of f_scale); and an entry
point with neither unit nor scale is on the default scale, x_scale / t_scale, its drive a length per time. A box that
gives a named scale neither way -- the spontaneous box, which declares neither f_scale nor T -- is refused under the
bounds when a drive on that entry point is asked for, before any tensor is built.

THE CARRIERS ARE TODAY'S. A component's carrier is built by ``forcing.build_nondim_force_tensor`` at a force scale of
1, which returns the dimensional drive exactly, (F - 0) / 1, so the four drive formulas, in their operation order,
are written in one place.

THE UNITS. A component's settings are in the cell's units here. ``component_in_cell_units`` converts them from their
physical units -- the amplitude and the offset in the entry point's unit (a length per time on the default scale),
the frequency in hertz, onsets and time constants in seconds, the phase in radians -- and ``constants_in_cell_units``
converts the model's constants, Boltzmann's constant given in SI among them, both by dimension from the units file's
tokens (``core.Helpers.units``). Units that cannot express a setting (no force unit, for a force entry point) are
refused under the units, before any tensor is built.

A model without entry points keeps its drive of one channel per variable, added after that variable's drift -- the
drive chi mode fills -- and takes no component here.

Kept light on purpose, like core/forcing.py: torch and the helpers, no GUI and no sbi import.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from core import forcing
from core.Helpers import units
from core.refusals import Refusal

if TYPE_CHECKING:                                  # the compiled model's types, named in the signatures only
    from core.Models.user_model import CompiledUserModel, EntryPoint

# Each setting's physical unit, but the amplitude's and the offset's, which are the entry point's own.
_SETTING_UNITS = {"freq": "Hz", "phase": "rad", "t0": "s", "tau": "s"}
_AMPLITUDE_SETTINGS = ("amp", "offset")
# The physical unit of a drive on the default scale, x_scale / t_scale: a length per time.
_DEFAULT_SCALE_UNIT = "m/s"
# The force builder's rescale index at a force scale of 1. The builder reads the t_scale column only to make a force
# scale of x_scale / t_scale, which an index naming f_scale never asks for, and the drive's times are handed to it.
_UNIT_FORCE_SCALE = {"t_scale": 0, "f_scale": 1}


@dataclass(frozen=True)
class Component:
    """One component of a drive: a carrier of ``kind`` (one of ``forcing.FORCE_KINDS``) on the entry point ``entry``.

    ``settings`` holds exactly the names in ``forcing.FORCING_PARAM_NAMES[kind]``, each a float shared by every row or
    a ``(batch,)`` tensor, one value per row, in the cell's units (``component_in_cell_units`` converts physical
    ones). ``sign`` is an exponential's, +1 growing and -1 decaying; the other kinds do not read it."""
    entry: str
    kind: str
    settings: dict
    sign: float = 1.0


def _setting_names(kind: str, settings: dict) -> tuple:
    """``forcing.FORCING_PARAM_NAMES[kind]``, once ``kind`` is a kind and ``settings`` holds exactly its names. A
    ValueError otherwise: a setting the carrier does not read would be dropped unseen."""
    if kind not in forcing.FORCE_KINDS:
        raise ValueError(f"Unknown drive kind '{kind}'. Valid: {forcing.FORCE_KINDS}.")
    names = forcing.FORCING_PARAM_NAMES[kind]
    if set(settings) != set(names):
        raise ValueError(f"A {kind} component's settings are {list(names)}; got {sorted(settings)}.")
    return names


def _drive_unit(entry: EntryPoint) -> str:
    """The physical unit a drive on ``entry`` is given in: its own unit when it names a scale, a length per time when it
    names neither, on the default scale. A ValueError for one of the two without the other, which no model file
    holds: the reader refuses it."""
    if entry.scale is None and entry.unit is None:
        return _DEFAULT_SCALE_UNIT
    if entry.scale is None or entry.unit is None:
        has, lacks = ("a unit", "a scale") if entry.scale is None else ("a scale", "a unit")
        raise ValueError(f"Entry point '{entry.name}' declares {has} and not {lacks}: an entry point declares both, or "
                         f"neither for the default scale, x_scale / t_scale.")
    return str(entry.unit)


def scale_source(entry: EntryPoint, rescale_idx: dict) -> str:
    """Where ``entry``'s scale comes from on a box whose dimensional columns are ``rescale_idx`` (name -> column, the
    box's own index, a temperature and all): "named", the box's column of the scale's name; failing that "derived",
    the entry point's derived expression, when the box declares every input of it; "default", x_scale / t_scale, for
    an entry point with neither unit nor scale.

    A Refusal under the bounds for a named scale the box gives neither way, the sentence naming the scale, the entry
    point and the inputs: any other scale would divide every drive on the entry point by the wrong amount."""
    _drive_unit(entry)
    if entry.scale is None:
        return "default"
    if entry.scale in rescale_idx:
        return "named"
    inputs = list(entry.inputs)
    if entry.derived is not None and all(name in rescale_idx for name in inputs):
        return "derived"
    declared = ", ".join(f"'{name}'" for name in rescale_idx) or "no dimensional parameter"
    if entry.derived is None:
        raise Refusal(f"A drive on entry point '{entry.name}' is divided by its scale '{entry.scale}', which the bounds "
                      f"file must declare among its dimensional parameters: the entry point has no derived scale to "
                      f"stand in for it. The bounds file declares {declared}.", field="bounds")
    listed = ", ".join(f"'{name}'" for name in inputs)
    missing = [f"'{name}'" for name in inputs if name not in rescale_idx]
    raise Refusal(f"A drive on entry point '{entry.name}' is divided by its scale '{entry.scale}', which the bounds file "
                  f"must declare among its dimensional parameters, or else declare every input of the derived scale "
                  f"that stands in for it: {listed}. The bounds file declares {declared}, so {', '.join(missing)} "
                  f"{'is' if len(missing) == 1 else 'are'} missing.", field="bounds")


def _scale(compiled: CompiledUserModel, entry: EntryPoint, source: str, nd, nd_idx: dict, rescale,
           rescale_idx: dict, constants: dict) -> torch.Tensor:
    """``entry``'s scale, ``(batch,)`` in the cell's units and in the box's dtype, from ``source`` (what
    ``scale_source`` answered). A derived scale reads its parameters from ``nd``, x_scale, t_scale and its inputs from
    ``rescale``, and its constants from ``constants``; one it cannot find there is a KeyError naming it."""
    if source == "named":
        return rescale[:, rescale_idx[entry.scale]]
    if source == "default":
        return rescale[:, rescale_idx["x_scale"]] / rescale[:, rescale_idx["t_scale"]]
    values = {}
    for name in (symbol.name for symbol in entry.derived.free_symbols):
        if name in entry.inputs or name in ("x_scale", "t_scale"):
            if name in rescale_idx:
                values[name] = rescale[:, rescale_idx[name]]
        elif name in compiled.constants:
            if name in constants:
                values[name] = float(constants[name])
        elif nd is not None and name in nd_idx:
            values[name] = nd[:, nd_idx[name]]
    value = entry.derived_fn(values)                   # a KeyError naming whatever was not found above
    return torch.as_tensor(value, dtype=rescale.dtype, device=rescale.device).expand(rescale.shape[0])


def entry_scales(compiled: CompiledUserModel, nd, nd_idx: dict, rescale, rescale_idx: dict,
                 constants: dict) -> torch.Tensor:
    """Every entry point's scale, ``(batch, n_entries)`` in the cell's units, in declared order.

    ``nd`` is ``(batch, n_nd)``, the box's non-dimensional parameters by ``nd_idx``; ``rescale`` is ``(batch,
    n_rescale)``, its dimensional parameters by ``rescale_idx``, the box's own index (a temperature in place of the
    force scale stays a temperature); ``constants`` are the model's constants in the cell's units
    (``constants_in_cell_units``). Every entry point's source is read first (``scale_source``), so a box that gives a
    scale neither way is refused before any tensor is built."""
    sources = [scale_source(entry, rescale_idx) for entry in compiled.entry_points]
    if not sources:
        return rescale.new_zeros((rescale.shape[0], 0))
    return torch.stack([_scale(compiled, entry, source, nd, nd_idx, rescale, rescale_idx, constants)
                        for entry, source in zip(compiled.entry_points, sources)], dim=1)


def carrier(kind: str, settings: dict, t_dim: torch.Tensor, sign: float = 1.0) -> torch.Tensor:
    """One component's carrier in the cell's units, ``(batch, T)``: today's drive formula for ``kind``, evaluated at
    ``t_dim`` by ``forcing.build_nondim_force_tensor`` at a force scale of 1, which returns the dimensional drive
    exactly.

    ``t_dim`` holds the drive's times in the cell's time unit, ``(T,)``, or ``(batch, T)`` for a time scale per row,
    as ``FrameClock.drive_times`` gives them. ``settings`` are a ``Component``'s; a float is shared by every row, so a
    carrier whose settings are all floats, on times shared by every row, is one row, ``(1, T)``, which whatever
    divides it broadcasts. ``sign`` is an exponential's. Built in ``t_dim``'s dtype, on its device."""
    names = _setting_names(kind, settings)
    columns = [torch.as_tensor(settings[name], dtype=t_dim.dtype, device=t_dim.device).reshape(-1) for name in names]
    batch = max(column.shape[0] for column in columns)
    forcing_params = torch.stack([column.expand(batch) for column in columns], dim=1)
    unit_scale = torch.ones((batch, len(_UNIT_FORCE_SCALE)), dtype=t_dim.dtype, device=t_dim.device)
    return forcing.build_nondim_force_tensor(forcing_params, None, unit_scale,
                                             {name: k for k, name in enumerate(names)}, _UNIT_FORCE_SCALE, kind,
                                             exp_sign=sign, t_dim=t_dim)[:, 0, :]


def entry_drive(compiled: CompiledUserModel, components, nd, nd_idx: dict, rescale, rescale_idx: dict,
                constants: dict, t_dim: torch.Tensor) -> torch.Tensor:
    """The model's non-dimensional drive, ``(batch, n_drive_channels, T)``: the force a simulator of it is handed,
    through ``pipeline.gen_obs`` on the record clock.

    Each entry point's channel is the sum of the components on it, in their order, divided by its scale (as
    ``entry_scales`` gives it, from the box); an entry point no component drives reads exactly 0 and needs no scale.
    ``components`` are ``Component``s in the cell's units; ``t_dim`` holds the drive's times, as ``carrier`` takes
    them; the rest are as ``entry_scales`` takes them. Built in ``t_dim``'s dtype, on its device, a row per row of
    ``rescale``.

    Everything that can be refused is read before any tensor is built. A component naming no entry point of the model
    is a ValueError, and so is any component on a model without entry points, whose drive, one channel per variable
    added after that variable's drift, stays all zeros here; so are settings that are not a component's kind's. The
    scale of every entry point a component drives is read (``scale_source``), and refused under the bounds when the
    box gives it neither way."""
    components = list(components)
    if compiled.implicit_drive and components:
        raise ValueError(f"This model declares no entry point, so its drive takes no component: it is one channel per "
                         f"variable ({', '.join(compiled.var_names)}), added after that variable's drift; got "
                         f"components on {sorted({c.entry for c in components})}.")
    entries = {entry.name: entry for entry in compiled.entry_points}
    unknown = sorted({c.entry for c in components} - set(entries))
    if unknown:
        raise ValueError(f"No entry point of this model is named {unknown}: its entry points are {list(entries)}.")
    for c in components:
        _setting_names(c.kind, c.settings)
    on = {name: [c for c in components if c.entry == name] for name in entries}
    sources = {name: scale_source(entries[name], rescale_idx) for name, mine in on.items() if mine}

    drive = torch.zeros((rescale.shape[0], compiled.n_drive_channels, t_dim.shape[-1]), dtype=t_dim.dtype,
                        device=t_dim.device)
    for k, entry in enumerate(compiled.entry_points):
        mine = on[entry.name]
        if not mine:
            continue
        total = carrier(mine[0].kind, mine[0].settings, t_dim, mine[0].sign)
        for c in mine[1:]:
            total = total + carrier(c.kind, c.settings, t_dim, c.sign)
        scale = _scale(compiled, entry, sources[entry.name], nd, nd_idx, rescale, rescale_idx, constants)
        drive[:, k, :] = total / scale.unsqueeze(1)
    return drive


def component_in_cell_units(component: Component, entry: EntryPoint, tokens: tuple) -> Component:
    """``component``, its settings given in physical units, with every setting in the cell's units, its entry point,
    kind and sign kept.

    The amplitude and the offset are in ``entry``'s unit (a length per time, m/s, on the default scale), the frequency
    in hertz, an onset and a time constant in seconds, and the phase in radians; ``tokens`` are the units file's. A
    float stays a float and a tensor is scaled. Every factor is found before any setting is converted, so units that
    cannot express one (no force unit, for a force entry point) are refused under the units before any tensor is
    built. A ValueError for a component on another entry point, or settings that are not its kind's."""
    if component.entry != entry.name:
        raise ValueError(f"The component drives entry point '{component.entry}', not '{entry.name}', whose units it was "
                         f"handed.")
    names = _setting_names(component.kind, component.settings)
    amplitude_unit = _drive_unit(entry)
    factors = {name: units.to_cell(1.0, amplitude_unit if name in _AMPLITUDE_SETTINGS else _SETTING_UNITS[name],
                                   tokens)
               for name in names}
    settings = {}
    for name in names:
        value = component.settings[name]
        settings[name] = value * factors[name] if torch.is_tensor(value) else float(value) * factors[name]
    return Component(component.entry, component.kind, settings, component.sign)


def constants_in_cell_units(compiled: CompiledUserModel, tokens: tuple) -> dict[str, float]:
    """The model's constants, each in the cell's units (``units.to_cell``): Boltzmann's constant, 1.380649e-23 J/K, is
    0.01380649 pN*nm/K in a cell of nanometres and piconewtons, ``SimConfig.k_b_cell``. Units that cannot express
    one are refused under the units."""
    return {name: units.to_cell(value, unit, tokens) for name, (value, unit) in compiled.constants.items()}
