"""A typed model's drive: the drive at each of its entry points, built from components.

A model of one's own that declares entry points takes one drive channel per entry point, in declared order, each read
where the drifts name it (core/Models/user_model.py). A drive is a sum of components, each a carrier of a kind of
``experiments.SETTINGS`` with its settings, on one entry point. An entry point's drive is the sum of its components,
in the cell's units, divided by the entry point's scale; an entry point no component drives reads exactly 0.

THE SCALE. The box chooses it (``scale_source``): the box's column of the scale's name when it declares one; failing
that, the entry point's derived expression, evaluated from the box when the box declares every input of it (the
force the bath temperature implies, n*beta*k_B*T/x_scale, on a box that declares T in place of f_scale); and an entry
point with neither unit nor scale is on the default scale, x_scale / t_scale, its drive a length per time. A box that
gives a named scale neither way -- the spontaneous box, which declares neither f_scale nor T -- is refused under the
bounds when a drive on that entry point is asked for, before any tensor is built. A derived scale reads its inputs
from the box as they stand, in the cell's units, so each must be declared in the cell's unit for its dimension, which
the units file's tokens tell (``_check_inputs``; refused under the units, before any tensor is built). And a scale
must be a finite number above 0 in every row: divided by 0, by a number below it or by one not finite, the drive
would be infinite, turned the other way or undefined, so such a scale is refused under the bounds, before any carrier
is built (``entry_scale``).

THE CARRIERS. A drive's time is counted from the first kept frame, negative through the settling before it, as
``FrameClock.drive_times`` gives it. A tone, ``sin`` or ``triangular``, is built by
``forcing.build_nondim_force_tensor`` at a force scale of 1, which returns the dimensional drive exactly,
(F - 0) / 1, so a tone runs from the start of the settling, its phase counted at the first kept frame, and its two
formulas, in their operation order, are written in one place. A ``step`` is its amplitude from its onset on and 0
before it; an ``exponential`` is amp * exp(sign * (t - onset) / tau) from its onset on, growing for a sign of 1 and
decaying for -1, and 0 before it. Neither has an offset, which would be a second step at the onset. The force
builder of core/forcing.py builds the tones alone; an older model file's per-variable forcing gave a step and an
exponential an offset each and named the step's onset t0, and a component given either is told so.

A BOX'S OFFSETS. The force builder of core/forcing.py adds a box's ``t_offset`` to a drive's times and takes the box's
``f_offset`` off a drive before dividing it by the force scale. A drive built here reads neither: an experiment
shifts a drive in time by a tone's phase or a step's or an exponential's onset, and gives a constant force as a tone's
offset. So a box that declares either column, which would be inferred and never read, is refused under the bounds
whenever a drive of components is asked for, before any tensor is built (``entry_drive``).

THE UNITS. A carrier reads a component's settings in the cell's units. ``component_in_cell_units`` converts them from
their physical units -- the amplitude and a tone's offset in the entry point's unit (a length per time on the default
scale), the frequency in hertz, onsets and time constants in seconds, the phase in radians -- and
``constants_in_cell_units`` converts the model's constants, Boltzmann's constant given in SI among them, both by
dimension from the units file's tokens (``core.Helpers.units``). Units that cannot express a setting (no force unit,
for a force entry point) are refused under the units, before any tensor is built.

AN EXPERIMENT'S CONDITION (core/experiments.py) becomes its components through ``condition_components``, their settings
still in the file's physical units, for ``component_in_cell_units`` to convert.

A model without entry points keeps its drive of one channel per variable, added after that variable's drift and
held at zero, and takes no component here.

Kept light on purpose, like core/forcing.py: torch, the helpers and core/experiments.py, which is standard library; no
GUI and no sbi import.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from core import experiments, forcing
from core.Helpers import units
from core.refusals import Refusal

if TYPE_CHECKING:                                  # the compiled model's types, named in the signatures only
    from core.Models.user_model import CompiledUserModel, EntryPoint

# Each setting's physical unit, but the amplitude's and a tone's offset's, which are the entry point's own.
_SETTING_UNITS = {"freq": "Hz", "phase": "rad", "onset": "s", "tau": "s"}
_AMPLITUDE_SETTINGS = ("amp", "offset")
# The physical unit of a drive on the default scale, x_scale / t_scale: a length per time.
_DEFAULT_SCALE_UNIT = "m/s"
# The kinds whose carrier is built by the force builder (core/forcing.py).
_TONES = ("sin", "triangular")
# The force builder's rescale index at a force scale of 1. The builder reads the t_scale column only to make a force
# scale of x_scale / t_scale, which an index naming f_scale never asks for, and the drive's times are handed to it.
_UNIT_FORCE_SCALE = {"t_scale": 0, "f_scale": 1}
# What a kind that starts at its onset, a step or an exponential, is told of a setting an older model file's
# per-variable forcing gave its step or exponential and it does not take: that forcing named a step's onset t0, and gave
# both kinds an offset.
_FORCE_BUILDER_ONLY = {
    "t0": "Its onset is 'onset', not 't0'.",
    "offset": "It takes no 'offset': it is 0 before its onset, and an offset would be a second step at the onset.",
}
# The box's columns the force builder applies to a drive and a drive built here never reads: what each would do, and
# how an experiment's condition says the same.
_FORCE_BUILDER_OFFSETS = {
    "t_offset": ("would shift a drive's times",
                 "An experiment shifts a drive in time by a tone's phase, or by a step's or an exponential's onset."),
    "f_offset": ("would take a constant off a drive before it is divided by the force scale",
                 "An experiment gives a constant force as a tone's offset."),
}


@dataclass(frozen=True)
class Component:
    """One component of a drive: a carrier of ``kind``, a kind of ``experiments.SETTINGS``, on the entry point
    ``entry``.

    ``settings`` holds exactly the names in ``experiments.SETTINGS[kind]``, each a float shared by every row or a
    ``(batch,)`` tensor, one value per row: in physical units as an experiment gives them (``condition_components``),
    and in the cell's units wherever a carrier reads them (``component_in_cell_units`` converts them). ``sign`` is an
    exponential's, +1 growing and -1 decaying; the other kinds do not read it."""
    entry: str
    kind: str
    settings: dict
    sign: float = 1.0


def _setting_names(kind: str, settings: dict) -> tuple:
    """``experiments.SETTINGS[kind]``, once ``kind`` is a kind and ``settings`` holds exactly its names. A ValueError
    otherwise, naming the kind: a setting the carrier does not read would be dropped unseen. A step or an exponential
    given ``t0`` or an ``offset`` is told which of the two it was given and why it takes none."""
    if kind not in experiments.SETTINGS:
        raise ValueError(f"Unknown drive kind '{kind}'. Valid: {tuple(experiments.SETTINGS)}.")
    names = experiments.SETTINGS[kind]
    if set(settings) != set(names):
        told = [why for key, why in _FORCE_BUILDER_ONLY.items() if key in settings and "onset" in names]
        raise ValueError(" ".join([f"A component of the kind '{kind}' has the settings {list(names)}; got "
                                   f"{sorted(settings)}.", *told]))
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


def given_in(entry) -> str:
    """The physical unit a drive on ``entry`` is given in, ``entry`` compiled or as a model file holds it: what an
    experiment's amplitudes are read in (``component_in_cell_units``), for a page that names it."""
    if isinstance(entry, dict):
        entry = SimpleNamespace(name=entry.get("name"), unit=entry.get("unit"), scale=entry.get("scale"))
    return _drive_unit(entry)


def one_unit(model, entry_points, words: str = "This experiment") -> str:
    """That drives on ``entry_points``, by their names, of the compiled ``model`` are given in several units, each named
    with its own, and what to do; "" when they share one, however it is written. ``words`` names what drives them, as
    the sentence opens with it. A training draws the amplitude of every drive from one range (``Family.boxes`` holds one
    for each kind of drive and none for each entry point), so one number of it would be two amplitudes."""
    given = {entry.name: _drive_unit(entry) for entry in model.entry_points if entry.name in set(entry_points)}
    if all(units.same_unit(one, other) for one, other in zip(given.values(), list(given.values())[1:])):
        return ""
    named = [f"{name} in {unit}" for name, unit in given.items()]
    return (f"{words} drives {', '.join(named[:-1])} and {named[-1]}. A training draws the amplitude of every drive from one "
            f"range, so its drives must share one unit: keep those of one unit alone.")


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


def _check_inputs(entry: EntryPoint, source: str, tokens) -> None:
    """For a derived scale (``source``, what ``scale_source`` answered), each input's declared unit against the cell's
    unit for its dimension (``units.cell_unit``), from the units file's ``tokens``. A derived scale reads its inputs
    from the box as they stand, so an input declared in another unit would put every drive on the entry point off by
    the ratio between the two: a length declared in um, on a cell of nanometres, a thousandfold. Such an input is
    refused under the units, the sentence naming the entry point, the input, its unit and the cell's. (A temperature,
    which a cell always holds in kelvin, is held to kelvin when the model is compiled.) A scale from the box's column,
    or the default one, reads no input, and needs no tokens.

    A ValueError, not a refusal, for a derived scale with no ``tokens``: its inputs cannot be checked without them, and
    no drive is built from inputs left unchecked."""
    if source != "derived":
        return
    if tokens is None:
        raise ValueError(f"The derived scale of entry point '{entry.name}' reads its inputs from the bounds file in the "
                         f"cell's units, so the units file's tokens are needed to check the units its inputs are "
                         f"declared in; none were given.")
    for name, unit in entry.inputs.items():
        cell = units.cell_unit(unit, tokens)
        if not units.same_unit(unit, cell):
            raise Refusal(f"The derived scale of entry point '{entry.name}' reads its input '{name}' from the bounds "
                          f"file as it stands, in the cell's units, where a value of dimension {units.dimension(unit)} "
                          f"is in {cell}; the model file declares it in {unit}, so every drive on the entry point "
                          f"would be off by the ratio between the two. Declare it in {cell}.", field="units")


def _refuse_unusable(entry: EntryPoint, source: str, scale: torch.Tensor) -> None:
    """Refuse under the bounds a scale, ``(batch,)``, that is not a finite number above 0 in some row: a drive divided
    by 0 is infinite, by a number below 0 turned the other way, and by one not finite undefined, and each would reach
    the simulator as numbers rather than as a refusal. The sentence names the entry point, its scale (the box's
    column, the derived form or x_scale / t_scale) and the first row at fault, counting from 0, with its value."""
    unusable = ~(torch.isfinite(scale) & (scale > 0))
    if not bool(unusable.any()):
        return
    row = int(torch.nonzero(unusable)[0, 0])
    if source == "named":
        what = f"its scale '{entry.scale}', the bounds file's column of that name,"
    elif source == "derived":
        what = f"its scale '{entry.scale}', derived as {entry.derived} from the bounds file and the constants,"
    else:
        what = "its scale, x_scale / t_scale, the default one,"
    raise Refusal(f"A drive on entry point '{entry.name}' is divided by {what} which is {float(scale[row]):g} in row "
                  f"{row} of the parameters it is built for, counting from 0: a scale must be a finite number above 0, "
                  f"or the drive would be infinite, undefined or turned the other way.", field="bounds")


def entry_scale(compiled: CompiledUserModel, entry: EntryPoint, source: str, nd, nd_idx: dict, rescale,
                rescale_idx: dict, constants: dict) -> torch.Tensor:
    """``entry``'s scale, ``(batch,)`` in the cell's units and in the box's dtype, from ``source`` (what
    ``scale_source`` answered). A derived scale reads its parameters from ``nd``, x_scale, t_scale and its inputs from
    ``rescale``, and its constants from ``constants``; one it cannot find there is a KeyError naming it. A scale that
    is not a finite number above 0 in some row is refused under the bounds (``_refuse_unusable``)."""
    if source == "named":
        scale = rescale[:, rescale_idx[entry.scale]]
    elif source == "default":
        scale = rescale[:, rescale_idx["x_scale"]] / rescale[:, rescale_idx["t_scale"]]
    else:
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
        value = entry.derived_fn(values)               # a KeyError naming whatever was not found above
        scale = torch.as_tensor(value, dtype=rescale.dtype, device=rescale.device).expand(rescale.shape[0])
    _refuse_unusable(entry, source, scale)
    return scale


def entry_scales(compiled: CompiledUserModel, nd, nd_idx: dict, rescale, rescale_idx: dict, constants: dict, *,
                 tokens=None) -> torch.Tensor:
    """Every entry point's scale, ``(batch, n_entries)`` in the cell's units, in declared order.

    ``nd`` is ``(batch, n_nd)``, the box's non-dimensional parameters by ``nd_idx``; ``rescale`` is ``(batch,
    n_rescale)``, its dimensional parameters by ``rescale_idx``, the box's own index (a temperature in place of the
    force scale stays a temperature); ``constants`` are the model's constants in the cell's units
    (``constants_in_cell_units``); ``tokens`` are the units file's, which a derived scale needs (``_check_inputs``).
    Every entry point's source is read first (``scale_source``), and a derived scale's inputs checked, so a box that
    gives a scale neither way, or an input declared in another unit than the cell's, is refused before any tensor is
    built; a scale that is not a finite number above 0 in some row is refused under the bounds once it is read."""
    sources = [scale_source(entry, rescale_idx) for entry in compiled.entry_points]
    for entry, source in zip(compiled.entry_points, sources):
        _check_inputs(entry, source, tokens)
    if not sources:
        return rescale.new_zeros((rescale.shape[0], 0))
    return torch.stack([entry_scale(compiled, entry, source, nd, nd_idx, rescale, rescale_idx, constants)
                        for entry, source in zip(compiled.entry_points, sources)], dim=1)


def carrier(kind: str, settings: dict, t_dim: torch.Tensor, sign: float = 1.0) -> torch.Tensor:
    """One component's carrier in the cell's units, ``(batch, T)``, at the drive's times ``t_dim``, counted from the
    first kept frame and negative through the settling before it.

    A tone, ``sin`` or ``triangular``, is built by ``forcing.build_nondim_force_tensor`` at a force scale of 1, which
    returns the dimensional drive exactly: it runs from the start of the settling, its phase counted at the first kept
    frame. A ``step`` is ``amp * (t >= onset)``, its amplitude from its onset on and 0 before it; an ``exponential`` is
    ``amp * exp(sign * (t - onset) / tau)`` from its onset on and 0 before it, ``sign`` +1 growing and -1 decaying.

    ``t_dim`` holds the drive's times in the cell's time unit, ``(T,)``, or ``(batch, T)`` for a time scale per row,
    as ``FrameClock.drive_times`` gives them. ``settings`` are a ``Component``'s; a float is shared by every row, so a
    carrier whose settings are all floats, on times shared by every row, is one row, ``(1, T)``, which whatever
    divides it broadcasts. Built in ``t_dim``'s dtype, on its device."""
    names = _setting_names(kind, settings)
    columns = [torch.as_tensor(settings[name], dtype=t_dim.dtype, device=t_dim.device).reshape(-1) for name in names]
    if kind in _TONES:
        batch = max(column.shape[0] for column in columns)
        forcing_params = torch.stack([column.expand(batch) for column in columns], dim=1)
        unit_scale = torch.ones((batch, len(_UNIT_FORCE_SCALE)), dtype=t_dim.dtype, device=t_dim.device)
        return forcing.build_nondim_force_tensor(forcing_params, None, unit_scale,
                                                 {name: k for k, name in enumerate(names)}, _UNIT_FORCE_SCALE, kind,
                                                 t_dim=t_dim)[:, 0, :]
    times = t_dim if t_dim.dim() == 2 else t_dim.unsqueeze(0)                       # (1 or batch, T)
    value = {name: column.unsqueeze(1) for name, column in zip(names, columns)}     # each (1 or batch, 1)
    started = times >= value["onset"]
    if kind == "step":
        return value["amp"] * started.to(t_dim.dtype)
    # The time since the onset, held at 0 before it, where the carrier is 0: a decaying exponential's value there, never
    # kept, would otherwise overflow on a long settling.
    since = (times - value["onset"]).clamp(min=0.0)
    return torch.where(started, value["amp"] * torch.exp(sign * since / value["tau"]), 0.0)


def _refuse_force_builder_offsets(rescale_idx: dict) -> None:
    """Refuse under the bounds a box whose dimensional parameters, ``rescale_idx``, hold ``t_offset`` or ``f_offset``:
    a drive built here reads neither, so the column would be inferred and never read, with no sign of it. The sentence
    names each such column, what it would do, and how an experiment says the same."""
    told = [f"The bounds file declares '{name}', which {does}, and a drive built from an experiment's "
            f"condition reads no '{name}': it would be inferred and never read. {instead} Take '{name}' out of the "
            f"bounds file's dimensional parameters to drive a recording on this box."
            for name, (does, instead) in _FORCE_BUILDER_OFFSETS.items() if name in rescale_idx]
    if told:
        raise Refusal(" ".join(told), field="bounds")


def entry_drive(compiled: CompiledUserModel, components, nd, nd_idx: dict, rescale, rescale_idx: dict,
                constants: dict, t_dim: torch.Tensor, *, tokens=None) -> torch.Tensor:
    """The model's non-dimensional drive, ``(batch, n_drive_channels, T)``, at the times ``t_dim``. The
    kernels evaluate the same drive inside themselves; the recordings and a set simulation build it here at a single
    time, before a kernel is built, for what it refuses.

    Each entry point's channel is the sum of the components on it, in their order, divided by its scale (as
    ``entry_scales`` gives it, from the box); an entry point no component drives reads exactly 0 and needs no scale.
    ``components`` are ``Component``s in the cell's units; ``t_dim`` holds the drive's times, as ``carrier`` takes
    them; the rest are as ``entry_scales`` takes them, ``tokens`` among them, the units file's, which a derived scale
    needs. Built in ``t_dim``'s dtype, on its device, a row per row of ``rescale``.

    Everything that can be refused is read before the drive or any carrier is built. A component naming no entry point
    of the model is a ValueError, and so is any component on a model without entry points, whose drive, one channel
    per variable added after that variable's drift, stays all zeros here; so are settings that are not a component's
    kind's. A box that declares ``t_offset`` or ``f_offset``, which this drive never reads, is refused under the bounds
    whenever a component is given (``_refuse_force_builder_offsets``). The scale of every entry point a component drives
    is read (``scale_source``), and refused under the bounds when the box gives it neither way; a derived one's inputs
    are checked against the cell's units, and refused under the units when one is declared in another unit
    (``_check_inputs``); and each scale is refused under the bounds when it is not a finite number above 0 in some row
    (``entry_scale``)."""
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
    if components:
        _refuse_force_builder_offsets(rescale_idx)
    on = {name: [c for c in components if c.entry == name] for name in entries}
    sources = {name: scale_source(entries[name], rescale_idx) for name, mine in on.items() if mine}
    for name, source in sources.items():
        _check_inputs(entries[name], source, tokens)
    scales = {name: entry_scale(compiled, entries[name], source, nd, nd_idx, rescale, rescale_idx, constants)
              for name, source in sources.items()}

    drive = torch.zeros((rescale.shape[0], compiled.n_drive_channels, t_dim.shape[-1]), dtype=t_dim.dtype,
                        device=t_dim.device)
    for k, entry in enumerate(compiled.entry_points):
        mine = on[entry.name]
        if not mine:
            continue
        total = carrier(mine[0].kind, mine[0].settings, t_dim, mine[0].sign)
        for c in mine[1:]:
            total = total + carrier(c.kind, c.settings, t_dim, c.sign)
        drive[:, k, :] = total / scales[entry.name].unsqueeze(1)
    return drive


def condition_components(condition: experiments.Condition) -> list[Component]:
    """An experiment's ``condition`` as the components of its drive, in its order: each on the same entry point, of the
    same kind, with the same settings, still in the file's physical units for ``component_in_cell_units`` to convert,
    and with its sign as a float, -1 for a decaying exponential and 1 for every other. Each holds a dict of its own, so
    that the experiment stays as it was read."""
    return [Component(spec.entry_point, spec.kind, dict(spec.settings), float(spec.sign))
            for spec in condition.components]


def component_in_cell_units(component: Component, entry: EntryPoint, tokens: tuple) -> Component:
    """``component``, its settings given in physical units, with every setting in the cell's units, its entry point,
    kind and sign kept.

    The amplitude and a tone's offset are in ``entry``'s unit (a length per time, m/s, on the default scale), the
    frequency in hertz, an onset and a time constant in seconds, and the phase in radians; ``tokens`` are the units
    file's. A float stays a float and a tensor is scaled. Every factor is found before any setting is converted, so
    units that cannot express one (no force unit, for a force entry point) are refused under the units before any
    tensor is built. A ValueError for a component on another entry point, or settings that are not its kind's."""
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
