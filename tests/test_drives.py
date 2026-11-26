"""A typed model's drive (core/drives.py) and the conversion of physical units into a cell's (core/Helpers/units.py).

WHAT THESE LOCK DOWN
    * Each carrier is today's drive formula: a component's carrier divided by a scale is, bit for bit, what
      forcing.build_nondim_force_tensor gives with the same settings at that force scale, for every kind.
    * The box chooses each entry point's scale: its column of the scale's name, else the derived expression when the
      box declares every input of it, and x_scale / t_scale for an entry point with neither unit nor scale. A box that
      gives a named scale neither way is refused under the bounds, before any tensor is built.
    * An entry point's drive is the sum of its components divided by its scale; an undriven one reads exactly 0.
    * Physical units convert into the cell's by dimension, from the units file's tokens, a frequency bit for bit as
      SimConfig.freq_si_to_cell converts it, and a unit the file cannot express is refused under the units.
    * The drive reaches the simulator on today's path: through gen_obs on the record clock, a model that reads its
      entry point traces exactly what the same model without one traces when handed the same drive on its implicit
      channel.

Nothing here writes a file: the two models the last test simulates are registered in memory and removed again.
"""
import math

import pytest
import torch

from core import cli, config, drives, forcing, registry
from core.Helpers import file_manager, model_store, units
from core.Models.user_model import EntryPoint, parse_user_model
from core.refusals import Refusal
from core.rng import seeded
from core.SBI import clock, pipeline

# The master cell's units: nanometres, milliseconds, piconewtons, and kilohertz, a frequency token that no conversion
# reads: a frequency is per cell time, from the time token.
_CELL = ("nm", "ms", "pN", "kHz")

# Three boxes' dimensional columns: the master box declares the force scale, the temperature box declares T in its
# place, and the spontaneous box declares neither.
_MASTER = {"x_scale": 0, "t_scale": 1, "f_scale": 2}
_TEMPERATURE = {"x_scale": 0, "t_scale": 1, "T": 2}
_SPONTANEOUS = {"x_scale": 0, "t_scale": 1}

# Each kind's settings in cell units: a list is one value per row, a number is shared by every row.
_SETTINGS = {
    "sin":         {"amp": [1.0, 2.5, -0.7], "freq": 0.05, "phase": [0.0, 1.1, 6.0], "offset": 0.25},
    "triangular":  {"amp": 3.0, "freq": [0.02, 0.1, 0.0226], "phase": 0.4, "offset": [-1.0, 0.0, 2.0]},
    "step":        {"amp": [2.0, -1.0, 0.5], "t0": [0.0, 7.5, 30.0], "offset": 0.1},
    "exponential": {"amp": 1.5, "tau": [5.0, 20.0, 60.0], "offset": [0.0, -0.5, 0.25]},
}


class _Untouched(torch.Tensor):
    """A setting that fails the test the moment any tensor operation reads it."""

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        pytest.fail(f"{getattr(func, '__name__', func)} read a setting before the units were checked")


def _model():
    """One variable driven at two entry points: F, a force divided by the scale f_scale, for which the force the bath
    temperature implies, n*beta*k_B*T/x_scale, stands in on a box that declares T instead; and G, on the default scale,
    x_scale / t_scale. Its parameters are k, n and beta, and its one constant is Boltzmann's, in SI."""
    return parse_user_model(
        [{"name": "x", "drift": "-k*x + F/(n*beta) + G", "D": "1/(n*beta)"}],
        entry_points=[{"name": "F", "unit": "N", "scale": "f_scale",
                       "derived": {"expr": "n*beta*k_B*T/x_scale", "inputs": {"T": "K"}}},
                      {"name": "G"}],
        constants={"k_B": {"value": 1.380649e-23, "unit": "J/K"}})


def test_each_carrier_is_todays_drive_formula():
    """Every kind's carrier, divided by a scale, is bit for bit what today's drive builder gives with the same settings
    at that force scale: on a record clock's times (one row of times shared by every row, and a row of times per row),
    in float32 and float64, with settings shared by every row and given per row, the exponential growing and decaying.
    The carrier is that builder's at a force scale of 1, which returns the drive itself, so the four formulas exist in
    one place."""
    assert set(_SETTINGS) == set(forcing.FORCE_KINDS)
    for dtype in (torch.float32, torch.float64):
        scale = torch.tensor([10.0, 46.99, 0.37], dtype=dtype)
        shared = clock.frame_clock(1.0, 3.73, 120, 0.025, 200, config.CHUNK_LEN).drive_times(dtype)
        per_row = clock.rows_clock(1.0, [3.73, 12.0, 30.0], 120, 0.025, 200, config.CHUNK_LEN).drive_times(dtype)
        assert shared.dim() == 1 and per_row.shape[0] == 3 and float(shared[0]) < 0.0   # the settling runs first
        for times in (shared, per_row):
            for kind, given in _SETTINGS.items():
                names = forcing.FORCING_PARAM_NAMES[kind]
                settings = {n: torch.tensor(v, dtype=dtype) if isinstance(v, list) else v for n, v in given.items()}
                columns = torch.stack([torch.as_tensor(settings[n], dtype=dtype).expand(3) for n in names], dim=1)
                at_scale = torch.stack([torch.full((3,), 3.73, dtype=dtype), scale], dim=1)
                for sign in ((1.0, -1.0) if kind == "exponential" else (1.0,)):
                    got = drives.carrier(kind, settings, times, sign)
                    want = forcing.build_nondim_force_tensor(columns, None, at_scale,
                                                             {n: i for i, n in enumerate(names)},
                                                             {"t_scale": 0, "f_scale": 1}, kind, exp_sign=sign,
                                                             t_dim=times)
                    assert got.shape == (3, times.shape[-1]) and want.shape == (3, 1, times.shape[-1])
                    assert torch.isfinite(got).all(), (kind, sign)
                    assert torch.equal(got / scale.unsqueeze(1), want[:, 0]), (kind, sign, dtype, tuple(times.shape))


def test_the_box_chooses_each_entry_points_scale(monkeypatch):
    """The box chooses each entry point's scale: its column of the scale's name when it declares one ("named", the
    master box's f_scale, which comes first even beside T), failing that the derived expression when it declares every
    input of it ("derived", the temperature box's T), and an entry point with neither unit nor scale is on x_scale /
    t_scale on every box ("default"). A box that gives a named scale neither way (the spontaneous box) is refused under
    the bounds, in a sentence naming the scale, its entry point and the inputs, and so is a named scale with no derived
    expression to stand in for it; an entry point with a unit and no scale, or a scale and no unit, which no model file
    holds, is a ValueError. On the spontaneous box a drive on G alone is built, since no component drives F; a drive on
    F, or the scales, are refused before any tensor is built: handed no tensor at all, with no carrier run."""
    compiled = _model()
    force, default = compiled.entry_points
    assert drives.scale_source(force, _MASTER) == "named"
    assert drives.scale_source(force, _TEMPERATURE) == "derived"
    assert drives.scale_source(force, {**_MASTER, "T": 3}) == "named"
    for box in (_MASTER, _TEMPERATURE, _SPONTANEOUS):
        assert drives.scale_source(default, box) == "default"
    with pytest.raises(Refusal) as refused:
        drives.scale_source(force, _SPONTANEOUS)
    assert refused.value.field == "bounds"
    assert all(name in str(refused.value) for name in ("'f_scale'", "'F'", "'T'")), str(refused.value)

    alone = parse_user_model([{"name": "x", "drift": "-k*x + H", "D": "d0"}],
                             entry_points=[{"name": "H", "unit": "N", "scale": "h_scale"}])
    with pytest.raises(Refusal) as refused:
        drives.scale_source(alone.entry_points[0], _MASTER)
    assert refused.value.field == "bounds"
    assert "'h_scale'" in str(refused.value) and "'H'" in str(refused.value), str(refused.value)
    for half in (EntryPoint("F", unit="N"), EntryPoint("F", scale="f_scale")):      # no model file holds either
        with pytest.raises(ValueError) as wrong:
            drives.scale_source(half, _MASTER)
        assert not isinstance(wrong.value, Refusal)

    nd_idx, constants = {"k": 0, "n": 1, "beta": 2}, drives.constants_in_cell_units(compiled, _CELL)
    rescale = torch.tensor([[62.14, 3.73], [20.0, 12.0]], dtype=torch.float64)
    times = torch.linspace(0.0, 10.0, 11, dtype=torch.float64)
    wave = drives.Component("G", "sin", {"amp": 1.0, "freq": 0.05, "phase": 0.0, "offset": 0.0})
    on_g = drives.entry_drive(compiled, [wave], None, nd_idx, rescale, _SPONTANEOUS, constants, times)
    assert on_g.shape == (2, 2, 11) and not on_g[:, 0].any() and on_g[:, 1].any()

    monkeypatch.setattr(drives, "carrier", lambda *a, **k: pytest.fail("a carrier was built before the refusal"))
    sine = drives.Component("F", "sin", {"amp": 2.0, "freq": 0.05, "phase": 0.0, "offset": 0.0})
    for asked in (lambda: drives.entry_drive(compiled, [wave, sine], None, nd_idx, None, _SPONTANEOUS, constants, None),
                  lambda: drives.entry_scales(compiled, None, nd_idx, None, _SPONTANEOUS, constants)):
        with pytest.raises(Refusal) as refused:
            asked()
        assert refused.value.field == "bounds"


def test_a_drive_sums_its_components_and_divides_by_its_scale():
    """An entry point's drive is the sum of its components, in cell units, divided by its scale. Two components on F (a
    sine shared by every row, a step whose amplitude is one per row) sum, in their order, and divide by the derived
    scale, which equals n*beta*k_B*T/x_scale computed by hand with k_B in cell units, the units file's tokens given;
    G, undriven, reads exactly 0; a drive on G divides by the default scale, x_scale / t_scale. A component naming no
    entry point of the model is a ValueError, not a refusal, and so are settings its kind does not read and any
    component on a model without entry points, whose drive, one channel per variable, stays all zeros."""
    compiled = _model()
    constants = drives.constants_in_cell_units(compiled, _CELL)
    nd_idx = {"k": 0, "n": 1, "beta": 2}
    nd = torch.tensor([[0.8, 50.0, 14.1], [1.5, 120.0, 3.0], [0.2, 10.0, 90.0]], dtype=torch.float64)
    rescale = torch.tensor([[62.14, 3.73, 300.0], [20.0, 12.0, 285.0], [95.0, 1.5, 309.0]], dtype=torch.float64)
    times = torch.linspace(-5.0, 40.0, 301, dtype=torch.float64)

    scales = drives.entry_scales(compiled, nd, nd_idx, rescale, _TEMPERATURE, constants, tokens=_CELL)
    assert scales.shape == (3, 2) and scales.dtype == torch.float64
    by_hand = nd[:, 1] * nd[:, 2] * constants["k_B"] * rescale[:, 2] / rescale[:, 0]
    torch.testing.assert_close(scales[:, 0], by_hand, rtol=1e-12, atol=0.0)
    assert torch.equal(scales[:, 1], rescale[:, 0] / rescale[:, 1])
    named = drives.entry_scales(compiled, nd, nd_idx, rescale, _MASTER, constants)
    assert torch.equal(named[:, 0], rescale[:, 2]) and torch.equal(named[:, 1], scales[:, 1])

    sine = drives.Component("F", "sin", {"amp": 2.0, "freq": 0.05, "phase": 0.3, "offset": 0.5})
    step = drives.Component("F", "step", {"amp": torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64), "t0": 10.0,
                                          "offset": -0.25})
    drive = drives.entry_drive(compiled, [sine, step], nd, nd_idx, rescale, _TEMPERATURE, constants, times,
                               tokens=_CELL)
    assert drive.shape == (3, compiled.n_drive_channels, 301) and compiled.n_drive_channels == 2
    summed = drives.carrier("sin", sine.settings, times) + drives.carrier("step", step.settings, times)
    assert torch.equal(drive[:, 0], summed / scales[:, :1])
    assert not torch.allclose(drive[:, 0], drives.carrier("sin", sine.settings, times) / scales[:, :1])
    assert torch.equal(drive[:, 1], torch.zeros_like(drive[:, 1]))

    wave = drives.Component("G", "triangular", {"amp": 0.4, "freq": 0.02, "phase": 0.0, "offset": 0.1})
    drive = drives.entry_drive(compiled, [wave], nd, nd_idx, rescale, _TEMPERATURE, constants, times, tokens=_CELL)
    assert torch.equal(drive[:, 1], drives.carrier("triangular", wave.settings, times) / scales[:, 1:])
    assert torch.equal(drive[:, 0], torch.zeros_like(drive[:, 0]))

    with pytest.raises(ValueError, match="'H'") as wrong:
        drives.entry_drive(compiled, [drives.Component("H", "sin", sine.settings)], nd, nd_idx, rescale, _TEMPERATURE,
                           constants, times)
    assert not isinstance(wrong.value, Refusal)
    with pytest.raises(ValueError, match="amp_y"):                  # a setting no carrier reads is never dropped
        drives.entry_drive(compiled, [drives.Component("F", "sin", {**sine.settings, "amp_y": 1.0})], nd, nd_idx,
                           rescale, _TEMPERATURE, constants, times)
    implicit = parse_user_model([{"name": "x", "drift": "-k*x", "D": "d0"}, {"name": "y", "drift": "x - y", "D": "0"}])
    assert implicit.implicit_drive and implicit.n_drive_channels == 2
    with pytest.raises(ValueError) as wrong:
        drives.entry_drive(implicit, [drives.Component("x", "sin", sine.settings)], nd[:, :2], {"k": 0, "d0": 1},
                           rescale[:, :2], _SPONTANEOUS, {}, times)
    assert not isinstance(wrong.value, Refusal)
    undriven = drives.entry_drive(implicit, [], nd[:, :2], {"k": 0, "d0": 1}, rescale[:, :2], _SPONTANEOUS, {}, times)
    assert undriven.shape == (3, 2, 301) and not undriven.any()


def test_a_scale_that_is_zero_negative_or_not_finite_is_refused(monkeypatch):
    """A drive is divided by its entry point's scale, so a scale that is not a finite number above 0 would make the
    drive infinite, undefined or turned the other way, and hand the simulator those numbers rather than a refusal. In
    any row, it is refused under the bounds before any carrier is built, the sentence naming the entry point, the
    scale (the bounds file's column, the derived form, or x_scale / t_scale) and the first row at fault: an f_scale
    column of 0 in one row, and below 0 in another; a derived scale that a constant of 0 makes 0 in every row; and the
    default scale, which a t_scale of 0 makes infinite. The scales alone are refused alike, and the drive on a box
    whose every scale is a finite number above 0 is built, and finite."""
    compiled = _model()
    nd_idx = {"k": 0, "n": 1, "beta": 2}
    nd = torch.tensor([[0.8, 50.0, 14.1], [1.5, 120.0, 3.0], [0.2, 10.0, 90.0]], dtype=torch.float64)
    box = torch.tensor([[62.14, 3.73, 10.0], [20.0, 12.0, 4.0], [95.0, 1.5, 30.0]], dtype=torch.float64)
    times = torch.linspace(0.0, 10.0, 11, dtype=torch.float64)

    def sine(entry):
        return drives.Component(entry, "sin", {"amp": 1.0, "freq": 0.05, "phase": 0.0, "offset": 0.0})

    def edited(row, column, value):
        changed = box.clone()
        changed[row, column] = value
        return changed

    no_constant = parse_user_model(
        [{"name": "x", "drift": "-k*x + F/(n*beta) + G", "D": "1/(n*beta)"}],
        entry_points=[{"name": "F", "unit": "N", "scale": "f_scale",
                       "derived": {"expr": "n*beta*k_B*T/x_scale", "inputs": {"T": "K"}}},
                      {"name": "G"}],
        constants={"k_B": {"value": 0.0, "unit": "J/K"}})
    cases = {
        "a force scale of 0": (compiled, "F", edited(1, 2, 0.0), _MASTER, ("'F'", "'f_scale'", "is 0 in row 1")),
        "a force scale below 0": (compiled, "F", edited(2, 2, -4.0), _MASTER, ("'F'", "'f_scale'", "is -4 in row 2")),
        "a derived scale a constant of 0 makes 0": (no_constant, "F", box, _TEMPERATURE,
                                                    ("'F'", "'f_scale'", "k_B", "is 0 in row 0")),
        "the default scale a time scale of 0 makes infinite": (compiled, "G", edited(0, 1, 0.0), _MASTER,
                                                               ("'G'", "x_scale / t_scale", "is inf in row 0")),
    }
    with monkeypatch.context() as patched:
        patched.setattr(drives, "carrier", lambda *a, **k: pytest.fail("a carrier was built before the refusal"))
        for what, (model, entry, rescale, columns, needles) in cases.items():
            constants = drives.constants_in_cell_units(model, _CELL)
            for asked in (lambda: drives.entry_drive(model, [sine(entry)], nd, nd_idx, rescale, columns, constants,
                                                     times, tokens=_CELL),
                          lambda: drives.entry_scales(model, nd, nd_idx, rescale, columns, constants, tokens=_CELL)):
                with pytest.raises(Refusal) as refused:
                    asked()
                said = str(refused.value)
                assert refused.value.field == "bounds" and all(needle in said for needle in needles), (what, said)
    drive = drives.entry_drive(compiled, [sine("F"), sine("G")], nd, nd_idx, box, _MASTER,
                               drives.constants_in_cell_units(compiled, _CELL), times, tokens=_CELL)
    assert torch.isfinite(drive).all() and float(drive.abs().max()) > 0.0


def test_a_derived_scales_inputs_are_declared_in_the_cells_units(monkeypatch):
    """A derived scale reads its inputs from the bounds file as they stand, in the cell's units, so each is declared in
    the cell's unit for its dimension, which only the units file tells: a length L declared in um, on a cell of
    nanometres, would put every drive on its entry point off a thousandfold. Handed the units file's tokens, a drive,
    or the scales alone, on a box that derives the scale is refused under the units before any carrier is built, the
    sentence naming the entry point, the input, the unit it is declared in and the cell's; declared in nm, or in
    nanometer, the drive is built, divided by the scale computed by hand. A box that declares the scale itself reads no
    input, so the drive is built there, tokens or none. A derived scale asked for without the tokens is a ValueError,
    not a refusal: its inputs cannot be checked."""
    def model(length):
        return parse_user_model(
            [{"name": "x", "drift": "-k*x + F/(n*beta)", "D": "1/(n*beta)"}],
            entry_points=[{"name": "F", "unit": "N", "scale": "f_scale",
                           "derived": {"expr": "n*beta*k_B*T/L", "inputs": {"T": "K", "L": length}}}],
            constants={"k_B": {"value": 1.380649e-23, "unit": "J/K"}})

    nd, nd_idx = torch.tensor([[0.8, 50.0, 14.1]], dtype=torch.float64), {"k": 0, "n": 1, "beta": 2}
    derives = {"x_scale": 0, "t_scale": 1, "T": 2, "L": 3}
    rescale = torch.tensor([[62.14, 3.73, 300.0, 62.14]], dtype=torch.float64)
    times = torch.linspace(0.0, 10.0, 11, dtype=torch.float64)
    sine = drives.Component("F", "sin", {"amp": 2.0, "freq": 0.05, "phase": 0.0, "offset": 0.0})
    in_um = model("um")
    constants = drives.constants_in_cell_units(in_um, _CELL)
    with monkeypatch.context() as patched:
        patched.setattr(drives, "carrier", lambda *a, **k: pytest.fail("a carrier was built before the refusal"))
        for asked in (lambda: drives.entry_drive(in_um, [sine], nd, nd_idx, rescale, derives, constants, times,
                                                 tokens=_CELL),
                      lambda: drives.entry_scales(in_um, nd, nd_idx, rescale, derives, constants, tokens=_CELL)):
            with pytest.raises(Refusal) as refused:
                asked()
            said = str(refused.value)
            assert refused.value.field == "units", said
            assert all(needle in said for needle in ("'F'", "'L'", "declares it in um", "is in nm")), said

    by_hand = drives.carrier("sin", sine.settings, times) / (50.0 * 14.1 * constants["k_B"] * 300.0 / 62.14)
    for length in ("nm", "nanometer"):
        fine = model(length)
        drive = drives.entry_drive(fine, [sine], nd, nd_idx, rescale, derives, drives.constants_in_cell_units(fine, _CELL),
                                   times, tokens=_CELL)
        torch.testing.assert_close(drive[:, 0], by_hand, rtol=1e-12, atol=0.0)
    named = torch.tensor([[62.14, 3.73, 10.0]], dtype=torch.float64)
    for tokens in (_CELL, None):
        drive = drives.entry_drive(in_um, [sine], nd, nd_idx, named, _MASTER, constants, times, tokens=tokens)
        assert torch.equal(drive[:, 0], drives.carrier("sin", sine.settings, times) / 10.0), tokens
    with pytest.raises(ValueError) as unchecked:
        drives.entry_drive(model("nm"), [sine], nd, nd_idx, rescale, derives, constants, times)
    assert not isinstance(unchecked.value, Refusal) and "'F'" in str(unchecked.value), unchecked.value


def test_physical_units_convert_into_the_cells_by_dimension():
    """A unit converts into the cell's by its dimension, from the units file's tokens: a length, a time and a force from
    the file, a mass as force x time^2 / length, a temperature in kelvin, a frequency per cell time, from the time token,
    whatever frequency token the file declares (kHz, Hz or none), a phase as its number of radians. Boltzmann's
    constant, given in SI, becomes SimConfig.k_b_cell. A component's settings convert from their
    physical units (the amplitude and the offset in the entry point's unit, a length per time on the default scale;
    the frequency in hertz, onsets and time constants in seconds, the phase in radians), its entry, kind and sign kept;
    in another entry point's units it is a ValueError. Units without a force unit express neither a force entry point's
    newtons nor k_B's joules: each is refused under the units, before any setting's tensor is read, and so is a
    dimension no cell has a unit for."""
    for unit, factor in (("N", 1e12), ("Hz", 1e-3), ("s", 1e3), ("m/s", 1e6), ("kg", 1e9), ("J/K", 1e21)):
        assert units.to_cell(1.0, unit, _CELL) == pytest.approx(factor, rel=1e-12), unit
    assert [units.cell_unit(u, _CELL) for u in ("N", "Hz", "s", "m", "K")] == ["pN", "1 / ms", "ms", "nm", "K"]
    assert units.to_cell(300.0, "K", _CELL) == 300.0 and units.to_cell(0.5, "rad", _CELL) == 0.5
    for tokens in (_CELL, ("nm", "ms", "pN"), ("nm", "ms", "pN", "Hz")):
        assert units.cell_unit("Hz", tokens) == "1 / ms", tokens
        assert units.to_cell(1.0, "Hz", tokens) == pytest.approx(1e-3, rel=1e-12), tokens

    compiled = _model()
    labels = config.VALID_LABELS[config.VALID_MODELS.index("NADROWSKI")]
    cfg = cli.make_sim_config("NADROWSKI", labels, True, str(config.bounds_folder("nadrowski") / "master_tier1.txt"),
                              units_override=_CELL, hw=config.cpu_device())
    assert drives.constants_in_cell_units(compiled, _CELL) == pytest.approx({"k_B": cfg.k_b_cell}, rel=1e-12)

    force, default = compiled.entry_points
    sine = drives.Component("F", "sin", {"amp": 2e-12, "freq": 31.64, "phase": 0.5,
                                         "offset": torch.tensor([1e-12, -3e-12], dtype=torch.float64)})
    got = drives.component_in_cell_units(sine, force, _CELL)
    assert (got.entry, got.kind, got.sign) == ("F", "sin", 1.0)
    assert got.settings["amp"] == pytest.approx(2.0, rel=1e-12) and got.settings["phase"] == 0.5
    assert got.settings["freq"] == pytest.approx(0.03164, rel=1e-12)
    torch.testing.assert_close(got.settings["offset"], torch.tensor([1.0, -3.0], dtype=torch.float64), rtol=1e-12,
                               atol=0.0)
    decay = drives.component_in_cell_units(
        drives.Component("F", "exponential", {"amp": 1e-12, "tau": 0.01, "offset": 0.0}, sign=-1.0), force, _CELL)
    assert decay.sign == -1.0 and decay.settings["tau"] == pytest.approx(10.0, rel=1e-12)
    onset = drives.component_in_cell_units(drives.Component("G", "step", {"amp": 1e-3, "t0": 0.002, "offset": 0.0}),
                                           default, _CELL)
    assert onset.settings["amp"] == pytest.approx(1e3, rel=1e-12) and onset.settings["t0"] == pytest.approx(2.0)
    with pytest.raises(ValueError) as wrong:                        # in another entry point's units
        drives.component_in_cell_units(sine, default, _CELL)
    assert not isinstance(wrong.value, Refusal)

    no_force = ("nm", "s")
    untouched = drives.Component("F", "sin", {**sine.settings, "offset": torch.tensor([1e-12]).as_subclass(_Untouched)})
    for asked in (lambda: units.cell_unit("N", no_force), lambda: drives.component_in_cell_units(sine, force, no_force),
                  lambda: drives.component_in_cell_units(untouched, force, no_force),
                  lambda: drives.constants_in_cell_units(compiled, no_force), lambda: units.cell_unit("A", _CELL)):
        with pytest.raises(Refusal) as refused:
            asked()
        assert refused.value.field == "units"


def test_a_frequency_converts_bit_for_bit_as_the_cells_frequency_factor_does():
    """A frequency in hertz converts into the cell's exactly as SimConfig.freq_si_to_cell converts one today, bit for
    bit, for the units file of every model shipped (nm ms pN kHz, nm ms, nm s): per cell time, from the time token,
    whatever frequency token the file declares. So a drive built from a converted frequency has the phase forced mode
    gives it at the same frequency. The files are only read."""
    files = sorted(config.MODELS_PATH.glob("*/units.txt"))
    assert len(files) >= 3, files
    labels = config.VALID_LABELS[config.VALID_MODELS.index("NADROWSKI")]
    box = str(config.bounds_folder("nadrowski") / "master.txt")
    seen = set()
    for path in files:
        tokens = file_manager.parse_units_file(str(path))
        cfg = cli.make_sim_config("NADROWSKI", labels, True, box, units_override=str(path), hw=config.cpu_device())
        assert cfg.units_dict == tokens, path
        seen.add(tokens)
        for hz in (0.5, 3.0, 30.0, 31.64, 450.0, 0.1, 1.0, 7.3, 123.456, 1000.0 / 3.0, 2.2e-3, 1.7e4):
            assert units.to_cell(hz, "Hz", tokens) == hz * cfg.freq_si_to_cell, (path.parent.name, tokens, hz)
    assert {("nm", "ms", "pN", "kHz"), ("nm", "ms"), ("nm", "s")} <= seen, seen


def test_a_drive_on_an_entry_point_reaches_the_simulator_through_the_record_clock():
    """A model whose drift reads its entry point F (dx = -k*x + F, noise d0), driven by a sine on the default scale
    through gen_obs on a frame clock, traces exactly what the same model without an entry point traces when handed the
    same drive on its implicit channel, with the same seed, on the CPU in float64; and the drive is felt, the trace
    differing from the undriven one. Both models are registered in memory, as the registry registers a model of one's
    own, and removed again."""
    variables = [{"name": "x", "drift": "-k*x + F", "D": "d0", "init": 0.0}]
    typed = model_store.compile_model({"variables": variables, "entry_points": [{"name": "F"}]})
    bare = [{**variables[0], "drift": "-k*x"}]
    implicit = model_store.compile_model({"variables": bare})
    assert typed.param_names == implicit.param_names == ["k", "d0"]
    assert typed.entry_names == ["F"] and implicit.implicit_drive

    f64, cpu = torch.float64, torch.device("cpu")
    clk = clock.frame_clock(1.0, 3.73, 200, 0.025, 400, config.CHUNK_LEN)
    nd = torch.tensor([[0.8, 0.01], [1.2, 0.02], [0.5, 0.005], [2.0, 0.03]], dtype=f64)
    rescale = torch.tensor([[62.14, 3.73], [40.0, 3.73], [80.0, 3.73], [25.0, 3.73]], dtype=f64)
    times = clk.drive_times(f64)
    sine = drives.Component("F", "sin", {"amp": 2.0, "freq": 0.05, "phase": 0.3, "offset": 0.1})
    force = drives.entry_drive(typed, [sine], nd, {"k": 0, "d0": 1}, rescale, _SPONTANEOUS, {}, times)
    assert force.shape == (4, 1, clk.n_fine)
    by_hand = (2.0 * torch.sin(2 * math.pi * 0.05 * times + 0.3) + 0.1) / (rescale[:, :1] / rescale[:, 1:])
    torch.testing.assert_close(force[:, 0], by_hand, rtol=1e-12, atol=1e-12)
    inits = torch.zeros(4, 1, dtype=f64)

    def trace(name, drive):
        with seeded(11, cpu):                       # seeded and given back, so no later test sees the seed
            return pipeline.gen_obs(name, nd, clk.grid(f64), inits, drive, clk.n_segments, clk.n_transient,
                                    batch_size=4, dtype=f64, device=cpu, clock=clk)

    models = {"UMTESTENTRYDRIVE": (typed, variables), "UMTESTIMPLICITDRIVE": (implicit, bare)}
    try:
        for name, (compiled, declared) in models.items():
            registry.register(registry.ModelSpec(name, list(compiled.param_names),
                                                 state_dep_drift=compiled.state_dep_noise, is_user_model=True,
                                                 n_vars=len(compiled.var_names), variables=declared,
                                                 compiled=compiled))
        driven = trace("UMTESTENTRYDRIVE", force)
        handed = trace("UMTESTIMPLICITDRIVE", force)
        still = trace("UMTESTENTRYDRIVE", torch.zeros_like(force))
    finally:
        for name in models:
            registry.unregister(name)
    assert driven.shape == (1, 4, clk.n_fine - clk.n_transient)
    torch.testing.assert_close(driven, handed, rtol=1e-12, atol=0.0)
    assert not torch.allclose(driven, still, rtol=1e-3, atol=1e-3)
