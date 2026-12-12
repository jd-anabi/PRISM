"""The typed three-variable hair-bundle model, HAIRBUNDLEGATINGSPRING3D: a model of one's own written with named
intermediates, an entry point and a constant, which computes what the built-in Nadrowski model computes.

WHAT THESE LOCK DOWN
    * Its model file loads and registers with every part it declares: the bundle x and the motor xa, each starting at
      a whole number from 0 to 9 drawn at random, and the channels' variable c, starting at 0, the built-in's rule;
      the channels' energy factor a, their open probability p and the gating-spring extension x_gs; the one entry
      point F, a force divided by the box's f_scale, for which the force the bath temperature implies stands in; and
      Boltzmann's constant. Its parameters carry the built-in's names, in the order the compiler finds them, which is
      not the built-in's order, so everything here compares the two models by name.
    * Its eight input files are the built-in's of the same names: the same boxes and the same cell values, each
      non-dimensional section in the model's own order and every other section as the built-in's, and the same units.
    * It starts as the built-in starts in every place a start is made, training, the prior's stability screen, the
      Fisher rotation and an observation with no cell: under one numpy seed, with the same starts, bit for bit.
    * At points drawn in the master box its drift, its noise squared and its two generated steps equal the built-in's,
      to rounding, and it takes the corrected step.
    * Its drive, built at its entry point, is the built-in's forced drive: bit for bit on the box that declares the
      force scale, to rounding on the box that declares the bath temperature in its place, where both derive the scale.
    * A short run of it through gen_obs on the record clock traces what the built-in traces, undriven and driven, with
      the same draws.

Nothing here writes a file. The model is registered from its file as the window and the command line register every
model of one's own, and the models this module registered are taken out again at its end. Parameter inference refuses
the model, as it refuses every model with a drive.
"""
import numpy as np
import pytest
import sympy
import torch

from core import cli, config, drives, forcing, orchestrator, registry
from core.Helpers import file_manager, model_store
from core.Models.nadrowski_model import NadrowskiModel, _nadrowski_compiled_corrected_step, _nadrowski_compiled_step
from core.Models.user_model import UserModel
from core.rng import seeded
from core.SBI import clock, decorrelate, derived, pipeline, run_guards
from core.SBI.Priors.nadrowski_prior import NadrowskiPrior
from core.SBI.Priors.user_prior import UserPrior
from core.Simulator import nadrowski_simulator
from core.Solvers import sdeint

_NAME = "HAIRBUNDLEGATINGSPRING3D"
_FOLDER = _NAME.lower()                      # the folder of its bounds, its cells and its units
_BUILT_IN = "nadrowski"                      # the built-in's folder of each
# The order the compiler finds the parameters in: first appearance in the variables' texts, each drift and then its
# noise, in declared order, and then in the intermediates', so delta_E, which only the first intermediate names, comes
# last.
_ORDER = ["k", "n", "beta", "f_max", "s", "lam", "temp", "tau", "tau_c", "delta_E"]
_BOUNDS = ("master.txt", "master_spont.txt", "master_tier1.txt")
# Each cell with the bounds file it is meant for, as the built-in's are paired.
_CELLS = {"master_entrained.txt": "master.txt", "master_spont.txt": "master_spont.txt",
          "master_spont_tier1.txt": "master_tier1.txt", "master_weak.txt": "master.txt"}
_CELL_UNITS = ("nm", "ms", "pN", "kHz")
_POINTS = 4096                               # points of the state and the parameters the expressions are compared at
_ROWS = 512                                  # rows of a box the drives are compared at
_FRAMES = 200                                # frames of the drives' record clocks: 0.2 s of 1 ms frames
_STEP = 0.025                                # the master box's certified step: a 1 ms frame over its top 40 ms scale
_DRAWN = {"draw": "whole", "lo": 0, "hi": 9}  # x's start and xa's: a whole number from 0 to 9, the built-in's rule
_F64, _CPU = torch.float64, torch.device("cpu")


@pytest.fixture(scope="module")
def typed():
    """The typed model's registry entry, registered from its model file by ``registry.load_user_models``, as the window
    and the command line register every model of one's own. The models this registered are taken out again when the
    module ends."""
    before = set(registry.user_model_names())
    registry.load_user_models()
    try:
        spec = registry.get(_NAME)
        errors = [message for path, message in registry.load_errors if path.stem.upper() == _NAME]
        assert spec is not None and spec.is_user_model and not errors, (
            f"{_NAME} is not registered from {config.model_file(_NAME)}: {errors}")
        yield spec
    finally:
        for name in set(registry.user_model_names()) - before:
            registry.unregister(name)


def _box(folder: str, name: str = "master.txt") -> tuple[dict, dict]:
    """A bounds file's non-dimensional and dimensional boxes, each name -> (lo, hi), in the file's order."""
    nd, rescale, _forcing, _units = file_manager.parse_bounds_file(str(config.bounds_folder(folder) / name))
    return {p: limits for p, (_value, limits) in nd.items()}, {p: limits for p, (_value, limits) in rescale.items()}


def _uniform(box: dict, count: int, generator: torch.Generator) -> dict:
    """``count`` values of each parameter of ``box``, drawn uniformly within its limits in float64, by name."""
    return {p: lo + (hi - lo) * torch.rand(count, generator=generator, dtype=_F64) for p, (lo, hi) in box.items()}


def _points(seed: int) -> tuple[dict, torch.Tensor, torch.Generator]:
    """4,096 points in the built-in's master box, seeded: every non-dimensional parameter uniform within its limits, by
    name, and a state of the bundle x and the motor xa in [-5, 5] and the channels' variable c in [0, 1]. The generator
    is handed back, for whatever else a test draws."""
    generator = torch.Generator().manual_seed(seed)
    nd = _uniform(_box(_BUILT_IN)[0], _POINTS, generator)
    state = torch.stack([10.0 * torch.rand(_POINTS, generator=generator, dtype=_F64) - 5.0,
                         10.0 * torch.rand(_POINTS, generator=generator, dtype=_F64) - 5.0,
                         torch.rand(_POINTS, generator=generator, dtype=_F64)], dim=1)
    return nd, state, generator


def _both(spec, nd: dict, drive: torch.Tensor, dtype: torch.dtype = _F64) -> tuple[UserModel, NadrowskiModel]:
    """The typed model and the built-in at the same parameters and the same drive, in ``dtype``, each handed its
    parameters in its own order: the typed model's compiler's, and the built-in's bounds file's, which is the order its
    simulator hands them over in."""
    count, drive = drive.shape[0], drive.to(dtype)
    mine = UserModel(spec.compiled, tuple(nd[p].to(dtype) for p in spec.compiled.param_names), drive,
                     batch_size=count, dtype=dtype)
    theirs = NadrowskiModel(*(nd[p].to(dtype) for p in _box(_BUILT_IN)[0]), drive, batch_size=count, dtype=dtype)
    return mine, theirs


def _config(model: str, folder: str, bounds: str, cell: str | None = None, *, dtype: torch.dtype = _F64,
            batch: int = 8):
    """A configuration of ``model`` made from the bounds file ``bounds`` of ``folder``, as the inference steps make one,
    on the CPU in ``dtype``, with the cell ``cell`` of the same folder put in when one is named."""
    labels = config.VALID_LABELS[config.VALID_MODELS.index(model)]
    hw = config.DeviceConfig(device=_CPU, dtype=dtype, batch_size=batch)
    cfg = cli.make_sim_config(model, labels, registry.state_dep_drift(model), str(config.bounds_folder(folder) / bounds),
                              hw=hw)
    if cell is not None:
        cli.load_and_validate_gt(cfg, str(config.cells_folder(folder) / cell))
    return cfg


def _entrained() -> tuple[dict, drives.Component]:
    """The master_entrained cell's drive, in the cell's units (an amplitude of 2 pN at a frequency of 0.03164 per
    millisecond, its phase and its offset zero): its settings by name, and the same settings as a sinusoidal component
    on the typed model's entry point F."""
    settings = dict(file_manager.parse_values_file(str(config.cells_folder(_BUILT_IN) / "master_entrained.txt"))[3])
    return settings, drives.Component("F", "sin", {name: float(settings[name])
                                                   for name in forcing.FORCING_PARAM_NAMES["sin"]})


def _columns(values: dict, names, dtype: torch.dtype) -> torch.Tensor:
    """The rows of ``values`` (name -> a column) as one tensor, its columns in the order of ``names``, in ``dtype``."""
    return torch.stack([values[name] for name in names], dim=1).to(dtype)


def _drive_clocks(cfg, t_scales: torch.Tensor):
    """The record clocks a drive is compared on: one at the master cell's time scale, whose times every row shares,
    and one at each row's own time scale, ``t_scales``."""
    cell_t_scale = file_manager.parse_values_file(str(config.cells_folder(_BUILT_IN) / "master_spont.txt"))[2]["t_scale"]
    return (clock.frame_clock(cfg.dt_exp, cell_t_scale, _FRAMES, cfg.dt_nd_min, cfg.steady_idx, config.CHUNK_LEN),
            clock.rows_clock(cfg.dt_exp, t_scales, _FRAMES, cfg.dt_nd_min, cfg.steady_idx, config.CHUNK_LEN))


def test_the_typed_model_loads_with_its_parts(typed):
    """The model file loads and registers under the model's name with every part it declares: the variables x, xa and
    c, x and xa each starting at a whole number from 0 to 9 drawn at random and c at 0, as the built-in starts;
    the intermediates a, p and x_gs; the parameters, named exactly as the built-in names them, in the order the
    compiler finds them; the one entry point F, whose drive is a force divided by the box's f_scale or, on a box that
    declares the bath temperature T in kelvin instead, by n*beta*k_B*T/x_scale; and Boltzmann's constant, in SI. Its
    noise depends on the state, the channels' reading their open probability, but no variable's noise on that variable
    itself, so it admits the corrected step, and both generated steps are built. The model builder opens it read-only,
    naming its random starts with its other parts, and parameter inference refuses it, as it refuses every model with a
    drive."""
    compiled = typed.compiled
    assert _NAME in config.VALID_MODELS and typed.spec_path == config.model_file(_NAME)
    assert compiled.var_names == ["x", "xa", "c"] and typed.n_vars == 3
    assert [v["init"] for v in typed.variables] == [_DRAWN, _DRAWN, 0]
    assert model_store.builder_view(typed.spec_path)[1] == (
        "This model uses random starts, named intermediates, entry points and constants, which the model builder "
        "cannot show yet. It is open read-only, so that a save cannot drop them.")
    assert compiled.intermediate_names == ["a", "p", "x_gs"]
    assert compiled.param_names == _ORDER and typed.labels == _ORDER
    assert sorted(compiled.param_names) == sorted(_box(_BUILT_IN)[0]), "not the built-in's parameter names"
    (entry,) = compiled.entry_points
    assert (entry.name, entry.unit, entry.scale, entry.inputs) == ("F", "N", "f_scale", {"T": "K"})
    n, beta, k_b, temperature, x_scale = sympy.symbols("n beta k_B T x_scale")
    assert entry.derived == n * beta * k_b * temperature / x_scale, entry.derived
    assert compiled.constants == {"k_B": (1.380649e-23, "J/K")}
    assert compiled.state_dep_noise and not compiled.self_dependent_noise and typed.state_dep_drift
    assert compiled.compiled_step_fn is not None and compiled.corrected_step_fn is not None
    params = torch.ones(2, len(_ORDER), dtype=_F64)
    model = UserModel(compiled, torch.unbind(params, dim=1), torch.zeros(2, 1, 4, dtype=_F64), batch_size=2,
                      dtype=_F64)
    assert model.admits_corrected_step
    assert model.compiled_step is compiled.compiled_step_fn
    assert model.compiled_corrected_step is compiled.corrected_step_fn
    assert registry.user_model_has_forcing(_NAME) and not registry.is_sbi_user_model(_NAME)


def test_its_input_files_are_the_built_ins_by_name(typed):
    """The model's input files are the built-in's of the same names, read as the program reads them and compared by
    name, the two models ordering their parameters differently. Each bounds file declares the built-in's boxes, its
    non-dimensional section in the model's order and every other section as the built-in's, and a configuration made
    from it passes the check that the bounds file lists the parameters in the model's order, since the simulators bind
    the columns by position. Each cell gives the built-in's values, its parameters in the model's order and every other
    section as the built-in's, its initial conditions named after the model's variables, and is read against the bounds
    file it is meant for without a complaint. The units are the built-in's: nanometres, milliseconds, piconewtons and
    kilohertz. The model file's own parameters take the master cell's values and the master box's limits, each in a
    linear box; its starts are no cell's, but drawn as the built-in's are."""
    order = typed.compiled.param_names
    configs = {}
    for name in _BOUNDS:
        mine = file_manager.parse_bounds_file(str(config.bounds_folder(_FOLDER) / name))
        theirs = file_manager.parse_bounds_file(str(config.bounds_folder(_BUILT_IN) / name))
        assert list(mine[0]) == order and dict(mine[0]) == dict(theirs[0]), name
        assert mine[1:] == theirs[1:], name
        configs[name] = _config(_NAME, _FOLDER, name)
        run_guards._assert_user_model_in_sync(configs[name])
        assert configs[name].units_dict == _CELL_UNITS, name
    for name, bounds in _CELLS.items():
        mine = file_manager.parse_values_file(str(config.cells_folder(_FOLDER) / name))
        theirs = file_manager.parse_values_file(str(config.cells_folder(_BUILT_IN) / name))
        assert list(mine[1]) == order and dict(mine[1]) == dict(theirs[1]), name
        assert (mine[0], mine[2], mine[3]) == (theirs[0], theirs[2], theirs[3]), name
        assert list(mine[0]) == [f"{v}_init" for v in typed.compiled.var_names], name
        assert cli.validate_gt_file(configs[bounds], str(config.cells_folder(_FOLDER) / name)) == [], (name, bounds)
    assert file_manager.parse_units_file(str(config.units_file(_FOLDER))) == _CELL_UNITS

    doc = model_store.load_user_model(typed.spec_path)
    _inits, values, _rescale, _forcing = file_manager.parse_values_file(
        str(config.cells_folder(_BUILT_IN) / "master_spont.txt"))
    box = _box(_BUILT_IN)[0]
    assert list(doc["params"]) == order
    assert doc["params"] == {p: {"value": values[p], "lo": box[p][0], "hi": box[p][1], "box": "linear"}
                             for p in order}, doc["params"]
    assert [v["init"] for v in doc["variables"]] == [_DRAWN, _DRAWN, 0]
    assert doc["rescale"] == {"x_scale": 62.14, "t_scale": 0.00373}


def _starts_drawn_alike(starts: torch.Tensor, rows: int) -> bool:
    """``rows`` starts by the built-in's rule: x and xa whole numbers from 0 to 9, and c 0."""
    positions = starts[:, :2]
    return (tuple(starts.shape) == (rows, 3) and bool((positions == positions.round()).all())
            and float(positions.min()) >= 0.0 and float(positions.max()) <= 9.0 and bool((starts[:, 2] == 0).all()))


def test_the_typed_copy_starts_as_the_built_in_does(typed, monkeypatch):
    """The typed model starts as the built-in starts, x and xa each a whole number from 0 to 9 drawn at random and c
    at 0, and in every place a start is made, under one numpy seed, its starts are the built-in's, bit for bit.
    Training's, one for each of a run's 4,096 rows, which every batch of the training reuses
    (pipeline._training_inits), in single and double precision: drawn from numpy's global stream, which each model's
    draw leaves where the other's does, and torch's stream untouched. The
    Fisher rotation's and an observation's with no cell (decorrelate._default_inits, orchestrator._observation_inits):
    one row from numpy's own stream seeded at 0, the global stream left where it was. And the prior's stability sweep
    and its walk: each hands its screen the starts drawn for its batch, the sweep's rounds sharing the sweep's and the
    walk's drawn anew, from the global stream, as the built-in's hand its simulator theirs. The typed model's screen
    stands in, keeping every candidate: the starts are the prior's, whatever screen judges them."""
    for dtype in (torch.float32, torch.float64):
        made, after = {}, {}
        for model in (_NAME, "NADROWSKI"):
            with seeded(20261125, _CPU):
                held = torch.get_rng_state()
                made[model] = pipeline._training_inits(model, 4096, 3, dtype, _CPU)
                assert torch.equal(torch.get_rng_state(), held), f"{model}'s starts drew from torch's stream"
                after[model] = np.random.random()                 # where the draw left numpy's global stream
        mine, theirs = made[_NAME], made["NADROWSKI"]
        assert mine.dtype == theirs.dtype == dtype and torch.equal(mine, theirs), dtype
        assert after[_NAME] == after["NADROWSKI"], "the two draws left numpy's stream in different places"
        assert _starts_drawn_alike(mine, 4096) and set(mine[:, :2].unique().tolist()) == set(map(float, range(10)))

        configs = {_NAME: _config(_NAME, _FOLDER, "master.txt", dtype=dtype),
                   "NADROWSKI": _config("NADROWSKI", _BUILT_IN, "master.txt", dtype=dtype)}
        assert not any(cfg.inits_dict for cfg in configs.values()), "the premise: configurations made with no cell"
        with seeded(5, _CPU):
            held = np.random.get_state()
            rows = {(model, where): make(cfg) for model, cfg in configs.items()
                    for where, make in (("the Fisher rotation", lambda c: decorrelate._default_inits(c, dtype, _CPU)),
                                        ("an observation with no cell", orchestrator._observation_inits))}
            now = np.random.get_state()
        assert np.array_equal(now[1], held[1]) and now[2:] == held[2:], "a one-row start drew from the global stream"
        for where in ("the Fisher rotation", "an observation with no cell"):
            mine, theirs = rows[_NAME, where], rows["NADROWSKI", where]
            assert mine.dtype == theirs.dtype == dtype and torch.equal(mine, theirs), (where, mine, theirs)
            assert _starts_drawn_alike(mine, 1), (where, mine)

    handed = {_NAME: [], "NADROWSKI": []}
    built_in_simulator = nadrowski_simulator.NadrowskiSimulator

    def typed_screen(params, starts, t, segs):
        handed[_NAME].append(starts)
        return torch.ones(params.shape[0], dtype=torch.bool, device=params.device)

    def built_in_spy(params, force, inits, *args, **kwargs):
        handed["NADROWSKI"].append(inits)
        return built_in_simulator(params, force, inits, *args, **kwargs)

    monkeypatch.setattr(nadrowski_simulator, "NadrowskiSimulator", built_in_spy)
    batch, t, box = 64, torch.linspace(0.0, 2.0, 41), _box(_BUILT_IN)[0]
    master = file_manager.parse_values_file(str(config.cells_folder(_BUILT_IN) / "master_spont.txt"))[1]
    for model, prior, order in ((_NAME, UserPrior(typed, screen=typed_screen), typed.compiled.param_names),
                                ("NADROWSKI", NadrowskiPrior(), list(box))):
        prior.sweep_device = _CPU                          # what construct_prior resolves on a computer without a card
        bounds = [box[p] for p in order]
        with seeded(7, _CPU):
            prior._global_map(t, len(order), bounds, 1, 2 * batch, 2, False, True)
            prior._local_map(t, [[master[p] for p in order]], batch, len(order), 1, 0.01, 1, False, True, bounds)
    assert len(handed[_NAME]) == len(handed["NADROWSKI"]) == 3, {k: len(v) for k, v in handed.items()}
    for got, want in zip(handed[_NAME], handed["NADROWSKI"]):
        assert torch.equal(got, want) and _starts_drawn_alike(got, batch), (got[:2], want[:2])
    sweep, again, walk = handed[_NAME]
    assert torch.equal(sweep, again), "the sweep's rounds do not share its batch's starts"
    assert not torch.equal(walk, sweep), "the walk's starts are the sweep's, not drawn anew"


def test_its_drift_matches_the_built_in(typed):
    """At 4,096 points drawn in the master box, the typed model's drift equals the built-in's, the two given the same
    parameters by name and the same drive, one random value per point, within 1e-12 relatively and absolutely in
    float64: they compute the same expressions, the typed model's in the order its compiler writes them."""
    nd, state, generator = _points(0)
    mine, theirs = _both(typed, nd, torch.randn(_POINTS, 1, 1, generator=generator, dtype=_F64))
    torch.testing.assert_close(mine.f(state, 0), theirs.f(state, 0), rtol=1e-12, atol=1e-12)


def test_its_noise_squared_is_the_built_ins(typed):
    """At the same points, the square of the typed model's noise amplitudes, twice the D typed for each variable,
    equals the square of the built-in's within 1e-12 relatively. The bundle's and the motor's are constants of the
    parameters; the channels' reads their open probability p, which is 0 or 1 to the last bit where the gating stands
    far to one side, and there both are exactly 0. At most points it is strictly between, and so is the channels'
    noise."""
    nd, state, _generator = _points(0)
    mine, theirs = _both(typed, nd, torch.zeros(_POINTS, 1, 1, dtype=_F64))
    got, want = mine.g(state) ** 2, theirs.g(state) ** 2
    torch.testing.assert_close(got, want, rtol=1e-12, atol=0.0)
    assert int((want[:, 2] > 0).sum()) > _POINTS // 2, "the channels' noise is zero at most points"


def test_its_generated_steps_match_the_built_ins(typed):
    """The typed model's two generated TorchScript steps, the plain Euler-Maruyama step and the corrected one, equal
    the built-in's, each handed its own model's parameters, at the same points and on one fixed increment: the same
    drive at the step's start and at its end, the same unit normal draws and the master box's certified step. They
    agree within 1e-12 in float64 and 1e-5 in float32, relatively and as much again absolutely: a step's result is a
    sum, rounded to a few units in the last place of its largest term, so where its terms nearly cancel, that rounding
    is large against the result itself."""
    nd, state, generator = _points(0)
    drive = torch.randn(_POINTS, 1, 2, generator=generator, dtype=_F64)
    noise = torch.randn(_POINTS, 3, generator=generator, dtype=_F64)
    for dtype, tolerance in ((torch.float64, 1e-12), (torch.float32, 1e-5)):
        mine, theirs = _both(typed, nd, drive, dtype)
        x, dW, now, then = state.to(dtype), noise.to(dtype), drive[:, :, 0].to(dtype), drive[:, :, 1].to(dtype)
        dt, sqrt_dt = sdeint.step_tensors(_STEP, _POINTS, dtype, _CPU)
        plain = mine.compiled_step(x, now, dW, *mine.compiled_params(), dt, sqrt_dt)
        want = _nadrowski_compiled_step(x, now, dW, *theirs.compiled_params(), dt, sqrt_dt)
        torch.testing.assert_close(plain, want, rtol=tolerance, atol=tolerance)
        corrected = mine.compiled_corrected_step(x, now, then, dW, *mine.compiled_params(), dt, sqrt_dt)
        want = _nadrowski_compiled_corrected_step(x, now, then, dW, *theirs.compiled_params(), dt, sqrt_dt)
        torch.testing.assert_close(corrected, want, rtol=tolerance, atol=tolerance)


def test_it_takes_the_corrected_step(typed, monkeypatch):
    """Simulated with a plan, as a recording is simulated, the typed model takes the corrected step, Solver.heun on the
    CPU: no variable's noise reads that variable itself."""
    calls = []
    real = sdeint.Solver

    class Recording:
        """The solver, each method asked of it kept by name."""

        def __init__(self):
            self._real = real()

        def __getattr__(self, method):
            fn = getattr(self._real, method)

            def recorded(*args, **kwargs):
                calls.append(method)
                return fn(*args, **kwargs)
            return recorded

    monkeypatch.setattr(sdeint, "Solver", Recording)
    doc = model_store.load_user_model(typed.spec_path)
    count, n = 4, 41
    params = torch.tensor([[doc["params"][p]["value"] for p in typed.compiled.param_names]], dtype=_F64)
    cell = file_manager.parse_values_file(str(config.cells_folder(_FOLDER) / "master_spont.txt"))[0]
    inits = torch.tensor([list(cell.values())], dtype=_F64)             # the master cell's initial conditions
    simulator = registry.make_user_simulator(typed, params.expand(count, -1), torch.zeros(count, 1, n, dtype=_F64),
                                             inits.expand(count, -1), torch.zeros(n, dtype=_F64), batch_size=count,
                                             device=_CPU)
    out = simulator.simulate(state_dep_drift=typed.state_dep_drift, plan=[(0, n - 1, _STEP)])
    assert calls == ["heun"], calls
    assert torch.isfinite(out).all()


def test_its_drive_on_the_force_scale_box_is_the_built_ins(typed):
    """On the master box, which declares the force scale, the master_entrained drive (an amplitude of 2 and a frequency
    of 0.03164 in the cell's units, its phase and its offset zero), built at the typed model's entry point, is bit for
    bit the built-in's forced drive, built from the same settings by today's builder with the built-in's indices, at
    512 rows drawn in the box: in float64 and in float32, each on two record clocks, one at the master cell's time
    scale, whose times every row shares, so that the carrier is one row divided by every row's scale, and one at each
    row's own time scale."""
    theirs_cfg = _config("NADROWSKI", _BUILT_IN, "master.txt")
    mine_cfg = _config(_NAME, _FOLDER, "master.txt")
    (entry,) = typed.compiled.entry_points
    assert drives.scale_source(entry, mine_cfg.rescale_idx) == "named"
    assert mine_cfg.rescale_idx == theirs_cfg.sim_rescale_idx == {"x_scale": 0, "t_scale": 1, "f_scale": 2}
    generator = torch.Generator().manual_seed(1)
    nd = _uniform(_box(_BUILT_IN)[0], _ROWS, generator)
    dims = _uniform(_box(_BUILT_IN)[1], _ROWS, generator)
    settings, component = _entrained()
    constants = drives.constants_in_cell_units(typed.compiled, mine_cfg.units_dict)
    for dtype in (torch.float64, torch.float32):
        rescale = _columns(dims, theirs_cfg.rescale_params, dtype)
        driving = torch.tensor([[settings[name] for name in theirs_cfg.forcing_idx]], dtype=dtype).expand(_ROWS, -1)
        for clk in _drive_clocks(theirs_cfg, dims["t_scale"]):
            times = clk.drive_times(dtype)
            got = drives.entry_drive(typed.compiled, [component], _columns(nd, mine_cfg.params_dict, dtype),
                                     mine_cfg.nd_idx, rescale, mine_cfg.rescale_idx, constants, times)
            want = forcing.build_nondim_sin_force_tensor(driving, None, rescale, theirs_cfg.forcing_idx,
                                                         theirs_cfg.sim_rescale_idx, t_dim=times)
            assert got.shape == want.shape == (_ROWS, 1, clk.n_fine) and got.dtype == want.dtype == dtype
            assert torch.equal(got, want), (dtype, tuple(times.shape))
            assert float(got.abs().max()) > 0.0


def test_its_drive_on_the_temperature_box_is_the_built_ins(typed):
    """On the tier-1 box, which declares the bath temperature T in place of the force scale, the same drive built at the
    entry point is the built-in's within 1e-12 relatively, in float64, at 512 rows drawn in the box and on both record
    clocks. The typed model divides by its derived scale, n*beta*k_B*T/x_scale, with Boltzmann's constant converted
    from SI into the cell's units and its input T, declared in kelvin, checked against the units file's tokens; the
    built-in derives its force scale with SimConfig.k_b_cell
    (core.SBI.derived.to_sim_rescale) and builds its drive on the simulator's index. The two scales are one product,
    rounded in another order."""
    theirs_cfg = _config("NADROWSKI", _BUILT_IN, "master_tier1.txt")
    mine_cfg = _config(_NAME, _FOLDER, "master_tier1.txt")
    (entry,) = typed.compiled.entry_points
    assert drives.scale_source(entry, mine_cfg.rescale_idx) == "derived"
    assert mine_cfg.rescale_idx == theirs_cfg.rescale_idx == {"x_scale": 0, "t_scale": 1, "T": 2}
    constants = drives.constants_in_cell_units(typed.compiled, mine_cfg.units_dict)
    assert constants["k_B"] == pytest.approx(theirs_cfg.k_b_cell, rel=1e-12)
    generator = torch.Generator().manual_seed(2)
    nd = _uniform(_box(_BUILT_IN, "master_tier1.txt")[0], _ROWS, generator)
    dims = _uniform(_box(_BUILT_IN, "master_tier1.txt")[1], _ROWS, generator)
    settings, component = _entrained()
    rescale, builtin_nd = _columns(dims, theirs_cfg.rescale_params, _F64), _columns(nd, theirs_cfg.params_dict, _F64)
    simulated = derived.to_sim_rescale(builtin_nd, rescale, theirs_cfg.rescale_idx, theirs_cfg.nd_idx,
                                       theirs_cfg.k_b_cell)
    driving = torch.tensor([[settings[name] for name in theirs_cfg.forcing_idx]], dtype=_F64).expand(_ROWS, -1)
    for clk in _drive_clocks(theirs_cfg, dims["t_scale"]):
        times = clk.drive_times(_F64)
        got = drives.entry_drive(typed.compiled, [component], _columns(nd, mine_cfg.params_dict, _F64), mine_cfg.nd_idx,
                                 rescale, mine_cfg.rescale_idx, constants, times, tokens=mine_cfg.units_dict)
        want = forcing.build_nondim_sin_force_tensor(driving, None, simulated, theirs_cfg.forcing_idx,
                                                     theirs_cfg.sim_rescale_idx, t_dim=times)
        assert got.shape == want.shape == (_ROWS, 1, clk.n_fine)
        torch.testing.assert_close(got, want, rtol=1e-12, atol=0.0)
        assert float(got.abs().max()) > 0.0


def test_a_short_run_matches_the_built_in(typed):
    """Through gen_obs on the record clock, as a simulated observation is made, 8 rows of 0.2 s at the master_spont
    cell, every row from the cell's initial conditions, trace x as the built-in traces it, within 1e-8 relatively, with
    the same seed, on the CPU in float64: undriven, each model handed a zero drive as wide as it reads one, and driven
    by the master_entrained drive, built at the typed model's entry point and by today's builder for the built-in. The
    drive is felt: the driven traces are not the undriven ones."""
    rows = 8
    theirs_cfg = _config("NADROWSKI", _BUILT_IN, "master.txt", "master_spont.txt", batch=rows)
    mine_cfg = _config(_NAME, _FOLDER, "master.txt", "master_spont.txt", batch=rows)
    assert torch.equal(mine_cfg.inits_tensor, theirs_cfg.inits_tensor)
    assert mine_cfg.rescale_params == theirs_cfg.rescale_params, "the two cells' dimensional values differ"
    rescale = torch.tensor([[value for value, _limits in theirs_cfg.rescale_params.values()]], dtype=_F64)
    rescale = rescale.expand(rows, -1)
    t_scale = float(rescale[0, theirs_cfg.rescale_idx["t_scale"]])
    t_obs = 0.2 * theirs_cfg.get_unit_conversion_factor("s")           # 0.2 s in the cell's time unit
    n_obs = int((t_obs / t_scale) / (theirs_cfg.dt_exp / t_scale))     # the frames, as the observation counts them
    clk = clock.frame_clock(theirs_cfg.dt_exp, t_scale, n_obs, theirs_cfg.dt_nd_min, theirs_cfg.steady_idx,
                            config.CHUNK_LEN)
    times = clk.drive_times(_F64)
    settings, component = _entrained()
    driving = torch.tensor([[settings[name] for name in theirs_cfg.forcing_idx]], dtype=_F64).expand(rows, -1)
    driven = {
        "NADROWSKI": forcing.build_nondim_sin_force_tensor(driving, None, rescale, theirs_cfg.forcing_idx,
                                                           theirs_cfg.sim_rescale_idx, t_dim=times),
        _NAME: drives.entry_drive(typed.compiled, [component], mine_cfg.params_tensor.expand(rows, -1),
                                  mine_cfg.nd_idx, rescale, mine_cfg.rescale_idx,
                                  drives.constants_in_cell_units(typed.compiled, mine_cfg.units_dict), times),
    }
    traces = {}
    for model, cfg in (("NADROWSKI", theirs_cfg), (_NAME, mine_cfg)):
        nd, inits = cfg.params_tensor.expand(rows, -1), cfg.inits_tensor.expand(rows, -1)
        width = forcing.n_force_channels(model, cfg.forcing_idx, inits.shape[-1])
        for what, drive in (("undriven", torch.zeros((1, width, clk.n_fine), dtype=_F64)), ("driven", driven[model])):
            with seeded(11, _CPU):                  # seeded and given back, so no later test sees the seed
                traces[model, what] = pipeline.gen_obs(model, nd, clk.grid(_F64), inits, drive, clk.n_segments,
                                                       clk.n_transient, state_dep_drift=cfg.state_dep_drift,
                                                       batch_size=rows, var_idx=0, dtype=_F64, device=_CPU, clock=clk)
    for what in ("undriven", "driven"):
        got, want = traces[_NAME, what], traces["NADROWSKI", what]
        assert got.shape == want.shape == (1, rows, clk.n_fine - clk.n_transient), what
        torch.testing.assert_close(got, want, rtol=1e-8, atol=0.0)
    assert not torch.allclose(traces["NADROWSKI", "driven"], traces["NADROWSKI", "undriven"], rtol=1e-3, atol=1e-3)
