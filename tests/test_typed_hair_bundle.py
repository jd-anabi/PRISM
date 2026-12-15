"""The typed three-variable hair-bundle model, HAIRBUNDLEGATINGSPRING3D: a model of one's own written with named
intermediates, an entry point and a constant.

WHAT THIS LOCKS DOWN
    * Its model file loads and registers with every part it declares: the bundle x and the motor xa, each starting at
      a whole number from 0 to 9 drawn at random, and the channels' variable c, starting at 0; the channels' energy
      factor a, their open probability p and the gating-spring extension x_gs; the one entry point F, a force divided
      by the box's f_scale, for which the force the bath temperature implies stands in; and Boltzmann's constant. Its
      parameters are named as its master box names them, in the order the compiler finds them, and it admits the
      corrected step.
    * Its equations give the numbers recorded here: its intermediates, drifts, noise strengths and noise amplitudes,
      at two fixed states, two fixed rows of parameters and a fixed drive, in double precision on the processor. The
      kernel's suites check the kernel against the plain stepping of the same file, so an edit of the file's equations
      would move both together: this is the one check of the equations apart from their own file.

Nothing here writes a file. The model is registered from its file as the window and the command line register every
model of one's own, and the models this module registered are taken out again at its end. Parameter inference refuses
the model, as it refuses every model with a drive. Its arithmetic is checked against the plain stepping, the kernel's
small reference, by the kernel's own suites.
"""
import pytest
import sympy
import torch

from core import config, registry
from core.Helpers import file_manager, model_store
from core.Models import stepping

_NAME = "HAIRBUNDLEGATINGSPRING3D"
_FOLDER = _NAME.lower()                      # the folder of its bounds, its cells and its units
# The order the compiler finds the parameters in: first appearance in the variables' texts, each drift and then its
# noise, in declared order, and then in the intermediates', so delta_E, which only the first intermediate names, comes
# last.
_ORDER = ["k", "n", "beta", "f_max", "s", "lam", "temp", "tau", "tau_c", "delta_E"]
_DRAWN = {"draw": "whole", "lo": 0, "hi": 9}  # x's start and xa's: a whole number from 0 to 9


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


def test_the_typed_model_loads_with_its_parts(typed):
    """The model file loads and registers under the model's name with every part it declares: the variables x, xa and
    c, x and xa each starting at a whole number from 0 to 9 drawn at random and c at 0; the intermediates a, p and
    x_gs; the parameters, named exactly as its master box names them, in the order the compiler finds them; the one
    entry point F, whose drive is a force divided by the box's f_scale or, on a box that declares the bath temperature T
    in kelvin instead, by n*beta*k_B*T/x_scale; and Boltzmann's constant, in SI. Its noise depends on the state, the
    channels' reading their open probability, but no variable's noise on that variable itself, so it admits the
    corrected step. The model builder opens it read-only, naming its random starts with its other parts, and parameter
    inference refuses it, as it refuses every model with a drive."""
    compiled = typed.compiled
    assert _NAME in config.VALID_MODELS and typed.spec_path == config.model_file(_NAME)
    assert compiled.var_names == ["x", "xa", "c"] and typed.n_vars == 3
    assert [v["init"] for v in typed.variables] == [_DRAWN, _DRAWN, 0]
    assert model_store.builder_view(typed.spec_path)[1] == (
        "This model uses random starts, named intermediates, entry points and constants, which the model builder "
        "cannot show yet. It is open read-only, so that a save cannot drop them.")
    assert compiled.intermediate_names == ["a", "p", "x_gs"]
    assert compiled.param_names == _ORDER and typed.labels == _ORDER
    assert sorted(compiled.param_names) == sorted(_box(_FOLDER)[0]), "not its master box's parameter names"
    (entry,) = compiled.entry_points
    assert (entry.name, entry.unit, entry.scale, entry.inputs) == ("F", "N", "f_scale", {"T": "K"})
    n, beta, k_b, temperature, x_scale = sympy.symbols("n beta k_B T x_scale")
    assert entry.derived == n * beta * k_b * temperature / x_scale, entry.derived
    assert compiled.constants == {"k_B": (1.380649e-23, "J/K")}
    assert compiled.state_dep_noise and not compiled.self_dependent_noise and typed.state_dep_drift
    assert registry.user_model_has_forcing(_NAME) and not registry.is_sbi_user_model(_NAME)


def test_the_typed_models_equations_give_their_recorded_numbers(typed):
    """The model file's equations, held by their numbers: at two states, two rows of parameters (the file's values,
    then others inside its box) and a drive of the entry point F, the plain stepping evaluates the intermediates a, p
    and x_gs, the drifts of x, xa and c, their noise strengths D and their noise amplitudes sqrt(2 D), in double
    precision on the processor, to the numbers written here. They were computed from the model file at commit 630a2ef0;
    a deliberate change to the model's equations computes them again. A change of any coefficient fails it, since the
    kernel's own checks compare the kernel with the stepping of the same file and would move with it."""
    # k, n, beta, f_max, s, lam, temp, tau, tau_c, delta_E: the compiler's order, which the first test holds
    params = torch.tensor([[0.8, 50.0, 14.1, 1.32, 0.95, 3.57, 1.5, 0.027, 0.268, 10.0],
                           [1.7, 120.0, 3.2, 4.5, 0.4, 9.0, 0.7, 0.31, 1.9, 2.5]], dtype=torch.float64)
    state = torch.tensor([[-0.11, -1.32, 0.5], [0.8, 0.35, 0.2]], dtype=torch.float64)       # x, xa, c
    drive = torch.tensor([[0.25], [-0.6]], dtype=torch.float64)                               # F
    recorded = {
        "intermediates": [[25393403.66416218, 0.5027499722711687, 0.7072500277288314],
                          [60.34028759736195, 0.06537533342557268, 0.3846246665744274]],
        "drift": [[-0.36925002772883136, 0.003991604405835105, 0.10185082485809956],
                  [-2.3446246665744273, -0.4172639259361747, -0.4342731179820237]],
        "strength": [[0.0014184397163120568, 0.0005959830740806962, 1.8380788282818137],
                     [0.0026041666666666665, 0.00020254629629629626, 0.010067001256471468]],
        "amplitude": [[0.05326236412913075, 0.034524862753693784, 1.917330867785638],
                      [0.07216878364870322, 0.02012691214748533, 0.1418943357324137]],
    }
    found = stepping.evaluate(typed.compiled, state, params, drive)
    for part, numbers in recorded.items():
        torch.testing.assert_close(getattr(found, part), torch.tensor(numbers, dtype=torch.float64), rtol=1e-12,
                                   atol=0.0, msg=lambda said, part=part: f"{part}: {said}")
