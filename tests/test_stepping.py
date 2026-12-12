"""The plain stepping of a typed model (core/Models/stepping.py): the model's drifts and noise amplitudes stepped one fine
step at a time in eager torch, on unit normals handed in, the fused simulator's reference.

TODAY'S STEP. On the processor, in single precision, on the same unit normals and the same drive, the stepping's whole
path is today's solver's, bit for bit (its compiled plain step and its compiled corrected step, looped as today's solver
loops them, the step and its root made as it makes them): for the typed 3D model, at a step for each row, and for the
printer's synthetic model, which uses every function and every power of the grammar, in a region where its every
expression has a value. One step is the path's first step. Neither today's simulator nor the kernel takes the corrected
step on the synthetic model, whose noise names its own variable; the check takes it on a copy marked otherwise, so that
the corrected step's arithmetic is held over the whole grammar too. (On the card, torch's fuser contracts today's step
into fused multiply-adds, and the two part in the last bits; the kernel's suites hold the kernel to the stepping there.)
This is the last check against today's step, and it goes when today's simulator goes.

DOUBLE PRECISION. From each shipped cell of the typed 3D model, at its parameters and its starts, over a settling and
then frames on the record clock at the cell's time scale, driven by the cell's tone where it has one, in double
precision, every fine point is finite and every variable moves.

AND: the corrected step on a model whose noise names its own variable is a ValueError, as the kernel's build refuses it.

Nothing here writes a file or needs a card. The shipped typed models are registered from their files and taken out
again.
"""
import dataclasses
import math

import pytest
import torch

from core import config
from core.Helpers import file_manager
from core.Models import stepping, user_model
from core.Models.user_model import UserModel
from core.rng import seeded
from core.SBI import clock
from core.Solvers import sdeint
from tests._kernels import _TYPED, _params, shipped_models

_CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def specs():
    """The shipped typed models, registered from their files as the window and the command line register them (which
    builds today's compiled steps), and the printer's synthetic model. The models this registered are taken out again
    when the module ends."""
    with shipped_models() as found:
        yield found


def _todays_path(compiled, inits, params, n_steps: int, dt, drive, *, corrected: bool, seed: int):
    """Today's solver's path of ``compiled`` on the processor (its compiled corrected step or its compiled plain step,
    each looped as today's solver loops it, its normals drawn from torch's generator under ``seed``), and those normals:
    ((rows, variables, n_steps + 1), (n_steps, rows, variables))."""
    rows, n_vars = inits.shape
    model = UserModel(compiled, params.unbind(1), drive, batch_size=rows)
    solver = sdeint.Solver()
    run = solver.heun_compiled if corrected else solver.euler_compiled
    with seeded(seed, _CPU):
        path = run(model, inits, dt, n_steps + 1)
    with seeded(seed, _CPU):
        draw = torch.empty((rows, n_vars))
        normals = torch.stack([draw.normal_().clone() for _ in range(n_steps)])
    return path.permute(1, 2, 0), normals


def _with_todays_steps(compiled, *, corrected: bool):
    """``compiled`` with today's compiled steps built; for the corrected step, a copy marked as a model whose noise
    names no variable of its own, so that today's builder writes its corrected step and the stepping takes it."""
    if corrected:
        compiled = dataclasses.replace(compiled, self_dependent_noise=False)
    return dataclasses.replace(compiled, compiled_step_fn=user_model.build_compiled_step(compiled),
                               corrected_step_fn=user_model.build_corrected_step(compiled))


def _case(spec, name: str):
    """The geometry each model is stepped on, all float32 on the processor: (parameters, starts, the step, its count,
    the drive at every fine point). The typed 3D model: 256 rows at its file's values, from starts drawn in the region
    the kernel's checks draw them, 300 steps at a step for each row between 0.015 and 0.02, driven by a tone of
    an amplitude and a phase for each row; the synthetic model: 256 rows, each parameter drawn in its box, from starts
    between 1 and 2, 40 steps of 0.0005, driven at random on each variable's channel."""
    generator = torch.Generator().manual_seed(11)
    rows = 256
    if name == _TYPED:
        params = _params(spec, rows, _CPU)
        starts = torch.tensor([-1.0, -2.0, 0.0]) + torch.rand((rows, 3), generator=generator) * torch.tensor(
            [2.0, 2.0, 1.0])
        n_steps, dt = 300, torch.linspace(0.015, 0.02, rows, dtype=torch.float64)
        t = torch.arange(n_steps + 1, dtype=torch.float64) * 0.0175
        amplitude = torch.linspace(0.05, 0.3, rows, dtype=torch.float64).unsqueeze(1)
        phase = torch.linspace(0.0, 6.0, rows, dtype=torch.float64).unsqueeze(1)
        drive = (amplitude * torch.sin(2 * math.pi * 0.118 * t + phase)).to(torch.float32).unsqueeze(1)
    else:
        compiled = spec.compiled
        params = torch.stack([lo + (hi - lo) * torch.rand(rows, generator=generator) for lo, hi in spec.box], dim=1)
        starts = 1.0 + torch.rand((rows, len(compiled.var_names)), generator=generator)
        n_steps, dt = 40, 0.0005
        drive = 0.3 * torch.randn((rows, compiled.n_drive_channels, n_steps + 1), generator=generator)
    return params, starts, n_steps, dt, drive


@pytest.mark.parametrize("corrected", [False, True])
@pytest.mark.parametrize("name", [_TYPED, "SYNTHETIC"])
def test_the_stepping_equals_todays_compiled_step_bit_for_bit(specs, name, corrected):
    """On the processor, in single precision, on today's normals and the same drive, the stepping's whole path, the
    starts included, is today's solver's bit for bit, every point finite and every variable moving; and one step from
    the starts is the path's first step."""
    spec = specs[name]
    compiled = _with_todays_steps(spec.compiled, corrected=corrected)
    params, starts, n_steps, dt, drive = _case(spec, name)
    today, normals = _todays_path(compiled, starts, params, n_steps, dt, drive, corrected=corrected, seed=5)
    path = stepping.integrate(compiled, starts, params, n_steps, dt, normals=normals, drive=drive, corrected=corrected)
    assert path.shape == (starts.shape[0], len(compiled.var_names), n_steps + 1) and path.dtype == torch.float32
    assert torch.isfinite(today).all() and (today[:, :, -1] != today[:, :, 0]).all()
    assert torch.equal(path, today)
    one = stepping.step(compiled, starts, params, normals[0], dt, drive[:, :, :2], corrected=corrected)
    assert torch.equal(one, path[:, :, 1])


def _cell_drive(forcing: dict, rescale: dict, times: torch.Tensor) -> torch.Tensor:
    """A cell's tone at the entry point at ``times`` (ms), its amplitude, in pN, over the cell's force scale; nothing for a
    cell whose amplitude is 0."""
    if not forcing.get("amp"):
        return torch.zeros_like(times)
    angle = 2 * math.pi * forcing["freq"] * times + forcing["phase"]
    return (forcing["amp"] * torch.sin(angle) + forcing["offset"]) / rescale["f_scale"]


def test_a_float64_path_is_finite_on_the_shipped_cells(specs):
    """Each shipped cell of the typed 3D model, one row each, at the cell's parameters and from its starts, over the
    settling the window's boxes give (4,000 steps of 0.025) and then 200 frames of 1 ms at the cell's time scale, its
    tone at the entry point where it has one, in double precision on the corrected step the model takes: every fine
    point is finite and every variable moves, settled and recorded alike."""
    compiled = specs[_TYPED].compiled
    cells = sorted(config.cells_folder(_TYPED).glob("*.txt"))
    assert len(cells) == 4, cells
    read = [file_manager.parse_values_file(str(path)) for path in cells]
    assert len({rescale["t_scale"] for _, _, rescale, _ in read}) == 1
    params = torch.tensor([[nd[name] for name in compiled.param_names] for _, nd, _, _ in read], dtype=torch.float64)
    starts = torch.tensor([[inits[f"{name}_init"] for name in compiled.var_names] for inits, _, _, _ in read],
                          dtype=torch.float64)
    clk = clock.frame_clock(1.0, read[0][2]["t_scale"], 200, 0.025, 4000, config.CHUNK_LEN)
    n_recorded = clk.stride * (clk.n_points - 1)
    times = clk.drive_times(torch.float64)[:clk.n_transient + n_recorded + 1]
    drive = torch.stack([_cell_drive(forcing, rescale, times) for _, _, rescale, forcing in read]).unsqueeze(1)
    assert drive.abs().amax(dim=(1, 2)).tolist() == pytest.approx([0.2, 0.0, 0.0, 0.02], rel=1e-3), [
        path.name for path in cells]
    generator = torch.Generator().manual_seed(3)
    normals = torch.randn((clk.n_transient + n_recorded, len(cells), 3), generator=generator, dtype=torch.float64)
    corrected = not compiled.self_dependent_noise
    settled = stepping.integrate(compiled, starts, params, clk.n_transient, clk.transient_step,
                                 normals=normals[:clk.n_transient], drive=drive[:, :, :clk.n_transient + 1],
                                 corrected=corrected)
    recorded = stepping.integrate(compiled, settled[:, :, -1], params, n_recorded, clk.step,
                                  normals=normals[clk.n_transient:], drive=drive[:, :, clk.n_transient:],
                                  corrected=corrected)
    assert corrected and settled.dtype == recorded.dtype == torch.float64
    for path in (settled, recorded):
        assert torch.isfinite(path).all()
        assert (path.amax(dim=-1) > path.amin(dim=-1)).all()


def test_the_corrected_step_is_refused_where_a_noise_names_its_own_variable(specs):
    """The synthetic model's noise of x names x, so it keeps the plain step: asking the stepping for the corrected one
    is a ValueError, one step or a path, as the kernel's build refuses it; the plain step runs."""
    compiled = specs["SYNTHETIC"].compiled
    assert compiled.self_dependent_noise
    starts = torch.full((2, 2), 1.5)
    params = torch.ones((2, len(compiled.param_names)))
    normals = torch.zeros((1, 2, 2))
    with pytest.raises(ValueError, match="plain step"):
        stepping.step(compiled, starts, params, normals[0], 0.001, None, corrected=True)
    with pytest.raises(ValueError, match="plain step"):
        stepping.integrate(compiled, starts, params, 1, 0.001, normals=normals, corrected=True)
    assert torch.isfinite(stepping.integrate(compiled, starts, params, 1, 0.001, normals=normals,
                                             corrected=False)).all()
