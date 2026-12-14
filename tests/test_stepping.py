"""The plain stepping of a typed model (core/Models/stepping.py): the model's drifts and noise amplitudes stepped one fine
step at a time in eager torch, on unit normals handed in, the fused simulator's reference.

ONE STEP. On the processor, in single precision, on unit normals and a drive, the stepping's whole path, the starts
included, is finite and moves every variable, and one step from the starts is the path's first step, bit for bit: for
the typed 3D model, at a step for each row, and for the printer's synthetic model, which uses every function and every
power of the grammar, in a region where its every expression has a value. The kernel does not take the corrected step
on the synthetic model, whose noise names its own variable; the check takes it on a copy marked otherwise, so that the
corrected step's arithmetic is held over the whole grammar too. The kernel's suites hold the kernel to the stepping, on
the card and on the processor.

DOUBLE PRECISION. From each shipped cell of the typed 3D model, at its parameters and its starts, over a settling and
then frames on the record clock at the cell's time scale, driven by the cell's tone where it has one, in double
precision, every fine point is finite and every variable moves.

ORDER. With the noise off (every normal zero) and a drive that changes every step, the typed 3D model's corrected
step converges at order two and its plain step at order one.

AND: the corrected step on a model whose noise names its own variable is a ValueError, as the kernel's build refuses it.

Nothing here writes a file or needs a card. The shipped typed model is registered from its file and taken out again.
"""
import dataclasses
import math

import pytest
import torch

from core import config
from core.Helpers import file_manager
from core.Models import stepping
from core.rng import seeded
from core.SBI import clock
from tests._kernels import _TYPED, _params, shipped_models

_CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def specs():
    """The shipped typed model, registered from its file as the window and the command line register it, and the
    printer's synthetic model. The models this registered are taken out again when the module ends."""
    with shipped_models() as found:
        yield found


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
def test_one_step_is_the_paths_first_and_the_path_moves(specs, name, corrected):
    """On the processor, in single precision, on unit normals drawn under one seed and the same drive, the stepping's
    whole path, the starts included, is finite at every point and moves every variable, and one step from the starts
    is the path's first step, bit for bit. The synthetic model's noise names its own variable; its corrected step is
    taken on a copy marked otherwise, so that the corrected step's arithmetic is held over the whole grammar too."""
    spec = specs[name]
    compiled = dataclasses.replace(spec.compiled, self_dependent_noise=False) if corrected else spec.compiled
    params, starts, n_steps, dt, drive = _case(spec, name)
    with seeded(5, _CPU):
        draw = torch.empty(tuple(starts.shape))
        normals = torch.stack([draw.normal_().clone() for _ in range(n_steps)])
    path = stepping.integrate(compiled, starts, params, n_steps, dt, normals=normals, drive=drive, corrected=corrected)
    assert path.shape == (starts.shape[0], len(compiled.var_names), n_steps + 1) and path.dtype == torch.float32
    assert torch.equal(path[:, :, 0], starts)
    assert torch.isfinite(path).all() and (path[:, :, -1] != path[:, :, 0]).all()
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


def test_the_corrected_step_converges_at_order_two_with_the_noise_off(specs):
    """The typed 3D model stepped with the noise off (every normal zero) and a drive that changes every step, in double
    precision: the corrected step's error against the same rule at a step 32 times finer falls fourfold each time the
    step halves (order two), and the plain step's twofold (order one), so the check tells the two apart. A corrector
    that read the drive at the step's start twice, or no corrector at all, would fall twofold. The kernel takes the
    stepping's steps (tests/test_fused_kernel.py)."""
    spec = specs[_TYPED]
    compiled, rows = spec.compiled, 3
    params = _params(spec, rows, _CPU).double()
    starts = torch.tensor([[-0.11, -1.32, 0.5]], dtype=torch.float64).repeat(rows, 1)

    def observable(corrected: bool, m: int) -> torch.Tensor:
        n, h = 200 * m, 0.02 / m
        t = torch.arange(n + 1, dtype=torch.float64) * h
        drive = (0.2 * torch.sin(2.0 * t)).reshape(1, 1, n + 1).repeat(rows, compiled.n_drive_channels, 1)
        normals = torch.zeros((n, rows, len(compiled.var_names)), dtype=torch.float64)
        path = stepping.integrate(compiled, starts, params, n, h, normals=normals, drive=drive, corrected=corrected)
        return path[:, 0, ::m]

    for corrected, order in ((True, 4.0), (False, 2.0)):
        finest = observable(corrected, 32)
        errors = [float((observable(corrected, m) - finest).abs().max()) for m in (1, 2, 4)]
        ratios = [errors[0] / errors[1], errors[1] / errors[2]]
        assert all(0.8 * order < r < 1.2 * order for r in ratios), (corrected, errors, ratios, order)
