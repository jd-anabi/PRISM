"""The plain stepping of a typed model: its drifts and noise amplitudes evaluated by closures of its expressions, in eager
torch, and stepped one fine step at a time on unit normals handed in. It is the fused simulator's reference, against
which the kernel's steps and its printed functions are checked, and the integration the model builder runs before it
saves a model.

THE FORMS are those the fused simulator computes (core/Models/cuda_model.py prints the same): each expression of the
model with every intermediate whose value is a number written into its readers, where sympy may merge it into a run of
numbers beside it; each compiled by ``user_model.compile_expression`` and evaluated over the state's, the parameters' and
the drive's columns, each made contiguous (on the processor torch takes a power of an exponent within float32's rounding
of 2, 3 or -2, but not exactly it, by its base's layout, and a contiguous base takes the rule the card applies whatever
the layout, which the printer follows). The intermediates are evaluated in their declared order. A model without entry
points adds each variable's drive after its drift; a model with entry points reads each entry point's drive where the
drifts name it, and anchors a drift that is a number to the state with + 0. The noise law is g = sqrt(2 D + 0), and
sqrt(max(2 D + 0, 0)) for a model whose noise reads its state, NaN kept; a strength that is a number is doubled as Python
float arithmetic, in double, and rounded once where it meets the state.

THE STEPS, in the kernel's order of operations:
    plain      x' = (x + f dt) + (g dW) sqdt
    corrected  e0 = (g dW) sqdt;  xp = (x + f dt) + e0;  x' = (x + (0.5 (f + f_end)) dt) + 0.5 (e0 + (g_end dW) sqdt)
with f and g the drift and the noise amplitude at x under the drive at the step's start, and f_end and g_end the same at
xp under the drive at its end. The step and its square root are taken in double and each rounded once to the state's
dtype, one value or one for each row. A model whose noise names its own variable keeps the plain step, since averaging
such a noise over a step integrates another equation than the one typed: the corrected step asked of one is a
ValueError, as the kernel's build refuses it.

PRECISION. Everything is computed in the state's dtype, on its device: the parameters, the normals and the drive are
taken there first. Each operation rounds once, in the order above, so in single precision the kernel compiled without
contraction into fused multiply-adds steps as this does, to the bit, on the card; compiled with the contraction, as every
call's kernel is, it rounds otherwise by float32's rounding. In double precision it is the model builder's check.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import sympy
import torch

from core.Models.user_model import CompiledUserModel, compile_expression


class Evaluation(NamedTuple):
    """What a model's expressions give at one point of each row, each ``(rows, ...)`` in the state's dtype: each
    intermediate (a number's value as a column), each drift (the drive added or read), each noise strength D as typed,
    and each noise amplitude g."""
    intermediates: torch.Tensor
    drift: torch.Tensor
    strength: torch.Tensor
    amplitude: torch.Tensor


@dataclass(frozen=True)
class _Forms:
    """A model's closures in the forms the fused simulator computes, compiled once for every step they serve."""
    compiled: CompiledUserModel
    intermediates: tuple
    drifts: tuple                  # (closure, whether the drift is a number) for each variable
    noises: tuple


def _forms(compiled: CompiledUserModel) -> _Forms:
    """``compiled``'s closures: each intermediate whose value is a number written into its readers, as the kernel's
    printer writes it, and each expression compiled over the layout every expression of the model reads, (*states,
    *params, *entries, *intermediates)."""
    numbers: dict = {}
    for name, expr in zip(compiled.intermediate_names, compiled.intermediate_exprs):
        folded = expr.xreplace(numbers)
        if folded.is_number:
            numbers[sympy.Symbol(name)] = folded
    layout = compiled.var_names + compiled.param_names + compiled.entry_names + compiled.intermediate_names
    inters = tuple(compile_expression(expr.xreplace(numbers), layout, f"Intermediate '{name}'")
                   for name, expr in zip(compiled.intermediate_names, compiled.intermediate_exprs))
    drifts = []
    for name, expr in zip(compiled.var_names, compiled.drift_exprs):
        folded = expr.xreplace(numbers)
        drifts.append((compile_expression(folded, layout, f"d{name}/dt"), bool(folded.is_number)))
    noises = tuple(compile_expression(expr.xreplace(numbers), layout, f"D of {name}")
                   for name, expr in zip(compiled.var_names, compiled.diff_exprs))
    return _Forms(compiled, inters, tuple(drifts), noises)


def _check_step(compiled: CompiledUserModel, corrected: bool) -> None:
    """A ValueError for ``corrected`` on a model that keeps the plain step."""
    if corrected and compiled.self_dependent_noise:
        raise ValueError("This model keeps the plain step: some variable's noise names that variable, and averaging such "
                         "a noise over a step integrates another equation than the one typed. Step it with "
                         "corrected=False.")


def _rows(compiled: CompiledUserModel, state: torch.Tensor) -> int:
    """The rows of ``state``, a ValueError unless it is (rows, the model's variables)."""
    n_vars = len(compiled.var_names)
    if state.dim() != 2 or state.shape[1] != n_vars:
        raise ValueError(f"The state is (rows, {n_vars}), one column for each of {compiled.var_names}; got "
                         f"{tuple(state.shape)}.")
    return int(state.shape[0])


def _taken(tensor: torch.Tensor, like: torch.Tensor, shape: tuple, what: str) -> torch.Tensor:
    """``tensor`` in ``like``'s dtype and on its device, a ValueError unless its shape is ``shape``."""
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{what} is {tuple(shape)}; got {tuple(tensor.shape)}.")
    return tensor.to(dtype=like.dtype, device=like.device)


def _params(compiled: CompiledUserModel, params: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    return _taken(params, state, (state.shape[0], len(compiled.param_names)),
                  f"The parameters, one column for each of {compiled.param_names},")


def _step_tensors(dt, rows: int, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The step and its square root as ``(rows, 1)`` tensors of ``like``'s dtype and device: ``dt``, a float or a tensor
    of one value or of one value for each row, taken in double, its root taken in double, each rounded once."""
    d = (dt.to(dtype=torch.float64) if torch.is_tensor(dt)
         else torch.tensor(float(dt), dtype=torch.float64)).reshape(-1, 1)
    if d.shape[0] not in (1, rows):
        raise ValueError(f"A step for {d.shape[0]} rows cannot serve {rows} rows.")
    d = d.expand(rows, 1)
    return (d.to(dtype=like.dtype, device=like.device).contiguous(),
            torch.sqrt(d).to(dtype=like.dtype, device=like.device).contiguous())


def _at(forms: _Forms, state: torch.Tensor, params: torch.Tensor, drive: torch.Tensor):
    """The arguments with every intermediate, the drift, the noise strengths as the closures give them, and the noise
    amplitude, at ``state`` under ``drive`` (rows, drive channels)."""
    compiled = forms.compiled
    columns = [state[:, j] for j in range(len(compiled.var_names))]
    columns += [params[:, k] for k in range(len(compiled.param_names))]
    columns += [drive[:, k] for k in range(len(compiled.entry_points))]
    args = tuple(column.contiguous() for column in columns)
    for fn in forms.intermediates:
        args = args + (fn(args),)
    zeros = torch.zeros_like(state[:, 0])
    drift = []
    for j, (fn, number) in enumerate(forms.drifts):
        value = fn(args)
        if compiled.implicit_drive:
            value = value + drive[:, j]
        elif number:
            value = value + zeros
        drift.append(value)
    strengths = [fn(args) for fn in forms.noises]
    amplitude = []
    for d in strengths:
        two_d = 2.0 * d + zeros
        amplitude.append(torch.sqrt(torch.clamp(two_d, min=0.0)) if compiled.state_dep_noise else torch.sqrt(two_d))
    return args, torch.stack(drift, dim=1), strengths, torch.stack(amplitude, dim=-1)


def _column(value, like: torch.Tensor) -> torch.Tensor:
    """A closure's value as a column of ``like``'s rows, dtype and device: a number rounded once to the dtype."""
    if torch.is_tensor(value):
        return value.expand(like.shape[0])
    return torch.full((like.shape[0],), float(value), dtype=like.dtype, device=like.device)


def _drive(compiled: CompiledUserModel, drive, state: torch.Tensor, points: int) -> torch.Tensor:
    """``drive`` as (rows, drive channels, ``points``) in the state's dtype and device, zeros when it is None."""
    shape = (state.shape[0], compiled.n_drive_channels, points)
    if drive is None:
        return torch.zeros(shape, dtype=state.dtype, device=state.device)
    return _taken(drive, state, shape, "The drive, (rows, drive channels, points),")


def evaluate(compiled: CompiledUserModel, state: torch.Tensor, params: torch.Tensor,
             drive: torch.Tensor | None) -> Evaluation:
    """``compiled``'s intermediates, drifts, noise strengths and noise amplitudes at ``state`` (rows, variables), with
    the parameters ``params`` (rows, parameters) and the drive ``drive`` (rows, drive channels; zeros when None), in the
    forms the module's docstring gives, in the state's dtype and on its device."""
    _rows(compiled, state)
    params = _params(compiled, params, state)
    drive = _drive(compiled, None if drive is None else drive.unsqueeze(-1), state, 1)[:, :, 0]
    args, drift, strengths, amplitude = _at(_forms(compiled), state, params, drive)
    n_inter = len(compiled.intermediate_names)
    inter = (torch.stack([_column(value, state) for value in args[len(args) - n_inter:]], dim=1) if n_inter
             else state.new_zeros((state.shape[0], 0)))
    return Evaluation(inter, drift, torch.stack([_column(d, state) for d in strengths], dim=1), amplitude)


def _stepped(forms: _Forms, state: torch.Tensor, params: torch.Tensor, normals: torch.Tensor, dt: torch.Tensor,
             sqrt_dt: torch.Tensor, now: torch.Tensor, end: torch.Tensor, corrected: bool) -> torch.Tensor:
    """One step of ``state`` on ``normals``, the drive ``now`` at its start and ``end`` at its end."""
    _, drift, _, g = _at(forms, state, params, now)
    if not corrected:
        return state + drift * dt + g * normals * sqrt_dt
    e0 = g * normals * sqrt_dt
    predicted = state + drift * dt + e0
    _, drift_end, _, g_end = _at(forms, predicted, params, end)
    return state + 0.5 * (drift + drift_end) * dt + 0.5 * (e0 + g_end * normals * sqrt_dt)


def step(compiled: CompiledUserModel, state: torch.Tensor, params: torch.Tensor, normals: torch.Tensor, dt,
         drive: torch.Tensor | None, *, corrected: bool) -> torch.Tensor:
    """One fine step of ``compiled`` from ``state`` (rows, variables), with the parameters ``params`` (rows,
    parameters), on the unit normals ``normals`` (rows, variables), of ``dt`` (a float, or a tensor of one value for
    each row), under ``drive`` (rows, drive channels, 2: the drive at the step's start and at its end, the plain step
    reading the start alone; zeros when None): the corrected step or the plain one, as the module's docstring gives
    them, in the state's dtype. A ValueError for the corrected step on a model that keeps the plain step, and for
    arguments of other shapes."""
    _check_step(compiled, corrected)
    rows = _rows(compiled, state)
    params = _params(compiled, params, state)
    normals = _taken(normals, state, tuple(state.shape), "The normals, one for each row and variable,")
    drive = _drive(compiled, drive, state, 2)
    dt, sqrt_dt = _step_tensors(dt, rows, state)
    return _stepped(_forms(compiled), state, params, normals, dt, sqrt_dt, drive[:, :, 0], drive[:, :, 1], corrected)


def integrate(compiled: CompiledUserModel, inits: torch.Tensor, params: torch.Tensor, n_steps: int, dt, *,
              normals: torch.Tensor, drive: torch.Tensor | None = None, corrected: bool) -> torch.Tensor:
    """The whole path of ``n_steps`` fine steps of ``compiled`` from ``inits`` (rows, variables), with the parameters
    ``params`` (rows, parameters), each step of ``dt`` (a float, or a tensor of one value for each row), step j on the
    unit normals ``normals[j]`` (``normals`` is (n_steps, rows, variables)) under the drive at fine points j and j + 1
    (``drive`` is (rows, drive channels, n_steps + 1); zeros when None), each step as ``step`` takes it. Returns (rows,
    variables, n_steps + 1): the starts, then the state after each step, in the starts' dtype. A ValueError as
    ``step`` raises one."""
    _check_step(compiled, corrected)
    rows = _rows(compiled, inits)
    n_steps = int(n_steps)
    params = _params(compiled, params, inits)
    normals = _taken(normals, inits, (n_steps, *inits.shape), "The normals, (steps, rows, variables),")
    drive = _drive(compiled, drive, inits, n_steps + 1)
    dt, sqrt_dt = _step_tensors(dt, rows, inits)
    forms = _forms(compiled)
    path, state = [inits], inits
    for j in range(n_steps):
        state = _stepped(forms, state, params, normals[j], dt, sqrt_dt, drive[:, :, j], drive[:, :, j + 1], corrected)
        path.append(state)
    return torch.stack(path, dim=-1)
