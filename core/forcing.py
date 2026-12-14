"""Time-driven external forcing tensors, built for one carrier shape at a time.

``build_nondim_force_tensor`` builds four carrier shapes. Every kind follows the same recipe: build F_dim on the
dimensional time grid, then nondimensionalize as F_nd = (F_dim - f_offset) / f_scale with the identical rescale logic
(f_scale/f_offset from the rescale block if present, else Hopf-style f_scale = x_scale / t_scale). An
index that names T and no f_scale -- a tier-1 box's inferred index -- raises RuntimeError instead
(``require_simulator_index``).

Kept light on purpose (torch, numpy, the helpers and ``core.SBI.derived``, which imports only torch;
no sbi import) so the GUI and headless tests can import it without pulling the SBI stack.
"""
import numpy as np
import torch

from core.Helpers import helpers
from core.SBI import derived as _derived

FORCE_KINDS = ("sin", "step", "triangular", "exponential")

# Forcing parameter names per kind (the <name>_<var> suffix convention is applied by the caller).
FORCING_PARAM_NAMES = {
    "sin":         ("amp", "freq", "phase", "offset"),
    "triangular":  ("amp", "freq", "phase", "offset"),
    "step":        ("amp", "t0", "offset"),
    "exponential": ("amp", "tau", "offset"),
}


def zero_force(batch: int, n_channels: int, n_steps: int, dtype, device) -> torch.Tensor:
    """A driveless force tensor that costs ``batch x n_channels`` elements instead of ``x n_steps``.

    Every consumer only ever READS ``force[:, ch, t]``, so a stride-0 expansion along time is
    indistinguishable from a materialised block of zeros (an end-to-end run of the earlier simulator
    was bit-identical through it, its peak 2.29 -> 1.82 GiB): a materialised block at a full-size
    geometry is ~2.3 GiB a run, to hold nothing but zeros.

    ⚠ The result is a VIEW with a zero stride: it must never be written into. Every hand-built force
    that IS written builds its own real tensor and does
    not come through here. Slicing (``[s:e]``, ``[:, :, a:b]``) is fine and stays expanded.
    """
    return torch.zeros((batch, n_channels, 1), dtype=dtype, device=device).expand(batch, n_channels, n_steps)


def require_simulator_index(rescale_idx: dict) -> None:
    """Raise RuntimeError when ``rescale_idx`` names T and no f_scale: a tier-1 box's INFERRED index.

    Temperature stands in the force scale's column there, so a builder reading that index would find
    no f_scale and drive at the Hopf-style x_scale / t_scale -- a wrong amplitude, and no error. The
    caller has passed the wrong index, a programming error, so this is a plain RuntimeError and never
    a refusal, raised before anything is built or simulated. An index that names f_scale, or neither
    name (Hopf-style), passes.
    """
    if _derived.uses_derived_f_scale(rescale_idx):
        raise RuntimeError(
            f"This rescale index names 'T' and no 'f_scale' ({dict(rescale_idx)}): temperature stands in "
            f"the force scale's column, and the force scale must be derived as "
            f"f_scale = N * beta * k_B * T / x_scale before a drive is built. Pass the simulator's rescale "
            f"block and index (core.SBI.derived.to_sim_rescale and the configuration's sim_rescale_idx), "
            f"not the inferred ones.")


def build_nondim_force_tensor(
    forcing_params: torch.Tensor,
    t_nd: torch.Tensor,
    rescale_params: torch.Tensor,
    forcing_idx: dict,
    rescale_idx: dict,
    kind: str = "sin",
    *,
    exp_sign: float = 1.0,
    name_suffix: str = "",
    t_dim: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Build a batch of non-dimensional force tensors for one carrier ``kind``.

    Carriers (all built in dimensional time t_dim, then nondimensionalized):
        sin         : amp * sin(2*pi*freq*t_dim + phase) + offset
        triangular  : amp * (2/pi) * asin(sin(2*pi*freq*t_dim + phase)) + offset
        step        : offset + amp * (t_dim >= t0)
        exponential : amp * exp(exp_sign * t_dim / tau) + offset      (exp_sign = +1 grow / -1 decay)

    :param forcing_params: forcing parameter values, shape (batch, n_forcing).
    :param t_nd: non-dimensional time vector, shape (T,).
    :param rescale_params: rescaling parameter values, shape (batch, n_rescale).
    :param forcing_idx: maps forcing param names to columns of forcing_params. Parameter names are
                        looked up with ``name_suffix`` appended.
                        For kind="sin" with no suffix, an "amp_y" entry builds the legacy second (Hopf)
                        channel sharing freq/phase/offset.
    :param rescale_idx: maps rescale param names to columns of rescale_params. If it names neither
                        "f_scale" nor "T", f_scale = x_scale / t_scale and f_offset = 0 (Hopf-style
                        nondim). One that names "T" and no "f_scale" raises RuntimeError
                        (``require_simulator_index``).
    :param kind: one of FORCE_KINDS.
    :param exp_sign: +1.0 or -1.0; the exponential's grow/decay sign (spec metadata, not a parameter).
    :param name_suffix: appended to every forcing param name before the forcing_idx lookup.
    :param t_dim: the drive's physical time at every point, ``(T,)`` or ``(batch, T)``, counted from the
                  recording's first frame (``core.SBI.clock.FrameClock.drive_times``); each row's t_offset is
                  added here. When given, ``t_nd`` is not read (pass None); t_scale is still read for a
                  Hopf-style force scale. None builds the times from ``t_nd`` scaled by each row's t_scale.
    :return: non-dimensional force tensor, shape (batch, n_channels, T); n_channels = 2 only for the
             legacy un-suffixed sin + "amp_y" case, else 1.
    """
    require_simulator_index(rescale_idx)
    if kind not in FORCE_KINDS:
        raise ValueError(f"Unknown forcing kind '{kind}'. Valid: {FORCE_KINDS}.")

    def fp(name: str) -> torch.Tensor:
        key = name + name_suffix
        if key not in forcing_idx:
            raise KeyError(f"Forcing parameter '{key}' missing for kind '{kind}'.")
        return forcing_params[:, forcing_idx[key]].unsqueeze(1)          # (batch, 1)

    # rescale params as (batch, 1) -- identical logic to the original sinusoidal builder
    t_scale = rescale_params[:, rescale_idx["t_scale"]].unsqueeze(1)
    t_offset = rescale_params[:, rescale_idx["t_offset"]].unsqueeze(1) if "t_offset" in rescale_idx else 0.0
    if "f_scale" in rescale_idx:
        f_scale = rescale_params[:, rescale_idx["f_scale"]].unsqueeze(1)
        f_offset = (rescale_params[:, rescale_idx["f_offset"]].unsqueeze(1)
                    if "f_offset" in rescale_idx else torch.zeros_like(f_scale))
    else:
        # Hopf-style nondim: F_ND = F_dim / (l * omega_0) -> f_scale = x_scale / t_scale, f_offset = 0.
        x_scale = rescale_params[:, rescale_idx["x_scale"]].unsqueeze(1)
        f_scale = x_scale / t_scale
        f_offset = torch.zeros_like(f_scale)

    if t_dim is None:
        # nd -> dim time; (T,) -> (1, T) for broadcasting against (batch, 1)
        t_dim = helpers.rescale(t_nd.unsqueeze(0), t_scale, t_offset)    # (batch, T)
    else:
        t_dim = (t_dim if t_dim.dim() == 2 else t_dim.unsqueeze(0)) + t_offset   # (1 or batch, T)

    amp = fp("amp")
    offset = fp("offset")

    if kind in ("sin", "triangular"):
        freq = fp("freq")
        phase = fp("phase")
        sin_term = torch.sin(2 * np.pi * freq * t_dim + phase)           # (batch, T)
        if kind == "sin":
            carrier = sin_term
        else:
            carrier = (2.0 / np.pi) * torch.asin(sin_term)
        f_x_nd = (amp * carrier + offset - f_offset) / f_scale
        if kind == "sin" and not name_suffix and "amp_y" in forcing_idx:
            # Legacy second channel (ND Hopf): shares freq/phase/offset/f_scale/f_offset, own amplitude.
            amp_y = forcing_params[:, forcing_idx["amp_y"]].unsqueeze(1)
            f_y_nd = (amp_y * carrier + offset - f_offset) / f_scale
            return torch.stack([f_x_nd, f_y_nd], dim=1)                  # (batch, 2, T)
        return f_x_nd.unsqueeze(1)                                       # (batch, 1, T)

    if kind == "step":
        t0 = fp("t0")
        f_dim = offset + amp * (t_dim >= t0).to(t_dim.dtype)
    else:  # exponential
        tau = fp("tau")
        f_dim = amp * torch.exp(exp_sign * t_dim / tau) + offset
    return ((f_dim - f_offset) / f_scale).unsqueeze(1)                   # (batch, 1, T)
