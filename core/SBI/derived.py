"""Tier-1 physical consistency: f_scale derived from the gating-spring energy.

THE BUG THIS FIXES, AND IT IS A BUG RATHER THAN A NARROWING. The box samples the gating-spring energy
TWICE and never requires the two copies to agree:

  * once through the ND block, as ``N * beta`` (beta is the ND gating-spring energy in units of k_B T);
  * once through the rescale block, as ``f_scale * x_scale`` (a force scale times a length scale, i.e.
    an energy).

Their ratio IS an implied bath temperature, and nothing constrained it. Measured over 1.13M real
training rows, the implied T spans 14 / 80 / 286 / 939 / 6292 K at the 5/25/50/75/95th
percentiles -- the median is room temperature, so this is a VARIANCE problem, not a bias one -- and
only **2.27%** of rows land in 280-310 K. A multi-day training run spent ~97.7% of its budget on
configurations whose two copies of one energy disagree by orders of magnitude.

    f_scale = N * beta * k_B * T / x_scale

WHY f_scale AND NEVER beta. ``beta`` is a DRIFT parameter and the prior's stability screen operates on
the ND block alone. Deriving beta would make the ND block depend on the rescale block and contaminate
that screen -- every ND group would have to be re-swept. Deriving f_scale confines the change to the
3-D rescale block and leaves all ten ND groups sampled exactly as they are today. The
nondimensionalisation itself is untouched: T is not one of the four scales, the model never
sees it, and only the prior-sampling layer knows it exists.

HOW IT IS WIRED, and the shape was chosen to keep the prior a product of INDEPENDENTS. The inferred
parameter is ``T``, not ``f_scale``: the bounds file declares ``T in (lo, hi)`` in the column f_scale
used to occupy, so the prior keeps a proper 13-D density (making f_scale a deterministic function of
the other twelve would make that density singular, and SBC/TARP/NPE all need it non-degenerate).
``f_scale`` is then derived where a drive is built: the typed model's entry point declares its scale as the
derived ``n*beta*k_B*T/x_scale`` (core/drives.py, ``entry_scale``), reading n and beta by name and T from its own
column of the box, which stays a temperature. A drive builder handed that index, which names T and no f_scale,
raises a RuntimeError rather than drive at a wrong amplitude (core/forcing.py, ``require_simulator_index``).

⚠ TWO HAZARDS, both real:
  1. The derived f_scale reaches ~1e4 pN. Any feasibility guard must read the DERIVED value. This is a
     real change to the training distribution, not a relabelling.
  2. T enters the simulation only through the derived force scale. In a spontaneous recording it has no
     effect at all. In a driven recording it sets the non-dimensional drive amplitude -- the drive's physical
     amplitude, a setting of the recording's condition, divided by the derived force scale -- so the driven trace
     depends on it and the data inform it. Its prior is narrow, so it may be only weakly informed. It
     stays in the calibration verdict and the joint coverage test like every other inferred parameter, and it is
     reported as an assumed input, not as a measured one.
"""
# The inferred parameter that replaces f_scale in the bounds file. A bounds file declaring this in
# the rescale section opts the whole run into the tier-1 constraint; one declaring f_scale does not.
TEMPERATURE_PARAM = "T"


def uses_derived_f_scale(rescale_idx: dict) -> bool:
    """True when this box declares T instead of f_scale, i.e. tier 1 is ON for this run."""
    return TEMPERATURE_PARAM in rescale_idx and "f_scale" not in rescale_idx
