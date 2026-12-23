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

ANY MODEL MAY DO THE SAME. The relation above is the hair bundle's, and its model file gives it: an entry point's scale
with the expression it is worked out by and that expression's inputs, each in its unit. A model may work any scale out of
any temperature, whatever it calls either, so what is said here of ``T`` holds for every input in kelvin of a scale the box
leaves to be worked out (``temperatures``), and for no other parameter.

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
import sympy

from core.Helpers import units

#: The hair bundle's force scale as its model file works it out, and the words its record has always given it in.
_HAIR_BUNDLE = (sympy.prod(sympy.symbols("n beta k_B T")) / sympy.Symbol("x_scale"),
                "f_scale = N * beta * k_B * T / x_scale")


def _in_use(rescale_idx: dict, entry_points) -> list:
    """The entry points whose scale is worked out on the box whose dimensional columns are ``rescale_idx`` (name ->
    column): the box does not range the scale itself, and ranges every input the model file works it out from."""
    return [entry for entry in entry_points
            if entry.derived is not None and entry.scale not in rescale_idx
            and all(name in rescale_idx for name in entry.inputs)]


def _warm(rescale_idx: dict, entry_points) -> list:
    """Those of ``_in_use`` that are worked out from a temperature, an input the model file gives in kelvin."""
    return [entry for entry in _in_use(rescale_idx, entry_points)
            if any(units.same_unit(unit, units.KELVIN) for unit in entry.inputs.values())]


def temperatures(rescale_idx: dict, entry_points) -> tuple:
    """The temperatures of the box whose dimensional columns are ``rescale_idx``, by name, in the box's order: each input
    in kelvin of a scale the box leaves to be worked out, by the model's own ``entry_points``
    (``core.Models.user_model.EntryPoint``). What a parameter is called says nothing: one named T that no such scale reads
    is no temperature."""
    found = {name for entry in _warm(rescale_idx, entry_points) for name, unit in entry.inputs.items()
             if units.same_unit(unit, units.KELVIN)}
    return tuple(name for name in rescale_idx if name in found)


def scale_words(temperature: str, rescale_idx: dict, entry_points) -> str:
    """What a sentence calls the scale that the box's ``temperature`` stands in for: "the force scale" for a force's
    f_scale, "the scale v_scale" for any other."""
    entry = next(one for one in _warm(rescale_idx, entry_points) if temperature in one.inputs)
    force = entry.scale == "f_scale" and units.dimension(entry.unit) == units.dimension("N")
    return "the force scale" if force else f"the scale {entry.scale}"


def uses_derived_f_scale(rescale_idx: dict, entry_points) -> bool:
    """Whether a scale of the box is worked out from a temperature it declares: tier 1 is ON for this run."""
    return bool(_warm(rescale_idx, entry_points))


def relation(rescale_idx: dict, entry_points) -> str:
    """How each scale of the box that a temperature sets is worked out, as a record says it: "f_scale = ..."."""
    return "; ".join(_HAIR_BUNDLE[1] if entry.scale == "f_scale" and entry.derived == _HAIR_BUNDLE[0]
                     else f"{entry.scale} = {entry.derived}" for entry in _warm(rescale_idx, entry_points))


def without_a_unit(rescale_idx: dict, entry_points, constants: dict, tokens) -> tuple:
    """The temperatures of the box whose scale the units file's ``tokens`` cannot give: the scale's own unit, or that of
    one of the model's ``constants`` (name -> (value, unit)) it is worked out with, needs a length, a time or a force they
    do not name, as Boltzmann's constant needs a force. () when every one can be worked out."""
    from core.refusals import Refusal
    lost = {}
    for entry in _warm(rescale_idx, entry_points):
        read = {str(symbol) for symbol in entry.derived.free_symbols}
        needed = [entry.unit, *(unit for name, (_value, unit) in constants.items() if name in read)]
        try:
            for unit in needed:
                units.cell_unit(unit, tuple(tokens))
        except Refusal:
            lost.update(dict.fromkeys(temperatures(rescale_idx, [entry])))
    return tuple(lost)
