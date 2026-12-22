"""What the frame interval of an experiment does to a simulation's steps, and the sentences that say so.

A simulation's longest fine step is one frame over the model's longest time scale. Everything here follows from that one
quotient: a time scale so long that a simulation could not settle at those frames (``longest_time_scale``,
``too_slow``); a step coarse for the model (``coarse_step``); and a prior whose candidates were screened at other frames
than those a training records (``screened_at``, ``other_interval``). The model builder, the steps of the window that hold
ranges and a prior, the command line and a training's log say them in these words.

Every interval and time scale here is in seconds. Torch is not loaded: a page asks for a sentence before anything heavy
is imported, and ``longest_time_scale`` reads the two limits it needs of ``core.config`` when it is called.
"""
from core.refusals import Refusal

#: The frame interval a prior was screened at whose record says none: every prior was, before a record said it.
UNSAID_INTERVAL_S = 0.001
#: The most of the model's longest time scale one frame may be before the step it gives is said to be coarse.
COARSE_STEP = 0.1
#: How close to the longest time scale a time scale is that is not under it: a rounding of either.
_ROUNDING = 1e-9


def in_ms(seconds: float) -> str:
    """A time in milliseconds, as a sentence gives it."""
    return f"{1e3 * float(seconds):g} ms"


def longest_time_scale(frame_interval: float) -> float:
    """The time scale, in seconds, a model's longest has to be under at frames ``frame_interval`` seconds apart: at it, a
    simulation would take every step it has to settle, ``N_ND_MAX`` of them over ``TRANSIENT_ND_UNITS`` of the model's
    own time (``core.sim_config.SimConfig.steady_idx``)."""
    from core import config
    return config.N_ND_MAX * float(frame_interval) / config.TRANSIENT_ND_UNITS


def too_slow(longest: float, frame_interval: float) -> str:
    """That a model whose time scale reaches ``longest`` cannot be simulated at frames ``frame_interval`` apart, both in
    seconds, with what to do about it; "" when it can."""
    from core import config
    limit = longest_time_scale(frame_interval)
    if longest * (1 + _ROUNDING) < limit:
        return ""
    return (f"At frames {in_ms(frame_interval)} apart the upper limit of t_scale must be below {limit:g} s, and it is "
            f"{longest:g} s: a model that slow would settle for {config.N_ND_MAX:,} steps or more before its first frame, "
            f"and a simulation takes fewer. Lower that limit, or record at a longer frame interval.")


class TooSlow(Refusal):
    """A time scale too long to simulate at the frames of the experiment in use, under the bounds (``too_slow``)."""


def refuse_too_slow(longest: float, frame_interval: float) -> None:
    """Refuse, under the bounds, a time scale that reaches ``longest`` at frames ``frame_interval`` apart, both in
    seconds, when no simulation can settle at it."""
    trouble = too_slow(longest, frame_interval)
    if trouble:
        raise TooSlow(trouble, field="bounds")


def coarse_step(frame_interval: float, longest_time_scale: float) -> str:
    """That one frame of ``frame_interval`` is more than ``COARSE_STEP`` of the model's longest time scale, both in
    seconds, so that a simulation's longest step is coarse for it; "" when it is not."""
    if not longest_time_scale > 0 or frame_interval <= COARSE_STEP * longest_time_scale * (1 + _ROUNDING):
        return ""
    share = frame_interval / longest_time_scale
    return (f"One frame, {in_ms(frame_interval)}, is {share:.2g} of the model's longest time scale, "
            f"{in_ms(longest_time_scale)}, and a simulation's longest step is one frame: past {COARSE_STEP:g} of it, what is "
            f"simulated may differ from the model. Record at a shorter frame interval, or check the step once a training "
            f"is done.")


def screened_at(manifest) -> float:
    """The frame interval, in seconds, the prior of the record ``manifest`` was screened at; one whose record says none was
    made before a record did, and was screened at ``UNSAID_INTERVAL_S``."""
    held = (manifest.body.get("stability") or {}).get("frame_interval")
    return UNSAID_INTERVAL_S if held is None else float(held)


def other_interval(screened: float, frame_interval: float, which: str = "The prior") -> str:
    """That a prior screened at frames ``screened`` apart is not one screened at those of the experiment, ``frame_interval``
    apart, both in seconds, and what that may do; "" for one interval, as recordings' are told to be one
    (``core.experiments.INTERVAL_TOLERANCE``). ``which`` names the prior, as the sentence opens with it."""
    from core.experiments import INTERVAL_TOLERANCE
    if abs(screened - frame_interval) <= INTERVAL_TOLERANCE * frame_interval:
        return ""
    longer = frame_interval > screened
    return (f"{which} was screened at frames {in_ms(screened)} apart, and the experiment records at {in_ms(frame_interval)}: "
            f"a training's steps are {'longer' if longer else 'shorter'} than the screen's, so "
            + ("some of the values it kept may not stay finite in the training" if longer else
               "it may have left out values that stay finite in the training")
            + ". Build a new prior for this experiment.")
