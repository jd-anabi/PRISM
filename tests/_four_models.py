"""Four small models of one's own that are not the hair bundle, each with an experiment, as a person types them: the texts
and the numbers alone, handed to the drafts the two pages hold (core/Helpers/model_draft.py, experiment_draft.py), which
judge them and save them.

    SLOW     one variable, no drive, filmed every 10 ms, its time scale up to 5 s: too long to settle at 1 ms a frame.
    PAIR     two variables, both recorded, the second in half of the sets; a drive with no scale of its own, a length per
             time.
    PUSHED   one variable, pushed by a force on a scale of its own.
    TWICE    two variables, the first recorded, each pushed by a force on a scale of its own, filmed at 2,400 frames a
             second, whose interval is no short decimal and is typed to six digits.

The recordings are short and the sets small, so that a training of a few hundred rows on the card takes seconds; each
usual set lies inside its ranges. For the three driven models the three sets a training is checked on are three
different ones; for the one with no drive they are one and the same.

Each experiment is named ``bench-day``, which is not a name for its own sake: a file so named is one the usual set is read
from, so that a set read from a file a person wrote is gone through here, and not only sets made from the ranges.
"""
from dataclasses import dataclass

from core.Helpers.experiment_draft import first_variable, new_experiment, save_experiment_draft
from core.Helpers.model_draft import Draft, save_draft


@dataclass(frozen=True)
class Typed:
    """One model as it is typed, and its experiment: ``variables`` each (its name, its equation, its noise, its start);
    ``drives`` each (its name, its unit and its scale, or None for the scale of every model); ``params`` and ``scales``
    each its value and its two limits; ``interval`` the time between two frames, in ms, as a person types it;
    ``recorded`` the variables recorded, each with how often a set records it; ``alone`` the count and the length, in
    seconds, of the usual set's spontaneous recordings; ``tones`` its driven ones, each (the drive, its frequency in Hz,
    its amplitude in the drive's unit, how many recordings, their length); and ``ranges`` the ranges typed, the others
    being the ones PRISM proposes."""
    name: str
    variables: tuple
    params: dict
    scales: dict
    interval: float
    alone: tuple
    ranges: dict
    drives: tuple = ()
    recorded: tuple = (("x", 1.0),)
    tones: tuple = ()
    experiment: str = "bench-day"


SLOW = Typed(
    name="SLOWDRIFT", variables=(("x", "-k*x", "d", 0.5),),
    params={"k": (1.0, 0.5, 2.0), "d": (0.3, 0.05, 1.0)},
    scales={"x_scale": (20.0, 5.0, 100.0), "t_scale": (300.0, 20.0, 5000.0)},
    interval=10.0, alone=(2, 20.0), ranges={"spontaneous": (1, 2), "recordings": (1, 2)})

PAIR = Typed(
    name="COUPLEDPAIR", variables=(("x", "a*y - x + v", "d", 0.1), ("y", "b*x - y", "d", 0.0)),
    params={"a": (0.5, 0.1, 0.9), "b": (0.5, 0.1, 0.9), "d": (0.3, 0.05, 1.0)},
    scales={"x_scale": (10.0, 5.0, 50.0), "t_scale": (10.0, 5.0, 20.0)},
    drives=(("v", None),), recorded=(("x", 1.0), ("y", 0.5)), interval=1.0, alone=(2, 1.0),
    tones=(("v", 20.0, 1e-6, 1, 1.0),),
    ranges={"spontaneous": (0, 2), "conditions": (0, 2), "repeats": (1, 2), "recordings": (1, 4)})

PUSHED = Typed(
    name="PUSHEDWELL", variables=(("x", "mu*x - x^3 + F", "d", 0.1),),
    params={"mu": (0.8, 0.2, 1.5), "d": (0.3, 0.05, 1.0)},
    scales={"x_scale": (10.0, 5.0, 50.0), "t_scale": (10.0, 5.0, 20.0), "f_scale": (1.0, 0.5, 5.0)},
    drives=(("F", ("N", "f_scale")),), interval=1.0, alone=(2, 1.0), tones=(("F", 30.0, 1e-12, 1, 1.0),),
    ranges={"spontaneous": (0, 2), "conditions": (0, 2), "repeats": (1, 2), "recordings": (1, 4)})

TWICE = Typed(
    name="TWICEPUSHED", variables=(("x", "mu*x - x^3 + F + y", "d", 0.1), ("y", "x - 2*y + G", "0", 0.0)),
    params={"mu": (0.8, 0.2, 1.5), "d": (0.3, 0.05, 1.0)},
    scales={"x_scale": (10.0, 5.0, 50.0), "t_scale": (10.0, 5.0, 20.0), "f_scale": (1.0, 0.5, 5.0),
            "g_scale": (2.0, 0.5, 5.0)},
    drives=(("F", ("N", "f_scale")), ("G", ("N", "g_scale"))), interval=0.416667, alone=(2, 0.5),
    tones=(("F", 30.0, 1e-12, 1, 0.5), ("G", 100.0, 1e-12, 1, 0.5)),
    ranges={"spontaneous": (0, 2), "conditions": (0, 3), "repeats": (1, 2), "recordings": (1, 5)})

FOUR = (SLOW, PAIR, PUSHED, TWICE)


def _held(numbers: dict, **more) -> dict:
    return {name: {"value": value, "lo": lo, "hi": hi, **more} for name, (value, lo, hi) in numbers.items()}


def save_model(typed: Typed) -> str:
    """The model of ``typed`` typed in from nothing and saved, in the folder of every model's; its name."""
    return save_draft(Draft(
        name=typed.name,
        variables=[{"name": name, "drift": drift, "D": noise, "init": start} for name, drift, noise, start
                   in typed.variables],
        entry_points=[{"name": name} if own is None else {"name": name, "unit": own[0], "scale": own[1]}
                      for name, own in typed.drives],
        params=_held(typed.params, box="linear"), scales=_held(typed.scales)))


def save_experiment(typed: Typed) -> str:
    """The experiment of ``typed`` typed on its saved model, and saved; its name."""
    draft = new_experiment(typed.name)
    draft.name, draft.interval = typed.experiment, typed.interval / 1000
    draft.variables = [{**first_variable(name), "keep": keep, "noise": 0.01} for name, keep in typed.recorded]
    count, length = typed.alone
    draft.spontaneous = {"count": count, "length": length}
    draft.drives = [{"name": "", "entry": entry, "freq": frequency, "amp": amplitude, "count": recordings,
                     "length": seconds} for entry, frequency, amplitude, recordings, seconds in typed.tones]
    for key, ends in typed.ranges.items():
        draft.ranges[key] = list(ends)
        draft.typed.add(key)
    return save_experiment_draft(draft)
