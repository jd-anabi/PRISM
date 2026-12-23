"""Experiments: what is recorded of a cell and how, in a JSON file read strictly, checked and written.

An experiment stands at ``Resources/Models/<model>/experiments/<name>.json``, in the folder of its model, and is named
by its file's stem; a caller finds the folder through ``config.experiments_folder(model)``. The file holds:

* ``schema_version``, 1; ``model``, the model it is of; ``about``, a description, which may be left out;
* ``frame_interval``, the time from one frame to the next, in seconds;
* ``channels``, what is recorded: each an expression ``expr`` of the model's variables, intermediates and parameters,
  times its ``scale`` (a parameter's name; left out, 1), plus its ``offset`` (a number, or a parameter's name), plus
  white Gaussian measurement noise of standard deviation ``noise``;
* ``conditions``, the drives: each a named sum of components, a component one carrier of a kind of ``SETTINGS`` on
  one entry point of the model, with exactly its kind's settings. A tone (``sin``, ``triangular``) has an amplitude,
  a frequency, a phase and an offset; a ``step`` an amplitude and an onset, before which it is 0; an ``exponential``
  an amplitude, an onset, a time constant and a ``sign``, 1 growing and -1 decaying;
* ``recordings``, the recordings of one observation, in order: each a record of its ``condition`` (null for a
  spontaneous one) and its ``length``;
* ``family``, the designs a training draws from: the range of each count (the spontaneous recordings, the conditions,
  the recordings of each condition, the components of each condition, the recordings in all), the kinds drawn and
  their weights, the entry points drawn, a box for each setting of each kind drawn, the box of recording lengths, and
  how often each channel is kept.

THE UNITS ARE THE PHYSICAL ONES, and the reader converts none: an amplitude and a component's offset in the entry
point's unit (newtons for a force; a length per time on the default scale), a frequency in hertz, a phase in radians,
an onset, a time constant, a length and the frame interval in seconds; a channel's offset and noise in the channel's
own unit, its scale's.

WHY STRICT. An experiment decides what every simulated recording of a training is, so every part of the file is
understood or named as a problem, all of them at once, each by its place in the file (``channels[0].noise``), and a
file with any problem is refused whole, in one ``ExperimentRefusal``: never part of an experiment. A key the format
does not hold is refused, and so is a key given twice, which JSON's own reader would settle by keeping the last without
a word. What would mean nothing is refused too, as a condition no recording names. A value refused is not judged again
by the rules that read it, so that one slip is one problem.

WHAT IS CHECKED ACROSS THE PARTS. A recording holds a whole number of frames, at least two: a length between two frames
would be cut to the shorter one without a word. A step's or an exponential's onset lies inside every recording of its
condition, or it drives nothing that recording holds. A growing exponential may grow by at most e^50 within a
recording, in the experiment's own conditions and in its family's boxes, so that the drive stays a finite number. And
the experiment's own recordings are one of the designs its family draws: their counts within its ranges, every
component's kind, entry point and settings inside its boxes, every length inside its box of lengths. Whether the model
can take a condition or a channel takes more than this file -- the model, its bounds file and its units -- and is not
told here.

STANDARD LIBRARY ONLY, like ``core/plans.py``: an experiment can be read before torch is imported. So the default
experiment's numbers that are constants of ``core/config.py`` are literals here, held equal by tests/test_experiments.py.

``experiment_text`` is the inverse: canonical JSON, two-space indent, the keys in the order above, one line end at the
end. It reads its own text back before it returns it, so that reader and writer cannot drift, and what could not be
read back as it was given is an ``ExperimentRefusal`` and not a file.

THE VARIABLES. Each channel is a variable an observation may record, and the family's ``keep`` is the chance each is
recorded in a design a training draws, read in the order of the channels whatever the file's order, so that
``tuple(family.keep)`` names the variables in order. A stage that reads an experiment's own recordings, or a design named
for a check, records every variable unless a subset is named when it runs (``subset_of``): the names given, in the
channels' order. The subsets a family can draw (``drawn_subsets``) each hold every channel kept at 1, beside any of
those kept below it.

THE BENCH EXPERIMENT (``bench_experiment``, ``write_bench_experiment``). Bench recordings given as a table, each row a
file, its frames, the tones it was driven by (none for a spontaneous recording) and its frame interval, are an
experiment of their own, written in the ``BENCH_FOLDER`` inside the model's folder of experiments
(``config.bench_experiments_folder``), so that a listing of the folder's own files, the model's experiments, holds none
of them. It is made for the experiment ``trained_for`` a posterior was trained for, and holds that experiment's model,
channels, frame interval and family, so that its recordings are checked against the family the posterior was trained
on; its own recordings are the rows, in their order, each of the length its frames take at the training's frame
interval, or of the end of the family's range that length rounds to (``length_in``). A row's frame interval is the
training's, which read its recordings at that interval alone; a row at another, or of fewer than ``FEWEST_FRAMES``
frames or a number of frames that is not whole, or of a tone on an entry point the family draws no drive on, is refused
under the recordings, naming the row by its place, from 1, and its file. A tone names the entry point it is on; one that names none is on the family's only one, and is refused where the
family draws drives on several. Each distinct drive, its tones taken from the lowest frequency, is one condition, every
tone a ``sin`` on its entry point at its amplitude, frequency and phase, its offset 0: named ``tone_<hz>`` for one tone
and ``tones_<hz>_<hz>`` for several, each frequency written in its shortest form with its point written ``p`` (31.64 Hz
is ``31p64``), and a second drive of the same frequencies given ``_v2``, a third ``_v3``. The writer writes the
experiment's canonical text as ``<name>.json``, its name the observation's the recordings are written under: the same
text there already, with LF line ends or with every one a CRLF, is reused and nothing is written; another text there
is refused under the observation's name, the file left as it was; a name that cannot be a file's is refused under it
too. What the reader would refuse of the experiment, as a length its family does not draw, is refused by the writer
under the experiment.
"""
import difflib
import itertools
import json
import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path

from core.refusals import Refusal

SCHEMA_VERSION = 1
#: Each kind's settings, in the order a component and its boxes are written. An exponential's sign is not among them: it
#: is a key of its component in the file and ``ComponentSpec.sign`` in code, 1 for every other kind.
SETTINGS: dict[str, tuple[str, ...]] = {
    "sin": ("amp", "freq", "phase", "offset"),
    "step": ("amp", "onset"),
    "triangular": ("amp", "freq", "phase", "offset"),
    "exponential": ("amp", "onset", "tau"),
}
SIGNS = (1, -1)
SCALES = ("linear", "log")

#: The default experiment's frame interval and its family's shortest and longest recordings, in seconds: the camera's
#: frame and the lengths a training draws today, DT_EXP_S, T_MIN_EXP_S and T_MAX_EXP_S of core/config.py.
FRAME_INTERVAL_S = 0.001
SHORTEST_LENGTH_S = 1.0
LONGEST_LENGTH_S = 60.0
#: The default experiment's one recording, in seconds, and the most spontaneous recordings its family draws.
DEFAULT_LENGTH_S = 10.0
DEFAULT_MOST_RECORDINGS = 8
#: The most a growing exponential may grow within a recording, as a power of e: e^50 is about 5e21, which even a
#: single-precision number holds.
GROWTH_LIMIT = 50.0
#: A length is a whole number of frames when it is within this share of its count of frames of one, and it holds at
#: least ``FEWEST_FRAMES``.
FRAME_TOLERANCE = 1e-9
FEWEST_FRAMES = 2
#: How far, relatively, a recording's frame interval may lie from the one trained for and be that interval: a rate typed
#: as an interval of six digits is never the number an experiment holds, and an inference reads one this close
#: (core/SBI/set_inference.py).
INTERVAL_TOLERANCE = 0.01
#: The folder, inside a model's folder of experiments, of its bench experiments (the module's account).
BENCH_FOLDER = "bench"

_SIGN = "sign"
# The keys of each part, in the order the writer writes them, and those a file may leave out.
_TOP = ("schema_version", "model", "about", "frame_interval", "channels", "conditions", "recordings", "family")
_TOP_OPTIONAL = ("about",)
_CHANNEL = ("name", "expr", "scale", "offset", "noise")
_CHANNEL_OPTIONAL = ("scale", "offset", "noise")
_CONDITION = ("name", "components")
_RECORDING = ("condition", "length")
_FAMILY = ("spontaneous", "conditions", "repeats", "components", "recordings", "kinds", "entry_points", "boxes",
           "length", "keep")
_RANGES = _FAMILY[:5]
# The counts that start at 1: a condition is recorded at least once and holds at least one component, and an observation
# holds at least one recording.
_FROM_ONE = ("repeats", "components", "recordings")
_BOX = ("lo", "hi", "scale")
# Each setting's words in a sentence, its unit where the file fixes one (an amplitude and an offset are in the entry
# point's own), and the least it may be where it is bounded: (the bound, whether it may equal it). A box of a setting
# holds only what the setting may be, and the family's lengths are bounded as a recording's are.
_WORDS = {"amp": "the amplitude", "freq": "the frequency", "phase": "the phase", "offset": "the offset",
          "onset": "the onset", "tau": "the time constant", "length": "the length"}
_UNITS = {"freq": "Hz", "phase": "radians", "onset": "seconds", "tau": "seconds", "length": "seconds"}
_FLOORS = {"freq": (0.0, False), "onset": (0.0, True), "tau": (0.0, False), "length": (0.0, False)}
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NEAREST = 0.8      # how close a name must be to be offered, difflib's own measure, as core/plans.py offers one
_SAID_AT_MOST = 80  # the most characters of a value a sentence shows
_BAD = object()     # a value the reader refused: what reads it is not judged, so that one slip is one problem


@dataclass(frozen=True)
class Channel:
    """One recorded quantity: ``expr``, an expression of the model's variables, intermediates and parameters, times its
    ``scale`` (a parameter's name, None for 1), plus its ``offset`` (a number, or a parameter's name), plus white Gaussian
    measurement noise of standard deviation ``noise``; the offset and the noise in the channel's own unit."""
    name: str
    expr: str
    scale: str | None = None
    offset: float | str = 0.0
    noise: float = 0.0


@dataclass(frozen=True)
class ComponentSpec:
    """One component of a condition's drive: a carrier of ``kind`` on the entry point ``entry_point``. ``settings`` holds
    exactly ``SETTINGS[kind]``, in that order, in physical units; ``sign`` is an exponential's, 1 growing and -1
    decaying, and 1 for every other kind."""
    kind: str
    entry_point: str
    settings: dict
    sign: int = 1


@dataclass(frozen=True)
class Condition:
    """A drive, by its name: the sum of its components."""
    name: str
    components: tuple[ComponentSpec, ...]


@dataclass(frozen=True)
class Recording:
    """One recording of an observation: the name of its condition, None for a spontaneous one, and its length in
    seconds, a whole number of frames."""
    condition: str | None
    length: float


@dataclass(frozen=True)
class Box:
    """A setting drawn from ``lo`` to ``hi``, uniformly on a ``linear`` or a ``log`` scale."""
    lo: float
    hi: float
    scale: str


@dataclass(frozen=True)
class Fixed:
    """A setting always drawn at ``value``."""
    value: float


@dataclass(frozen=True)
class Choice:
    """A setting drawn among ``values``: an exponential's sign."""
    values: tuple


@dataclass(frozen=True)
class Family:
    """The designs a training draws from. Each count is a range ``(lo, hi)`` of whole numbers: the spontaneous
    recordings, the conditions, the recordings of each condition (``repeats``), the components of each condition and the
    recordings in all. ``kinds`` maps each kind drawn to its weight; ``entry_points`` names the entry points drawn;
    ``boxes`` maps a kind to a box (a ``Box``, a ``Fixed`` or, for a sign, a ``Choice``) for each of its settings, an
    exponential's sign among them; ``length`` is the box of recording lengths, in seconds; ``keep`` maps every channel to
    the chance it is kept. The mappings are in a fixed order: the kinds as ``SETTINGS`` lists them, each kind's settings
    as it lists them and the sign last, the channels as the experiment lists them."""
    spontaneous: tuple[int, int]
    conditions: tuple[int, int]
    repeats: tuple[int, int]
    components: tuple[int, int]
    recordings: tuple[int, int]
    kinds: dict
    entry_points: tuple[str, ...]
    boxes: dict
    length: Box | Fixed
    keep: dict

    @property
    def driven(self) -> tuple[str, ...]:
        """The entry points a design of the family may drive: none for a family that draws no condition, whatever entry
        points its file names."""
        return self.entry_points if self.conditions[1] > 0 else ()


@dataclass(frozen=True)
class Experiment:
    """An experiment read whole: its ``name``, its file's stem; the ``model`` it is of; ``about``, its description, ""
    for none; the ``frame_interval``, in seconds; its channels, conditions and recordings, in the file's order; and the
    ``family`` of designs a training draws from. ``file`` is the path and the bytes of the file it was read from
    (``read_experiment``), which a run keeps a copy of (``SimConfig.keeping``), and no part of what the experiment is: None
    for one made in the program or read from a record, and for one made from another by changing a part."""
    name: str
    model: str
    about: str
    frame_interval: float
    channels: tuple[Channel, ...]
    conditions: tuple[Condition, ...]
    recordings: tuple[Recording, ...]
    family: Family
    file: "tuple[str, bytes] | None" = field(default=None, init=False, compare=False, repr=False)


@dataclass(frozen=True)
class Tone:
    """One tone of a bench recording's drive: its ``frequency`` in hertz, its ``amplitude`` in the unit its entry point is
    given in (newtons for a force), its ``phase`` in radians, and the ``entry_point`` it is on, None for the only one the
    training drew drives on."""
    frequency: float
    amplitude: float
    phase: float = 0.0
    entry_point: str | None = None


@dataclass(frozen=True)
class BenchRecording:
    """One row of a table of bench recordings: ``path``, its file; ``frames``, its number of frames; ``tones``, each
    ``Tone`` it was driven by, none for a spontaneous recording; and ``frame_interval``, the seconds between its
    frames."""
    path: str
    frames: int
    tones: tuple[Tone, ...]
    frame_interval: float


@dataclass(frozen=True)
class ExperimentProblem:
    """One thing wrong: its place in the file (``channels[0].noise``; None when the whole file is at fault) and the
    sentence, which opens with that place."""
    where: str | None
    message: str


class ExperimentRefusal(Refusal):
    """Every problem of one experiment. The field is always ``experiment``: the thing to correct is the file. The
    message opens with how many problems there are, and says each on a line of its own."""

    def __init__(self, message: str, problems):
        super().__init__(message, field="experiment")
        self.problems = tuple(problems)


def read_experiment(path, model: str | None = None) -> Experiment:
    """The whole experiment at ``path``, or one ``ExperimentRefusal`` listing every problem. It writes nothing and looks
    at no second file. The byte-order mark Notepad can write is read past. When the file stands in a folder named
    experiments, or in the bench folder inside one, its model is the model whose folder holds that one, case aside.
    ``model`` is the model it must be of instead, whatever folder it stands in: a copy of a model's folder, not yet in
    its place, may have any name."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        raise _refusal(path, [ExperimentProblem(None, f"The experiment file was not found: '{path}'.")]) from None
    except OSError as error:
        raise _refusal(path, [ExperimentProblem(None, f"The experiment file could not be read: '{path}' "
                                                      f"({error.strerror or error}).")]) from None
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise _refusal(path, [ExperimentProblem(None, f"The experiment file could not be read as UTF-8 text: "
                                                      f"'{path}'. Save it as UTF-8.")]) from None
    experiment, problems = _read(text, path.stem, _folder_model(path) if model is None else model)
    if problems:
        raise _refusal(path, problems)
    object.__setattr__(experiment, "file", (str(path), data))
    return experiment


def read_text(text: str, name: str) -> Experiment:
    """The experiment ``name`` whose file's whole text is ``text``, as a record keeps it; an ``ExperimentRefusal``
    listing every problem of a text no file could hold."""
    experiment, problems = _read(text, name, None)
    if problems:
        raise ExperimentRefusal(_message(f"The text of the experiment '{name}' cannot be read", problems), problems)
    return experiment


def _folder_model(path: Path) -> str | None:
    """The model whose folder holds the folder of experiments ``path`` stands in, directly or in its bench folder (each
    folder's name read case aside); None for a file standing elsewhere."""
    folder = Path(os.path.abspath(path)).parent
    if folder.name.lower() == BENCH_FOLDER and folder.parent.name.lower() == "experiments":
        folder = folder.parent
    return folder.parent.name if folder.name.lower() == "experiments" else None


def experiment_text(experiment: Experiment) -> str:
    """The text of the file holding ``experiment``: canonical JSON, two-space indent, the keys in the format's order, one
    line end at the end. ``read_experiment`` of this text gives ``experiment`` back, so what could not be read back as it
    was given is an ``ExperimentRefusal`` and not a text: whatever the reader would refuse, a list where the experiment
    holds a tuple, a sign on a kind that has none, a value JSON cannot write."""
    try:
        text = json.dumps(_document(experiment), indent=2, ensure_ascii=False) + "\n"
    except (AttributeError, TypeError, ValueError) as error:
        problems = [ExperimentProblem(None, f"The experiment cannot be written as JSON: {error}.")]
    else:
        back, problems = _read(text, experiment.name, None)
        problems = problems or _differences(experiment, back)
    if problems:
        raise ExperimentRefusal(_message("This experiment cannot be written", problems), problems)
    return text


def default_experiment(model: str, first_variable: str) -> Experiment:
    """The experiment any model starts with: its first variable recorded at the model's x_scale, one spontaneous
    recording of ``DEFAULT_LENGTH_S``, and a family of 1 to ``DEFAULT_MOST_RECORDINGS`` spontaneous recordings, each of
    ``SHORTEST_LENGTH_S`` to ``LONGEST_LENGTH_S`` drawn log-uniformly, with no condition. It is named ``default``, as the
    model builder names the first bounds file and the first cell it writes."""
    return Experiment(
        name="default", model=model,
        about=f"The default experiment: spontaneous recordings of {first_variable}, the model's first variable.",
        frame_interval=FRAME_INTERVAL_S,
        channels=(Channel(first_variable, first_variable, "x_scale", 0.0, 0.0),),
        conditions=(),
        recordings=(Recording(None, DEFAULT_LENGTH_S),),
        family=Family(spontaneous=(1, DEFAULT_MOST_RECORDINGS), conditions=(0, 0), repeats=(1, 1), components=(1, 1),
                      recordings=(1, DEFAULT_MOST_RECORDINGS), kinds={}, entry_points=(), boxes={},
                      length=Box(SHORTEST_LENGTH_S, LONGEST_LENGTH_S, "log"), keep={first_variable: 1.0}))


# ── two experiments beside each other ───────────────────────────────────────────────────────────────────────────────

def recorded_as(channel: Channel) -> tuple:
    """What of the channel ``channel`` a recording is read by: its name, its expression, its scale and its offset; its
    measurement noise is no part of it."""
    return channel.name, channel.expr, channel.scale, channel.offset


def recorded_alike(channels, trained) -> bool:
    """Whether the channels ``channels`` are recorded as the channels ``trained`` are: as many, each its name, its
    expression, its scale and its offset the same, in their order; a channel's measurement noise is no part of it."""
    return len(channels) == len(trained) and all(recorded_as(one) == recorded_as(held)
                                                 for one, held in zip(channels, trained))


def same_interval(one: float, other: float) -> bool:
    """Whether the frame interval ``one`` is ``other``, both in seconds: within ``INTERVAL_TOLERANCE`` of it."""
    return abs(one - other) <= INTERVAL_TOLERANCE * other


# ── the variables ────────────────────────────────────────────────────────────────────────────────────────────────────

def subset_of(experiment: Experiment, variables: Sequence[str] | None) -> tuple[str, ...]:
    """The variables of ``experiment`` a stage records: every channel's name for ``variables`` None, else the names
    ``variables`` gives, each a channel's, in the channels' order whatever the order given. A ValueError for a name that
    is no channel's, a name given twice, none given, and one text given for a sequence of names, whose letters would
    read as names."""
    names = tuple(channel.name for channel in experiment.channels)
    if variables is None:
        return names
    if isinstance(variables, str):
        raise ValueError(f"The variables named are a list of the experiment's variables, {_listed(names)}; got the "
                         f"text {variables!r}.")
    given = list(variables)
    for name in given:
        if name not in names:
            raise ValueError(f"The experiment '{experiment.name}' records no variable named {name!r}; its variables are "
                             f"{_listed(names)}.{_nearest(name, names)}")
    for name in given:
        if given.count(name) > 1:
            raise ValueError(f"The variable {name!r} is named twice; the variables named are among the experiment's, "
                             f"{_listed(names)}, each at most once.")
    if not given:
        raise ValueError(f"A subset names at least one of the experiment's variables, {_listed(names)}; no variable was "
                         f"named.")
    return tuple(name for name in names if name in given)


def drawn_subsets(experiment: Experiment) -> tuple[tuple[str, ...], ...]:
    """Every subset of ``experiment``'s variables its family's ``keep`` can draw, each in the channels' order: every
    channel kept at 1, with each set of those kept below 1. The whole set first, then fewer variables, subsets of as
    many in the channels' order."""
    names = tuple(channel.name for channel in experiment.channels)
    keep = experiment.family.keep
    below = [name for name in names if keep[name] < 1.0]
    subsets = []
    for count in range(len(below), -1, -1):
        for chosen in itertools.combinations(below, count):
            subsets.append(tuple(name for name in names if keep[name] >= 1.0 or name in chosen))
    return tuple(subsets)


# ── the bench experiment ─────────────────────────────────────────────────────────────────────────────────────────────
#: The characters no file's name holds on any system the software runs on.
_NOT_IN_A_FILE_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
#: The names Windows keeps for its devices, in any case, alone or before a point: a file of such a name cannot be made.
_A_DEVICES_NAME = re.compile(r"(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\..*)?", re.IGNORECASE)


def _hz(frequency: float) -> str:
    """A frequency as a condition's name writes it: its shortest form, a whole number without its point, the point
    written p and an exponent's sign m or nothing."""
    text = repr(float(frequency))
    if text.endswith(".0"):
        text = text[:-2]
    return text.replace(".", "p").replace("-", "m").replace("+", "")


def length_in(box: Box | Fixed, length: float) -> float:
    """``length``, in seconds, as the range of lengths ``box`` holds it: the end it lies within ``FRAME_TOLERANCE`` of,
    else as it is. A recording's frames times their interval may lie a rounding past the end they are: 2,300 frames of
    1 ms are 2.3000000000000003 s."""
    for end in (_least(box), _most(box)):
        if abs(length - end) <= FRAME_TOLERANCE * end:
            return end
    return length


def bench_experiment(name: str, *, trained_for: Experiment, recordings) -> Experiment:
    """The experiment named ``name`` of a table of bench ``recordings`` (each a ``BenchRecording``), for a posterior
    trained for the experiment ``trained_for`` (the module's account of the bench experiment): its model, channels,
    frame interval and family ``trained_for``'s, one condition each distinct drive, and its recordings the rows, in their
    order, each its drive's condition (None for a spontaneous one) at the length its frames take at the training's
    frame interval, an end of the family's range where it is that (``length_in``). Refused under the recordings: no row,
    and a row at another frame interval than the training's (further than ``INTERVAL_TOLERANCE`` from it), of a number of
    frames that is not whole or fewer than ``FEWEST_FRAMES``, of a tone whose numbers are not finite or whose frequency
    is not above 0, or of a tone on an entry point the family draws no drive on, one that names none among them where it
    draws drives on several, each naming the row by its place, from 1, and its file."""
    rows, family, interval = list(recordings), trained_for.family, trained_for.frame_interval
    if not rows:
        raise Refusal("A bench experiment is written from at least one recording; none was given.", field="recordings")
    drives: dict = {}
    taken: set = set()
    written = []
    for number, row in enumerate(rows, start=1):
        label = f"Recording {number} ('{row.path}')"
        if not _is_number(row.frame_interval) or abs(row.frame_interval - interval) > INTERVAL_TOLERANCE * interval:
            raise Refusal(f"{label} is at a frame interval of {_said(row.frame_interval)} s, and the experiment "
                          f"'{trained_for.name}' the posterior was trained for records at {interval:g} s: its training "
                          f"read recordings at that frame interval alone, within {100 * INTERVAL_TOLERANCE:g} %.",
                          field="recordings")
        frames = _whole(row.frames)
        if frames is None or frames < FEWEST_FRAMES:
            raise Refusal(f"{label} holds {_said(row.frames)} frames, and a recording holds a whole number of frames, "
                          f"at least {FEWEST_FRAMES}.", field="recordings")
        length = length_in(family.length, frames * interval)
        tones = tuple(row.tones)
        if not tones:
            written.append(Recording(None, length))
            continue
        driven = f"{label} was driven by {len(tones)} tone{'' if len(tones) == 1 else 's'}"
        if not family.driven:
            raise Refusal(f"{driven}, and the experiment '{trained_for.name}' the posterior was trained for drives nothing: "
                          f"its training read spontaneous recordings alone.", field="recordings")
        for tone in tones:
            if tone.entry_point is None and len(family.driven) > 1:
                raise Refusal(f"{driven}, and the experiment '{trained_for.name}' the posterior was trained for drives "
                              f"{_listed(family.driven)}: say which of them each tone is on.", field="recordings")
            if tone.entry_point is not None and tone.entry_point not in family.driven:
                raise Refusal(f"{driven} on {tone.entry_point}, and the experiment '{trained_for.name}' the posterior was "
                              f"trained for drives {_listed(family.driven)} alone.", field="recordings")
            numbers = (tone.frequency, tone.amplitude, tone.phase)
            if not all(_is_number(value) for value in numbers) or not tone.frequency > 0:
                raise Refusal(f"{label} was driven by a tone of {_said(tone.frequency)} Hz, an amplitude of "
                              f"{_said(tone.amplitude)} and a phase of {_said(tone.phase)} rad: each a finite number, "
                              f"the frequency above 0.", field="recordings")
        drive = tuple(sorted((float(tone.frequency), float(tone.amplitude), float(tone.phase),
                              tone.entry_point or family.driven[0]) for tone in tones))
        if drive not in drives:
            base = (f"tone_{_hz(drive[0][0])}" if len(drive) == 1
                    else "tones_" + "_".join(_hz(frequency) for frequency, *_rest in drive))
            named, count = base, 1
            while named in taken:
                count += 1
                named = f"{base}_v{count}"
            taken.add(named)
            drives[drive] = Condition(named, tuple(
                ComponentSpec("sin", entry, {"amp": amplitude, "freq": frequency, "phase": phase, "offset": 0.0}, 1)
                for frequency, amplitude, phase, entry in drive))
        written.append(Recording(drives[drive].name, length))
    # the words a bench experiment of one channel was written with before experiments recorded several, kept
    channels = "channel" if len(trained_for.channels) == 1 else "channels"
    return Experiment(name=name, model=trained_for.model,
                      about=(f"Bench recordings written from a table of {len(rows)}, for the experiment "
                             f"'{trained_for.name}' a posterior was trained for: its {channels}, frame interval and "
                             f"family."),
                      frame_interval=interval, channels=trained_for.channels, conditions=tuple(drives.values()),
                      recordings=tuple(written), family=family)


def write_bench_experiment(experiment: Experiment, folder) -> Path:
    """``experiment`` (``bench_experiment``'s) written in ``folder`` as ``<name>.json``, its canonical text
    (``experiment_text``), the folder made when it is not there, and its path: the same text there already, with LF line
    ends or with every one a CRLF, is reused and nothing is written. Refused under the observation's name, whose name a
    bench experiment takes: a name that cannot be a file's or that Windows keeps for a device, another text there, the
    file left as it was, and something there that cannot be read as a file; what the reader would refuse of the
    experiment, under the experiment. The file is written beside itself and moved into place,
    so that it is never seen half-written."""
    name = experiment.name
    if (not isinstance(name, str) or not name or name in (".", "..") or name != name.rstrip(" .")
            or _NOT_IN_A_FILE_NAME.search(name)):
        raise Refusal(f"A bench experiment is written as a file named for its observation, and {name!r} cannot name a "
                      f"file: name the observation with no folder and none of the characters <>:\"/\\|?*.",
                      field="observation_name")
    if _A_DEVICES_NAME.fullmatch(name):
        raise Refusal(f"A bench experiment is written as a file named for its observation, and '{name}' is a name "
                      f"Windows keeps for a device, so no file can take it: name the observation otherwise.",
                      field="observation_name")
    text = experiment_text(experiment)
    data = text.encode("utf-8")
    path = Path(folder) / f"{name}.json"
    try:
        held = path.read_bytes()
    except FileNotFoundError:
        held = None
    except OSError as error:
        raise Refusal(f"A bench experiment named '{name}' would be written at '{path}', and what stands there cannot be "
                      f"read as a file ({error.strerror or error}): a bench experiment takes its observation's name, so "
                      f"name the observation otherwise, or move what stands there.", field="observation_name") from None
    if held is not None:
        if held in (data, text.replace("\n", "\r\n").encode("utf-8")):
            return path
        raise Refusal(f"A bench experiment named '{name}' is already written, at '{path}', and holds another "
                      f"experiment: a bench experiment takes its observation's name, so name the observation otherwise, "
                      f"or remove that file.", field="observation_name")
    path.parent.mkdir(parents=True, exist_ok=True)
    beside = path.with_name(path.name + ".tmp")
    try:
        with open(beside, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(beside, path)
    except BaseException:
        try:
            beside.unlink()
        except OSError:
            pass
        raise
    return path


# ── the reading ──────────────────────────────────────────────────────────────────────────────────────────────────────

class _Object(dict):
    """A JSON object as the file gives it, remembering each key given more than once: JSON's own reader keeps the last
    and says nothing, so a key copied and edited would hide the one above it."""
    twice: tuple = ()

    @classmethod
    def of(cls, pairs):
        made, seen, twice = cls(pairs), set(), []
        for key, _value in pairs:
            if key in seen and key not in twice:
                twice.append(key)
            seen.add(key)
        made.twice = tuple(twice)
        return made


def _read(text: str, name: str, folder_model: str | None):
    """The experiment of a file's text and every problem of it; the experiment is None when there is a problem.
    ``folder_model`` is the name of the model folder the file stands in, None when it stands in no folder of
    experiments."""
    try:
        document = json.loads(text, object_pairs_hook=_Object.of)
    except ValueError as error:     # not JSON, and a whole number of more digits than Python reads
        said = (f"{error.msg}, at line {error.lineno}, column {error.colno}"
                if isinstance(error, json.JSONDecodeError) else str(error))
        return None, (ExperimentProblem(None, f"The file is not JSON: {said}."),)
    except RecursionError:
        return None, (ExperimentProblem(None, "The file nests its parts too deeply to be read."),)
    reader = _Reader(folder_model)
    experiment = reader.experiment(document, name)
    return (None if reader.problems else experiment), tuple(reader.problems)


class _Reader:
    """One reading of a document, collecting every problem. Each method takes what the file gives (``_BAD`` where it
    gives nothing, the key already named as missing) and returns what it read, or ``_BAD`` for what it refused."""

    def __init__(self, folder_model: str | None):
        self.folder_model = folder_model
        self.problems: list[ExperimentProblem] = []
        self.written_conditions: set = set()    # every condition's name the file writes, read or refused

    def problem(self, where, sentence: str) -> None:
        """One problem at ``where``, its sentence opening with that place. Not named ``refuse``: the registry's scan
        reads a call of that name as a field key given first."""
        self.problems.append(ExperimentProblem(where, f"{where}: {sentence}" if where else sentence))

    def twice(self, value, where: str) -> None:
        for key in getattr(value, "twice", ()):
            self.problem(_at(where, key), "given twice; give each key once.")

    def keys(self, value, where: str, keys, optional=(), *, holds: str, unknown: bool = True) -> None:
        """Every key ``value`` gives twice, every key it gives that ``keys`` does not hold, unless ``unknown`` is off,
        and every key of ``keys`` it lacks that is not ``optional``, each named; ``holds`` says what the part holds."""
        self.twice(value, where)
        if unknown:
            for key in value:
                if key not in keys:
                    self.problem(_at(where, key), f"unknown key; {holds}.{_nearest(key, keys)}")
        for key in keys:
            if key not in value and key not in optional:
                self.problem(_at(where, key), f"missing; {holds}.")

    def experiment(self, document, name: str) -> Experiment | None:
        if not isinstance(document, dict):
            self.problem(None, f"The file must hold one JSON object, the experiment; got {_said(document)}.")
            return None
        self.keys(document, "", _TOP, _TOP_OPTIONAL, holds=_holds("an experiment", _TOP, _TOP_OPTIONAL))
        version = document.get("schema_version", _BAD)
        if version is not _BAD and _whole(version) != SCHEMA_VERSION:
            self.problem("schema_version", f"PRISM reads version {SCHEMA_VERSION} of the experiment file; got "
                                          f"{_said(version)}.")
        model = self.model(document.get("model", _BAD))
        about = document.get("about", "")
        if not isinstance(about, str):
            self.problem("about", f"must be text; got {_said(about)}.")
            about = _BAD
        frame_interval = self.positive(document.get("frame_interval", _BAD), "frame_interval",
                                       "the frame interval, in seconds,")
        channels = self.channels(document.get("channels", _BAD))
        conditions = self.conditions(document.get("conditions", _BAD))
        recordings = self.recordings(document.get("recordings", _BAD), frame_interval)
        family = self.family(document.get("family", _BAD), _channel_names(channels))
        named = self.named_conditions(conditions, recordings)
        if named is not _BAD:
            self.inside_the_recordings(conditions, named)
        if family is not _BAD:
            self.inside_the_family(conditions, recordings, named, family)
            self.bounded_boxes(family)
        return Experiment(name, model, about, frame_interval, channels, conditions, recordings, family)

    def model(self, value):
        if value is _BAD:
            return _BAD
        if not isinstance(value, str) or not value.strip():
            self.problem("model", f"must be the model's name, as text; got {_said(value)}.")
            return _BAD
        if self.folder_model is not None and value.lower() != self.folder_model.lower():
            self.problem("model", f"the file stands in the experiments folder of the model {self.folder_model!r}, not "
                                 f"of {value!r}; an experiment stands in its own model's folder.")
            return _BAD
        return value

    def positive(self, value, where: str, words: str):
        """A finite number above 0, as a float; ``words`` is the sentence's subject."""
        if value is _BAD:
            return _BAD
        if not _is_number(value) or value <= 0:
            self.problem(where, f"{words} must be a finite number above 0; got {_said(value)}.")
            return _BAD
        return float(value)

    def name(self, value, where: str, named: dict):
        """A name of its own, a letter or _ and then letters, digits and _ that no earlier item of its list holds;
        ``named`` maps each name read to the place it was read at."""
        if value is _BAD:
            return _BAD
        if not _is_name(value):
            self.problem(where, f"must be a name, a letter or _ and then letters, digits and _; got {_said(value)}.")
            return _BAD
        if value in named:
            self.problem(where, f"{value!r} is the name at {named[value]} too; each name is given once.")
            return _BAD
        named[value] = where
        return value

    # ── the channels ──

    def channels(self, value):
        if value is _BAD:
            return _BAD
        if not isinstance(value, list) or not value:
            self.problem("channels", f"must be a list of at least one channel; got {_said(value)}.")
            return _BAD
        named = {}
        return tuple(self.channel(item, f"channels[{i}]", named) for i, item in enumerate(value))

    def channel(self, item, where: str, named: dict):
        if not isinstance(item, dict):
            self.problem(where, f"must be a channel, {{\"name\": ..., \"expr\": ...}}; got {_said(item)}.")
            return _BAD
        self.keys(item, where, _CHANNEL, _CHANNEL_OPTIONAL, holds=_holds("a channel", _CHANNEL, _CHANNEL_OPTIONAL))
        name = self.name(item.get("name", _BAD), f"{where}.name", named)
        expr = item.get("expr", _BAD)
        if expr is not _BAD and not (isinstance(expr, str) and expr.strip()):
            self.problem(f"{where}.expr", f"must be an expression, as text; got {_said(expr)}.")
            expr = _BAD
        scale = item.get("scale")
        if "scale" in item and not _is_name(scale):
            self.problem(f"{where}.scale", f"must name a parameter, and is left out for a scale of 1; got {_said(scale)}.")
            scale = _BAD
        offset = item.get("offset", 0.0)
        if _is_number(offset):
            offset = float(offset)
        elif not _is_name(offset):
            self.problem(f"{where}.offset", f"must be a finite number or a parameter's name; got {_said(offset)}.")
            offset = _BAD
        noise = item.get("noise", 0.0)
        if _is_number(noise) and noise >= 0:
            noise = float(noise)
        else:
            self.problem(f"{where}.noise", f"the measurement noise must be a finite number at least 0, in the channel's "
                                          f"unit; got {_said(noise)}.")
            noise = _BAD
        return Channel(name, expr, scale, offset, noise)

    # ── the conditions ──

    def conditions(self, value):
        if value is _BAD:
            return _BAD
        if not isinstance(value, list):
            self.problem("conditions", f"must be a list of conditions, [] for none; got {_said(value)}.")
            return _BAD
        self.written_conditions = {item["name"] for item in value
                                   if isinstance(item, dict) and isinstance(item.get("name"), str)}
        named = {}
        return tuple(self.condition(item, f"conditions[{i}]", named) for i, item in enumerate(value))

    def condition(self, item, where: str, named: dict):
        if not isinstance(item, dict):
            self.problem(where, f"must be a condition, {{\"name\": ..., \"components\": [...]}}; got {_said(item)}.")
            return _BAD
        self.keys(item, where, _CONDITION, holds=_holds("a condition", _CONDITION))
        name = self.name(item.get("name", _BAD), f"{where}.name", named)
        components = item.get("components", _BAD)
        if components is not _BAD:
            if isinstance(components, list) and components:
                components = tuple(self.component(one, f"{where}.components[{j}]") for j, one in enumerate(components))
            else:
                self.problem(f"{where}.components", f"must be a list of at least one component; got "
                                                   f"{_said(components)}.")
                components = _BAD
        return Condition(name, components)

    def component(self, item, where: str):
        """A component of a kind of ``SETTINGS``, holding exactly that kind's settings. Of a kind that is not one,
        which settings belong cannot be told, so only its kind and its entry point are judged."""
        if not isinstance(item, dict):
            self.problem(where, f"must be a component, {{\"kind\": ..., \"entry_point\": ..., ...}}; got {_said(item)}.")
            return _BAD
        kind = item.get("kind", _BAD)
        known = kind if isinstance(kind, str) and kind in SETTINGS else None
        if known is None:
            self.keys(item, where, ("kind", "entry_point"), unknown=False,
                      holds="a component holds kind, entry_point and its kind's settings")
            if kind is not _BAD:
                self.problem(f"{where}.kind", f"must be one of {_listed(SETTINGS)}; got {_said(kind)}."
                                             f"{_nearest(kind, SETTINGS)}")
        else:
            keys = ("kind", "entry_point", *_box_keys(known))
            self.keys(item, where, keys, holds=_holds(f"a {known} component", keys))
        entry_point = item.get("entry_point", _BAD)
        if entry_point is not _BAD and not _is_name(entry_point):
            self.problem(f"{where}.entry_point", f"must name an entry point of the model; got {_said(entry_point)}.")
            entry_point = _BAD
        settings, sign = {}, 1
        if known is not None:
            for setting in SETTINGS[known]:
                if setting in item:
                    value = self.setting(item[setting], f"{where}.{setting}", setting)
                    if value is not _BAD:
                        settings[setting] = value
            if known == "exponential":
                sign = self.sign(item.get(_SIGN, _BAD), f"{where}.{_SIGN}")
        return ComponentSpec(known or _BAD, entry_point, settings, sign)

    def setting(self, value, where: str, setting: str):
        words, floor = _subject(setting), _FLOORS.get(setting)
        if not _is_number(value):
            self.problem(where, f"{words} must be a finite number; got {_said(value)}.")
            return _BAD
        if floor is not None and not _above(value, floor):
            self.problem(where, f"{words} must be {_floor_words(floor)}; got {_said(value)}.")
            return _BAD
        return float(value)

    def sign(self, value, where: str):
        if value is _BAD:
            return _BAD
        if _whole(value) not in SIGNS:
            self.problem(where, f"an exponential's sign must be 1, growing, or -1, decaying; got {_said(value)}.")
            return _BAD
        return _whole(value)

    # ── the recordings ──

    def recordings(self, value, frame_interval):
        if value is _BAD:
            return _BAD
        if not isinstance(value, list) or not value:
            self.problem("recordings", f"must be a list of at least one recording; got {_said(value)}.")
            return _BAD
        return tuple(self.recording(item, f"recordings[{i}]", frame_interval) for i, item in enumerate(value))

    def recording(self, item, where: str, frame_interval):
        if not isinstance(item, dict):
            self.problem(where, f"must be a recording, {{\"condition\": ..., \"length\": ...}}; got {_said(item)}.")
            return _BAD
        self.keys(item, where, _RECORDING, holds=_holds("a recording", _RECORDING))
        condition = item.get("condition", _BAD)
        if condition is not _BAD and condition is not None and not isinstance(condition, str):
            self.problem(f"{where}.condition", f"must be null, for a spontaneous recording, or a condition's name; got "
                                              f"{_said(condition)}.")
            condition = _BAD
        return Recording(condition, self.length(item.get("length", _BAD), f"{where}.length", frame_interval))

    def length(self, value, where: str, frame_interval):
        """A length above 0 that is a whole number of frames, at least ``FEWEST_FRAMES``; with no frame interval read,
        the frames are not counted."""
        length = self.positive(value, where, _subject("length"))
        if length is _BAD or frame_interval is _BAD:
            return length
        frames = length / frame_interval
        if not math.isfinite(frames) or abs(frames - round(frames)) > FRAME_TOLERANCE * frames:
            self.problem(where, f"{_said(length)} s is not a whole number of frames of {_said(frame_interval)} s "
                               f"({frames:.12g} frames); a recording holds whole frames.")
            return _BAD
        if round(frames) < FEWEST_FRAMES:
            self.problem(where, f"{_said(length)} s is {round(frames)} frame of {_said(frame_interval)} s; a recording "
                               f"holds at least {FEWEST_FRAMES}.")
            return _BAD
        return length

    # ── the family ──

    def family(self, value, channel_names):
        if value is _BAD:
            return _BAD
        if not isinstance(value, dict):
            self.problem("family", f"must be the family of designs, {{\"spontaneous\": ..., ...}}; got {_said(value)}.")
            return _BAD
        self.keys(value, "family", _FAMILY, holds=_holds("the family", _FAMILY))
        ranges = {key: self.range(value.get(key, _BAD), f"family.{key}", 1 if key in _FROM_ONE else 0)
                  for key in _RANGES}
        kinds = self.kinds(value.get("kinds", _BAD), ranges["conditions"])
        return Family(**ranges, kinds=kinds,
                      entry_points=self.entry_points(value.get("entry_points", _BAD), ranges["conditions"]),
                      boxes=self.boxes(value.get("boxes", _BAD), kinds),
                      length=self.box(value.get("length", _BAD), "family.length", "length"),
                      keep=self.keep(value.get("keep", _BAD), channel_names))

    def range(self, value, where: str, least: int):
        if value is _BAD:
            return _BAD
        ends = [_whole(end) for end in value] if isinstance(value, list) and len(value) == 2 else [None]
        if None in ends or not least <= ends[0] <= ends[1]:
            self.problem(where, f"must be [lo, hi], whole numbers with {least} <= lo <= hi; got {_said(value)}.")
            return _BAD
        return tuple(ends)

    def kinds(self, value, conditions):
        """Each kind drawn and its weight. A family that can draw a condition draws at least one kind, as it names at
        least one entry point: a condition holds at least one component."""
        where = "family.kinds"
        if value is _BAD:
            return _BAD
        if not isinstance(value, dict):
            self.problem(where, f"must map each kind drawn to its weight, {{\"sin\": 1.0}}; got {_said(value)}.")
            return _BAD
        self.twice(value, where)
        read, good = {}, not getattr(value, "twice", ())
        for kind, weight in value.items():
            if kind not in SETTINGS:
                self.problem(_at(where, kind), f"not a kind; the kinds are {_listed(SETTINGS)}."
                                              f"{_nearest(kind, SETTINGS)}")
                good = False
            elif not _is_number(weight) or weight <= 0:
                self.problem(_at(where, kind), f"the weight it is drawn with must be a finite number above 0; got "
                                              f"{_said(weight)}.")
                good = False
            else:
                read[kind] = float(weight)
        if not good:
            return _BAD
        if not read and conditions is not _BAD and conditions[1] > 0:
            self.problem(where, f"the family draws up to {conditions[1]} conditions and no kind of component; give each "
                               f"kind drawn its weight.")
            return _BAD
        return {kind: read[kind] for kind in SETTINGS if kind in read}

    def entry_points(self, value, conditions):
        where = "family.entry_points"
        if value is _BAD:
            return _BAD
        if not isinstance(value, list):
            self.problem(where, f"must be a list of the entry points drawn, [\"F\"]; got {_said(value)}.")
            return _BAD
        named = {}
        read = [self.name(name, f"{where}[{i}]", named) for i, name in enumerate(value)]
        if any(name is _BAD for name in read):
            return _BAD
        if not read and conditions is not _BAD and conditions[1] > 0:
            self.problem(where, f"the family draws up to {conditions[1]} conditions and no entry point; name at least "
                               f"one.")
            return _BAD
        return tuple(read)

    def boxes(self, value, kinds):
        """A box for each setting of each kind drawn. A kind the family does not draw may keep its boxes, read as any
        other; nothing draws from them."""
        where = "family.boxes"
        if value is _BAD:
            return _BAD
        if not isinstance(value, dict):
            self.problem(where, f"must map each kind drawn to the boxes of its settings; got {_said(value)}.")
            return _BAD
        self.twice(value, where)
        read = {}
        for kind, boxes in value.items():
            if kind in SETTINGS:
                read[kind] = self.kind_boxes(boxes, _at(where, kind), kind)
            else:
                self.problem(_at(where, kind), f"not a kind; the kinds are {_listed(SETTINGS)}."
                                              f"{_nearest(kind, SETTINGS)}")
        for kind in () if kinds is _BAD else kinds:
            if kind not in value:
                self.problem(_at(where, kind), f"missing; each kind drawn has a box for each of its settings, "
                                              f"{_listed(_box_keys(kind))}.")
        return {kind: read[kind] for kind in SETTINGS if kind in read}

    def kind_boxes(self, value, where: str, kind: str) -> dict:
        """The boxes of one kind, those read; a box refused is left out, so that nothing is judged against it."""
        keys = _box_keys(kind)
        if not isinstance(value, dict):
            self.problem(where, f"must map each setting of a {kind} to its box; got {_said(value)}.")
            return {}
        self.keys(value, where, keys, holds=f"a {kind} has a box for each of {_listed(keys)}")
        read = {}
        for setting in keys:
            if setting in value:
                box = self.box(value[setting], _at(where, setting), setting)
                if box is not _BAD:
                    read[setting] = box
        return read

    def box(self, value, where: str, setting: str):
        """A ``Box`` of ``setting``, {lo, hi, scale}, or a ``Fixed`` value, {value}; a sign's is ``sign_box``'s. A box
        holds only what its setting may be."""
        if value is _BAD:
            return _BAD
        if setting == _SIGN:
            return self.sign_box(value, where)
        if not isinstance(value, dict):
            self.problem(where, f"must be a box, {{\"lo\": ..., \"hi\": ..., \"scale\": \"linear\" or \"log\"}}, or a "
                               f"fixed value, {{\"value\": ...}}; got {_said(value)}.")
            return _BAD
        words, floor = _subject(setting), _FLOORS.get(setting)
        if "value" in value:
            self.keys(value, where, ("value",), holds="a fixed setting holds value alone")
            fixed = value["value"]
            if not _is_number(fixed):
                self.problem(_at(where, "value"), f"must be a finite number; got {_said(fixed)}.")
                return _BAD
            if floor is not None and not _above(fixed, floor):
                self.problem(_at(where, "value"), f"{words} must be {_floor_words(floor)}; got {_said(fixed)}.")
                return _BAD
            return Fixed(float(fixed))
        self.keys(value, where, _BOX, holds="a box holds lo, hi and scale, or a fixed setting value alone")
        lo, hi, scale = (value.get(key, _BAD) for key in _BOX)
        good = all(part is not _BAD for part in (lo, hi, scale))
        for key, end in (("lo", lo), ("hi", hi)):
            if end is not _BAD and not _is_number(end):
                self.problem(_at(where, key), f"must be a finite number; got {_said(end)}.")
                good = False
        if scale is not _BAD and scale not in SCALES:
            self.problem(_at(where, "scale"), f"must be linear or log; got {_said(scale)}.")
            good = False
        if not good:
            return _BAD
        if not lo < hi:
            self.problem(where, f"lo must be below hi; got lo {_said(lo)} and hi {_said(hi)}.")
            return _BAD
        if scale == "log" and lo <= 0:
            self.problem(where, f"a log box needs lo above 0; got lo {_said(lo)}.")
            return _BAD
        if floor is not None and not _above(lo, floor):
            self.problem(where, f"{words} must be {_floor_words(floor)} all through its box; got lo {_said(lo)}.")
            return _BAD
        return Box(float(lo), float(hi), scale)

    def sign_box(self, value, where: str):
        """A sign's box: a ``Fixed`` sign, {value}, or a ``Choice`` of signs, {choice}, each sign at most once."""
        holds = "a sign's box holds value, 1 or -1, or choice, [1, -1]"
        if not isinstance(value, dict) or not ("value" in value or "choice" in value):
            self.problem(where, f"must be a fixed sign, {{\"value\": 1}} or {{\"value\": -1}}, or a choice, "
                               f"{{\"choice\": [1, -1]}}; got {_said(value)}.")
            return _BAD
        if "value" in value:
            self.keys(value, where, ("value",), holds=holds)
            sign = self.sign(value["value"], _at(where, "value"))
            return _BAD if sign is _BAD else Fixed(sign)
        self.keys(value, where, ("choice",), holds=holds)
        choice = value["choice"]
        signs = [_whole(one) for one in choice] if isinstance(choice, list) else []
        if not signs or any(one not in SIGNS for one in signs) or len(set(signs)) < len(signs):
            self.problem(_at(where, "choice"), f"must list the signs drawn, 1 and -1, each at most once; got "
                                              f"{_said(choice)}.")
            return _BAD
        return Choice(tuple(signs))

    def keep(self, value, channel_names):
        """The chance each channel is kept, above 0 and at most 1, every channel's and no other's, one at least at 1.
        With a channel's name refused, which names the channels hold cannot be told, and only the chances are judged."""
        where = "family.keep"
        if value is _BAD:
            return _BAD
        if not isinstance(value, dict):
            self.problem(where, f"must map every channel to the chance it is kept, {{\"x\": 1.0}}; got {_said(value)}.")
            return _BAD
        self.twice(value, where)
        read, good = {}, not getattr(value, "twice", ())
        for name, chance in value.items():
            if channel_names is not _BAD and name not in channel_names:
                self.problem(_at(where, name), f"no channel is named {name!r}; the channels are "
                                              f"{_listed(channel_names)}.{_nearest(name, channel_names)}")
                good = False
            elif not _is_number(chance) or not 0 < chance <= 1:
                self.problem(_at(where, name), f"the chance a channel is kept must be above 0 and at most 1; got "
                                              f"{_said(chance)}.")
                good = False
            else:
                read[name] = float(chance)
        for name in () if channel_names is _BAD else channel_names:
            if name not in value:
                self.problem(_at(where, name), "missing; every channel is given the chance it is kept.")
                good = False
        if good and read and 1.0 not in read.values():
            self.problem(where, "no channel is always kept; at least one is kept at 1.")
            good = False
        if not good:
            return _BAD
        return {name: read[name] for name in (list(read) if channel_names is _BAD else channel_names) if name in read}

    # ── the rules across the parts ──

    def named_conditions(self, conditions, recordings):
        """Each condition read, by its name, with the recordings that name it, as ``(index, recording)`` pairs. A
        recording that names a condition the file does not write is refused, and so is a condition read that no
        recording names. ``_BAD`` when which recordings are of which condition cannot be told: a list refused, a
        recording or its condition refused, or a recording that names a condition whose name was refused."""
        if conditions is _BAD or recordings is _BAD:
            return _BAD
        named = {condition.name: [] for condition in conditions if condition is not _BAD and condition.name is not _BAD}
        told = True
        for i, recording in enumerate(recordings):
            if recording is _BAD or recording.condition is _BAD:
                told = False
            elif recording.condition is None:
                continue
            elif recording.condition in named:
                named[recording.condition].append((i, recording))
            elif recording.condition in self.written_conditions:
                told = False
            else:
                self.problem(f"recordings[{i}].condition", f"no condition is named {recording.condition!r}; a recording "
                                                          f"names one of the file's conditions, or null for a "
                                                          f"spontaneous recording."
                                                          f"{_nearest(recording.condition, self.written_conditions)}")
                told = False
        if not told:
            return _BAD
        for i, condition in enumerate(conditions):
            if condition is not _BAD and condition.name is not _BAD and not named[condition.name]:
                self.problem(f"conditions[{i}]", f"no recording names the condition {condition.name!r}; name it in a "
                                                f"recording, or take it out.")
        return named

    def inside_the_recordings(self, conditions, named: dict) -> None:
        """Each step's and exponential's onset inside every recording of its condition, and each growing exponential
        within ``GROWTH_LIMIT`` over its condition's longest recording."""
        for i, condition in enumerate(conditions):
            if condition is _BAD or condition.name is _BAD or condition.components is _BAD:
                continue
            lengths = [(k, recording.length) for k, recording in named[condition.name] if recording.length is not _BAD]
            if not lengths:
                continue
            shortest = min(lengths, key=lambda pair: pair[1])
            longest = max(lengths, key=lambda pair: pair[1])
            for j, component in enumerate(condition.components):
                onset = None if component is _BAD else component.settings.get("onset")
                if onset is None:
                    continue
                where = f"conditions[{i}].components[{j}]"
                if onset >= shortest[1]:
                    self.problem(f"{where}.onset", f"the onset, {_said(onset)} s, must lie inside every recording of the "
                                                  f"condition {condition.name!r}; recordings[{shortest[0]}] is "
                                                  f"{_said(shortest[1])} s long.")
                tau = component.settings.get("tau")
                if component.kind == "exponential" and component.sign == 1 and tau is not None:
                    growth = (longest[1] - onset) / tau
                    if growth > GROWTH_LIMIT:
                        self.problem(where, f"the growing exponential of the condition {condition.name!r} would grow by "
                                           f"e^{growth:.4g} from its onset, {_said(onset)} s, to the end of its longest "
                                           f"recording, {_said(longest[1])} s, at a time constant of {_said(tau)} s; "
                                           f"a drive may grow by at most e^{GROWTH_LIMIT:g}.")

    def inside_the_family(self, conditions, recordings, named, family: Family) -> None:
        """The experiment's own recordings as one of the designs its family draws, each problem at the experiment's own
        place, naming the part of the family it leaves. The counts are judged only when which recordings are of which
        condition is told."""
        if named is not _BAD:
            self.counted("recordings", sum(r.condition is None for r in recordings), "spontaneous recordings",
                         family.spontaneous, "spontaneous")
            self.counted("conditions", len(conditions), "conditions", family.conditions, "conditions")
            for i, condition in enumerate(conditions):
                if condition is not _BAD and condition.name is not _BAD and named[condition.name]:
                    self.counted(f"conditions[{i}]", len(named[condition.name]),
                                 f"recordings of the condition {condition.name!r}", family.repeats, "repeats")
            self.counted("recordings", len(recordings), "recordings", family.recordings, "recordings")
        for i, condition in enumerate(() if conditions is _BAD else conditions):
            if condition is _BAD or condition.components is _BAD:
                continue
            self.counted(f"conditions[{i}].components", len(condition.components), "components", family.components,
                         "components")
            for j, component in enumerate(condition.components):
                if component is not _BAD:
                    self.component_inside(component, f"conditions[{i}].components[{j}]", family)
        for i, recording in enumerate(() if recordings is _BAD else recordings):
            if (family.length is not _BAD and recording is not _BAD and recording.length is not _BAD
                    and not _inside(recording.length, family.length)):
                self.problem(f"recordings[{i}].length", _outside(recording.length, family.length, "family.length",
                                                                " s"))

    def counted(self, where: str, count: int, what: str, allowed, key: str) -> None:
        if allowed is not _BAD and not allowed[0] <= count <= allowed[1]:
            self.problem(where, f"the number of {what}, {count}, is outside family.{key}, {allowed[0]} to "
                               f"{allowed[1]}.")

    def component_inside(self, component: ComponentSpec, where: str, family: Family) -> None:
        kind, entry_point = component.kind, component.entry_point
        if kind is not _BAD and family.kinds is not _BAD and kind not in family.kinds:
            drawn = _listed(family.kinds) if family.kinds else "no kind"
            self.problem(f"{where}.kind", f"the family does not draw {kind}; family.kinds holds {drawn}.")
        elif kind is not _BAD and family.boxes is not _BAD:
            boxes = family.boxes.get(kind, {})
            values = dict(component.settings)
            if kind == "exponential" and component.sign is not _BAD:
                values[_SIGN] = component.sign
            for setting, value in values.items():
                box = boxes.get(setting)
                if box is not None and not _inside(value, box):
                    self.problem(f"{where}.{setting}", _outside(value, box, f"family.boxes.{kind}.{setting}"))
        if entry_point is not _BAD and family.entry_points is not _BAD and entry_point not in family.entry_points:
            drawn = _listed(family.entry_points) if family.entry_points else "which names none"
            self.problem(f"{where}.entry_point", f"{entry_point!r} is not among family.entry_points, {drawn}.")

    def bounded_boxes(self, family: Family) -> None:
        """A growing exponential the family can draw within ``GROWTH_LIMIT`` over its longest recording: from the
        earliest onset to the end of the longest length, at the shortest time constant."""
        if (family.kinds is _BAD or "exponential" not in family.kinds or family.boxes is _BAD
                or family.length is _BAD):
            return
        boxes = family.boxes.get("exponential", {})
        onset, tau, sign = (boxes.get(key) for key in ("onset", "tau", _SIGN))
        if onset is None or tau is None or sign is None or not _inside(1, sign):
            return
        earliest, shortest, longest = _least(onset), _least(tau), _most(family.length)
        growth = (longest - earliest) / shortest
        if growth > GROWTH_LIMIT:
            self.problem("family.boxes.exponential", f"a growing exponential drawn from these boxes could grow by "
                                                    f"e^{growth:.4g}, from the earliest onset, {_said(earliest)} s, to "
                                                    f"the end of the longest recording, {_said(longest)} s, at the "
                                                    f"shortest time constant, {_said(shortest)} s; a drive may grow by "
                                                    f"at most e^{GROWTH_LIMIT:g}.")


# ── the writing ──────────────────────────────────────────────────────────────────────────────────────────────────────

def _document(experiment: Experiment) -> dict:
    """The JSON document of ``experiment``, its keys in the format's order. A mapping keyed by kinds, settings or
    channels is written in their order, and a key no such order holds last, so that reading it back refuses it."""
    document = {"schema_version": SCHEMA_VERSION, "model": experiment.model}
    if experiment.about:
        document["about"] = experiment.about
    document["frame_interval"] = experiment.frame_interval
    document["channels"] = [_channel_document(channel) for channel in experiment.channels]
    document["conditions"] = [{"name": condition.name,
                               "components": [_component_document(one) for one in condition.components]}
                              for condition in experiment.conditions]
    document["recordings"] = [{"condition": recording.condition, "length": recording.length}
                              for recording in experiment.recordings]
    family = experiment.family
    written = {key: list(getattr(family, key)) for key in _RANGES}
    written["kinds"] = _ordered(family.kinds, SETTINGS)
    written["entry_points"] = list(family.entry_points)
    written["boxes"] = {kind: {setting: _box_document(box) for setting, box in _ordered(boxes, _box_keys(kind)).items()}
                        for kind, boxes in _ordered(family.boxes, SETTINGS).items()}
    written["length"] = _box_document(family.length)
    written["keep"] = _ordered(family.keep, [channel.name for channel in experiment.channels])
    document["family"] = written
    return document


def _channel_document(channel: Channel) -> dict:
    document = {"name": channel.name, "expr": channel.expr}
    if channel.scale is not None:
        document["scale"] = channel.scale
    document["offset"] = channel.offset
    document["noise"] = channel.noise
    return document


def _component_document(component: ComponentSpec) -> dict:
    document = {"kind": component.kind, "entry_point": component.entry_point}
    document.update(_ordered(component.settings, SETTINGS.get(component.kind, ())))
    if component.kind == "exponential":
        document[_SIGN] = component.sign
    return document


def _box_document(box) -> dict:
    if isinstance(box, Box):
        return {"lo": box.lo, "hi": box.hi, "scale": box.scale}
    if isinstance(box, Fixed):
        return {"value": box.value}
    if isinstance(box, Choice):
        return {"choice": list(box.values)}
    raise TypeError(f"{box!r} is not a box")


def _ordered(mapping: dict, order) -> dict:
    """``mapping`` with the keys of ``order`` first, in that order, and every other key after them, as it stood."""
    return {**{key: mapping[key] for key in order if key in mapping},
            **{key: value for key, value in mapping.items() if key not in order}}


def _differences(given: Experiment, back: Experiment) -> list[ExperimentProblem]:
    """Each part of ``given`` that its text reads back as something else: an item of a list by its place, a part of the
    family by its name, and the whole part where no item of it differs alone."""
    places = []
    for one in fields(Experiment):
        mine, theirs = getattr(given, one.name), getattr(back, one.name)
        if not one.compare or mine == theirs:
            continue
        if isinstance(mine, Family):
            differ = [f"family.{part.name}" for part in fields(Family)
                      if getattr(mine, part.name) != getattr(theirs, part.name)]
        elif isinstance(mine, tuple) and len(mine) == len(theirs):
            differ = [f"{one.name}[{i}]" for i, (item, other) in enumerate(zip(mine, theirs)) if item != other]
        else:
            differ = []
        places += differ or [one.name]
    return [ExperimentProblem(place, f"{place}: would not read back as it was given.") for place in places]


# ── the sentences ────────────────────────────────────────────────────────────────────────────────────────────────────

def _message(opening: str, problems, where: str = "") -> str:
    """A refusal's message: the opening and the count of problems, then each problem's sentence on a line of its own."""
    count = f"{len(problems)} problem{'' if len(problems) == 1 else 's'}"
    return "\n".join((f"{opening}: {count}{where}.", *(problem.message for problem in problems)))


def _refusal(path: Path, problems) -> ExperimentRefusal:
    return ExperimentRefusal(_message("This experiment cannot be used", problems, f" in {path.name}"), problems)


def _listed(words) -> str:
    """``words`` as a sentence lists them: "a", "a and b", "a, b and c"."""
    words = [str(word) for word in words]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _holds(subject: str, keys, optional=()) -> str:
    """What a part holds, as a sentence says it: "a channel holds name and expr, and may hold scale, offset and noise"."""
    required = [key for key in keys if key not in optional]
    return f"{subject} holds {_listed(required)}" + (f", and may hold {_listed(optional)}" if optional else "")


def _said(value) -> str:
    """A value as the file writes it, so that a sentence shows what was typed: null, "text", 1e-11, NaN, [2, 1]."""
    try:
        said = json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        said = repr(value)
    return said if len(said) <= _SAID_AT_MOST else said[:_SAID_AT_MOST - 3] + "..."


def _nearest(word, words) -> str:
    near = difflib.get_close_matches(str(word), [str(one) for one in words], n=1, cutoff=_NEAREST)
    return f" The nearest is {near[0]}." if near else ""


def _subject(setting: str) -> str:
    """A setting as a sentence's subject, with its unit where the file fixes one: "the frequency, in Hz,"."""
    unit = _UNITS.get(setting)
    return f"{_WORDS[setting]}, in {unit}," if unit else _WORDS[setting]


def _outside(value, box, place: str, unit: str = "") -> str:
    """Why ``value`` is not inside ``box``, the box named by its place in the file and ``unit`` written after each
    number."""
    said = f"{_said(value)}{unit}"
    if isinstance(box, Box):
        return f"{said} is outside its box, {place}, {_said(box.lo)} to {_said(box.hi)}{unit}."
    if isinstance(box, Fixed):
        return f"{said} is not the value its box fixes, {place}, {_said(box.value)}{unit}."
    return f"{said} is not among the choice of its box, {place}, {_listed(box.values)}."


# ── the small rules ──────────────────────────────────────────────────────────────────────────────────────────────────

def _is_number(value) -> bool:
    """A finite int or float; a bool, a text and anything else are no number here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:                       # a whole number too large for a float
        return False


def _whole(value) -> int | None:
    """A whole number as the int it is, 8 and 8.0 alike; None for anything else."""
    return int(value) if _is_number(value) and float(value).is_integer() else None


def _is_name(value) -> bool:
    return isinstance(value, str) and _NAME.fullmatch(value) is not None


def _at(where: str, key) -> str:
    return f"{where}.{key}" if where else str(key)


def _above(value, floor) -> bool:
    bound, may_equal = floor
    return value >= bound if may_equal else value > bound


def _floor_words(floor) -> str:
    bound, may_equal = floor
    return f"{'at least' if may_equal else 'above'} {bound:g}"


def _box_keys(kind: str) -> tuple:
    """The settings a kind has a box for, in the order they are written: its settings, and an exponential's sign."""
    return SETTINGS.get(kind, ()) + ((_SIGN,) if kind == "exponential" else ())


def _inside(value, box) -> bool:
    if isinstance(box, Box):
        return box.lo <= value <= box.hi
    if isinstance(box, Fixed):
        return value == box.value
    return value in box.values


def _least(box) -> float:
    return box.lo if isinstance(box, Box) else box.value


def _most(box) -> float:
    return box.hi if isinstance(box, Box) else box.value


def _channel_names(channels):
    """The channels' names, in order, when every channel and its name was read; ``_BAD`` otherwise."""
    if channels is _BAD or any(channel is _BAD or channel.name is _BAD for channel in channels):
        return _BAD
    return tuple(channel.name for channel in channels)
