"""What a step says before it starts, as values: a fact and the order facts stand in, the reason beside the main
button, the line that says when the saved records were read, where a field's value came from, and how long something
takes, in a person's words; a row that picks what a step holds; what the first step holds and says, and what the
second does.

A fact is a marker with its lead word, one or two plain sentences, and, for what stops the start, the few words that go
beside the button. Every "Error." and every "Blocked." blocks and nothing else does, and a fact that says otherwise is
refused as it is made, so that a marker never disagrees with the button.

Nothing here imports the toolkit or the engine: a step's facts are worked out and tested as values, with no widget.
"""
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime

from core.refusals import Refusal, default_clause, require_at_least, require_positive

from .chain import model_label

#: The lead word of each marker, as a fact is shown.
LEADS = {"err": "Error.", "lock": "Blocked.", "warn": "Attention.", "info": "Information.", "fine": "Fine."}
#: The markers that stop the start.
BLOCKING = ("err", "lock")
#: Said among a page's own lines when it asks for a run while one is live, and beside a main button greyed by one.
LIVE_TEXT = "A run is live. Only one runs at a time."
#: What a page says of what it has not read yet, having been first opened while a run is live.
NOT_READ_YET_TEXT = "A run is live. Not read yet; read when it ends."
READ_TEXT = "The saved records were read at {}."
READ_LIVE_TEXT = "A run is live. Read at {}; read again when it ends."
NOTHING_TO_APPLY_TEXT = "Nothing to apply: these choices are in use."
#: The words beside the button of a start the engine refused.
REFUSED_BLOCKS = "the last start was refused"
ONE_BLOCKS_TEXT = "Cannot start yet: {}."
SEVERAL_BLOCK_TEXT = "Cannot start yet: {}, and {} more above."
#: The same, for a block that neither waiting nor an edit on the page lifts: the thing chosen itself cannot be used.
ONE_STOPS_TEXT = "Cannot start: {}."
SEVERAL_STOP_TEXT = "Cannot start: {}, and {} more above."


@dataclass(frozen=True)
class Fact:
    """One line of "Before you start": ``kind``, one of ``LEADS``; ``sentence``; and ``blocks``, the few words that go
    beside the button, which an "err" or a "lock" fact holds and no other does. ValueError for one that breaks this."""
    kind: str
    sentence: str
    blocks: str = ""

    def __post_init__(self):
        if self.kind not in LEADS:
            raise ValueError(f"not a marker of a fact: {self.kind!r}")
        if (self.kind in BLOCKING) != bool(self.blocks.strip()):
            raise ValueError(f"a {self.kind!r} fact {'must hold' if self.kind in BLOCKING else 'holds no'} "
                             f"words beside the button: {self.blocks!r}")


def refused_facts(sentences: Iterable[str], blocks: str = "") -> tuple[Fact, ...]:
    """What a refusal says among the facts, each of ``sentences`` the engine's own: an "Error." that stops the start, as
    the mark under its field does, for a marker never disagrees with the button; beside the button ``blocks``, or, for a
    refused start, that it was."""
    return tuple(Fact("err", sentence, blocks or REFUSED_BLOCKS) for sentence in sentences)


def ordered(facts: Iterable[Fact]) -> tuple[Fact, ...]:
    """The facts as they stand: those that block first, then the others, each group in the order handed in."""
    facts = tuple(facts)
    return tuple(fact for fact in facts if fact.blocks) + tuple(fact for fact in facts if not fact.blocks)


def reason_beside(facts: Sequence[Fact], *, live: bool, nothing_to_apply: bool) -> str:
    """The words beside the main button: a live run first, since nothing else can be done about that; then what blocks,
    the first by its words and the others counted; then that there is nothing to apply; else none."""
    if live:
        return LIVE_TEXT
    blocking = [fact.blocks for fact in ordered(facts) if fact.blocks]
    if not blocking:
        return NOTHING_TO_APPLY_TEXT if nothing_to_apply else ""
    final = blocking[0] in FINAL_BLOCKS          # the lead is the first block's, the one its words name
    if len(blocking) == 1:
        return (ONE_STOPS_TEXT if final else ONE_BLOCKS_TEXT).format(blocking[0])
    return (SEVERAL_STOP_TEXT if final else SEVERAL_BLOCK_TEXT).format(blocking[0], len(blocking) - 1)


def reading_words(read_at: datetime | None, *, live: bool) -> str:
    """The small line at the right of "Before you start": when the saved records were read, ``read_at`` (None for not
    yet), and that they are read again when a live run ends. A page not read and with no run live says nothing: it reads
    as it is shown."""
    if read_at is None:
        return NOT_READ_YET_TEXT if live else ""
    return (READ_LIVE_TEXT if live else READ_TEXT).format(f"{read_at.hour:02d}:{read_at.minute:02d}")


def origin_words(*, held: bool, at_source: bool, at_usual: bool, kept: bool, source: str = "plan",
                 name: str = "") -> str:
    """Where a field's value came from. ``held``: the source in use, a "plan", a "record" or a "run" called ``name``,
    holds the setting, and ``at_source`` says whether the form still has its value; that wins. Else ``kept``: put back
    from the settings file and not touched since. Else ``at_usual``: the form has the built-in value."""
    if held:
        return f"from {source} {name}".rstrip() if at_source else f"changed from the {source}"
    if kept:
        return "kept from last time"
    return "usual" if at_usual else "changed from the usual"


def _rounded(value: float) -> int:
    """``value`` to the nearest whole number, a half up: Python's own ``round`` takes a half to the even neighbour."""
    return math.floor(value + 0.5)


def _in_halves(halves: int, unit: str, one: str) -> str:
    """A length counted in halves of ``unit``, whose single is said ``one``: "a minute and a half", "2 hours"."""
    whole, half = divmod(halves, 2)
    if whole == 0:
        return f"half {one}"
    if whole == 1:
        return f"{one} and a half" if half else one
    return f"{whole} and a half {unit}s" if half else f"{whole} {unit}s"


def about_words(seconds: float) -> str:
    """How long something takes as a person says it: to the half minute below ten minutes, to the minute below an hour,
    to the half hour above. "" for a length that is no length, since a clock may be set back between a run's two
    ends and a history file is only as good as the file."""
    if not math.isfinite(seconds) or seconds <= 0:
        return ""
    if seconds < 600:
        halves = max(1, _rounded(seconds / 30))
        return "about " + _in_halves(halves, "minute", "a minute")
    minutes = _rounded(seconds / 60)
    if minutes < 60:
        return f"about {minutes} minutes"
    return "about " + _in_halves(_rounded(seconds / 1800), "hour", "an hour")


class _NotHeld:
    """What a selection row's step holds of it while it holds nothing that says the row's value."""

    def __repr__(self) -> str:
        return "NOT_HELD"


#: What a selection row's ``in_use`` answers while the step holds nothing it could compare the row with.
NOT_HELD = _NotHeld()
CHANGED_TEXT = "Changed, not applied. In use: {}."


def held_value(holder, name: str) -> object:
    """``name`` of what a step holds, read as a session's fields are read; ``NOT_HELD`` while it holds nothing, or
    holds something that has no such value."""
    return NOT_HELD if holder is None else getattr(holder, name, NOT_HELD)


@dataclass(frozen=True)
class SelectionRow:
    """A row whose value picks what its step holds. ``key`` is its field key; ``in_use`` answers what the step holds of
    it, or ``NOT_HELD``; ``chosen``, what the row shows now; ``words``, a value held as the line under the row names it.
    A row reads changed only against something held, so it never does while nothing is in use."""
    key: str
    in_use: Callable[[], object]
    chosen: Callable[[], object]
    words: Callable[[object], str] = str

    def changed(self) -> bool:
        """Whether the row shows something other than what is in use. Never raises: a value no comparison can be made
        with is no change a person made."""
        held = self.in_use()
        if held is NOT_HELD:
            return False
        try:
            return bool(self.chosen() != held)
        except Exception:                    # noqa: BLE001 -- what a session holds may be anything
            return False

    def line(self) -> str:
        """What the line under the row says while it reads changed: "Changed, not applied. In use: Nadrowski."."""
        return CHANGED_TEXT.format(self.words(self.in_use()))


def units_words(tokens: Iterable[str]) -> str:
    """Units as a sentence names them: in the order of the alphabet, whatever order a file or a person gave them."""
    return " ".join(sorted((str(token) for token in tokens), key=lambda token: (token.casefold(), token)))


#: The words beside the main button of the first step while the model chosen cannot be used, and while its list holds
#: no model at all, which nothing on the page lifts.
UNUSABLE_BLOCKS = "this model cannot be used"
NO_MODEL_BLOCKS = "no model can be trained"


#: How a number of things a family draws is written in words, up to nine; from ten in figures.
_NUMBER_WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
#: Each kind of drive component as the family's line names it, one and several.
_KIND_WORDS = {"sin": ("tone", "tones"), "triangular": ("triangular wave", "triangular waves"),
               "step": ("step", "steps"), "exponential": ("exponential", "exponentials")}
#: The part of each statistic set a sentence names, by the set's name, and the learned part.
SET_WORDS = {"generic": "the generic numbers", "features": "today's hand-made features"}
LEARNED_WORDS = "the learned part"
#: What the first step holds of an experiment, as "In use" says it.
TRAINED_FOR_TEXT = "Trained for the experiment {}; each recording is read by {}."


def _number_words(count: int) -> str:
    return _NUMBER_WORDS[count] if 0 <= count < len(_NUMBER_WORDS) else f"{count:,}"


def _span(lo, hi, unit: str = "") -> str:
    """Two ends as the family's line says them: "1 to 10 s", or the one value when they are the same."""
    said = f"{lo:g}" if lo == hi else f"{lo:g} to {hi:g}"
    return f"{said} {unit}".rstrip()


def _ends(box) -> "tuple | None":
    """A box's two ends, a fixed value's twice; None for anything else."""
    if hasattr(box, "lo") and hasattr(box, "hi"):
        return box.lo, box.hi
    if hasattr(box, "value"):
        return box.value, box.value
    return None


def family_words(family, frame_interval: float) -> str:
    """The designs a family draws, in one line, the frame interval being the experiment's: "up to 32 recordings of 1 to
    10 s, spontaneous and driven at one or two tones from 2.26 to 226 Hz, 1 ms frames". The recordings in all, their
    lengths, whether they are spontaneous, driven or both, the components of a drive in words and by their kind, the
    frequencies a tone is drawn from, and the frames. Read from the family's fields alone."""
    least, most = family.recordings
    counted = f"up to {most:,}" if least <= 1 < most else _span(least, most)
    many = "recording" if most == 1 else "recordings"
    ends = _ends(family.length)
    said = f"{counted} {many}" + (f" of {_span(*ends, 's')}" if ends is not None else "")
    spontaneous, driven = family.spontaneous[1] > 0, family.conditions[1] > 0
    if spontaneous and not driven:
        said += ", spontaneous"
    elif driven:
        low, high = family.components
        kinds = [kind for kind in family.kinds if kind in _KIND_WORDS]
        nouns = _KIND_WORDS[kinds[0]] if len(kinds) == 1 else ("drive component", "drive components")
        count = (_number_words(low) if low == high else
                 f"{_number_words(low)} or {_number_words(high)}" if high == low + 1 else
                 f"{_number_words(low)} to {_number_words(high)}")
        said += f", {'spontaneous and driven' if spontaneous else 'driven'} at {count} {nouns[0 if high == 1 else 1]}"
        frequency = _ends((family.boxes.get("sin") or family.boxes.get("triangular") or {}).get("freq"))
        if frequency is not None:
            said += f" from {_span(*frequency, 'Hz')}"
    return f"{said}, {float(frame_interval) * 1000:g} ms frames"


def sets_words(sets, learned: bool) -> str:
    """What each recording is read by, as a sentence names it: "the generic numbers and the learned part"; a set read in
    part by the groups or numbers chosen from it, "the generic numbers (spectrum and peak)"."""
    named = []
    for name, only in sets or ():
        words = SET_WORDS.get(name, f"the {name} set")
        named.append(f"{words} ({_joined(list(only))})" if only else words)
    if learned:
        named.append(LEARNED_WORDS)
    return _joined(named) or "nothing"


def _joined(words) -> str:
    """Words joined as a sentence lists them: "a", "a and b", "a, b and c"."""
    words = [str(word) for word in words]
    return " and ".join(words) if len(words) < 3 else f"{', '.join(words[:-1])} and {words[-1]}"


def model_in_use(draft, units_said: str) -> tuple[str, str]:
    """What the first step holds, as "In use" says it: the model's name, and one sentence of the experiment it is
    trained for and what each recording is read by, then ``units_said``, the units and where they come from; ``("",
    "")`` while it holds nothing. A draft a chain of today's design put in use, which names no experiment, says the
    kind of observation and the rotation in place of the experiment. Read from the draft held, as a session's fields
    are read: what it does not say is left out."""
    if draft is None:
        return "", ""
    experiment = getattr(draft, "experiment", "")
    if isinstance(experiment, str) and experiment:
        parts = [TRAINED_FOR_TEXT.format(experiment, sets_words(getattr(draft, "sets", ()),
                                                                getattr(draft, "learned", False) is True))]
        if units_said:
            parts.append(f"Units {units_said}.")
        return model_label(getattr(draft, "model", None)), " ".join(parts)
    parts = []
    numbers = [getattr(draft, name, None) for name in ("chi_n_freqs", "chi_k_pad", "chi_max_cycles")]
    if getattr(draft, "chi_mode", None) is True:
        if all(isinstance(number, (int, float)) and not isinstance(number, bool) for number in numbers):
            parts.append(f"Frequency response, {numbers[0]} driven recordings in {numbers[1]} slots, lock-in limit "
                         f"{numbers[2]:g} drive cycles.")
        else:
            parts.append("Frequency response.")
    elif getattr(draft, "chi_mode", None) is False:
        parts.append("Set by the bounds file.")
    rotation = getattr(draft, "reparam_rotate", None)
    if isinstance(rotation, bool):
        parts.append("Rotation on." if rotation else "Rotation off.")
    if units_said:
        parts.append(f"Units {units_said}.")
    return model_label(getattr(draft, "model", None)), " ".join(parts)


#: What step 1's "In use" adds after a Resume, while the session runs as the resumed training was kept.
RESUMED_TEXT = "Runs on {} as the resumed training was kept{}, until step 1 or step 2 is applied again."
RESUMED_WIDTH = ", {:,} simulations at a time"
DEVICE_WORDS = {"cpu": "the processor", "cuda": "the graphics card"}


def resumed_words(device: "str | None", width: "int | None") -> str:
    """The sentence step 1's "In use" adds after a Resume: the device the session now uses, by the kind of device
    ("cpu", "cuda"), and the width, when it is the kept training's own; "" for a device of no kind known."""
    if device not in DEVICE_WORDS:
        return ""
    return RESUMED_TEXT.format(DEVICE_WORDS[device], RESUMED_WIDTH.format(width) if width else "")


def model_facts(*, usable_reason: str, field_facts: Sequence[Fact], plan_lines: Sequence[Fact] = (),
                usable_blocks: str = "") -> tuple[Fact, ...]:
    """The facts of the first step: that the model chosen cannot be used, when ``usable_reason`` says why, with
    ``usable_blocks`` beside the main button (that the model cannot be used, when it says nothing); then those of its
    fields; then what the plan in use says. Those that block come first."""
    lead = (Fact("err", usable_reason, usable_blocks or UNUSABLE_BLOCKS),) if usable_reason else ()
    return ordered((*lead, *field_facts, *plan_lines))


# ── the second step, Prior ──
#: The longest a prior's build is believed to have taken: two times of a run further apart than this, or a length
#: below nothing, come from a clock that was set wrong, and say nothing of how long a build takes.
LONGEST_BUILD_S = 7 * 24 * 3600
BUILD_WORDS = "Build a new prior"
LOAD_WORDS = "Load this prior"
NEEDS_A_MODEL = "Needs a model: apply one in step 1, Model and options."
NEEDS_A_MODEL_BLOCKS = "needs a model"
NO_BOUNDS_TEXT = "Choose a bounds file."
NO_BOUNDS_BLOCKS = "no bounds file is chosen"
BOUNDS_BLOCKS = "the bounds file cannot be read"
NO_PRIOR_TEXT = "Choose a saved prior."
NO_PRIOR_BLOCKS = "no saved prior is chosen"
NONE_SAVED_TEXT = "No prior is saved yet: build one with 'Build a new prior instead…'."
NONE_SAVED_BLOCKS = "no prior is saved yet"
PRIOR_BLOCKS = "the prior cannot be read"
OTHER_MODEL_TEXT = "This prior was made for the model {}."
OTHER_MODEL_BLOCKS = "this prior is for another model"
#: A model whose prior its twin's stability screen screens, the built-in model it shares its parameters with.
TWIN_SCREEN_TEXT = ("The prior is screened by the {} model's stability screen, which shares this model's parameters, "
                    "until PRISM screens with the model's own simulator.")
TYPED_BY_HAND = "limits typed by hand"
SAME_FILE_TEXT = "Built on {}, the bounds file selected."
OTHER_FILE_TEXT = "Built on {}; the bounds file selected is {}."
CHECK_PASSES_TEXT = ("PRISM's own check compares only the model's parameters and their limits, which these two files "
                     "share, so the load goes through.")
CHECK_REFUSES_TEXT = ("PRISM's own check compares only the model's parameters and their limits, which differ between "
                      "these two files, so PRISM will refuse the load.")
EDITED_TEXT = "Built on {} as it was then; the file has been edited since."
EDITED_REFUSES_TEXT = "Its parameters or their limits have changed with it, so PRISM will refuse the load."
TYPED_TEXT = "Built on limits typed by hand."
TYPED_REFUSES_TEXT = ("The bounds file selected differs from them in the model's parameters or their limits, so PRISM "
                      "will refuse the load.")
NO_SETS_TEXT = "No saved simulation set was made with this prior."
ONE_SET_TEXT = "1 saved simulation set was made with this prior; it holds {:,} batches."
SETS_TEXT = "{} saved simulation sets were made with this prior; the largest holds {:,} batches."
COST_TEXT = "Tests {:,} candidates ({:,} rounds of {:,}){}, then walks outward until {:,} stable sets are collected."
STEPS_TEXT = ", each integrated over {:,} steps"
NEVER_BUILT_TEXT = "No prior has been built on this computer yet, so the time is not known."
NO_LENGTH_TEXT = "The last build on this computer has no length that can be read, so the time is not known."
TOOK_TEXT = "{}: the last build on this computer took {}."
ONE_OTHER_TEXT = ("A new prior cannot continue a saved simulation set: the saved set for this model was made with "
                  "another prior.")
OTHERS_TEXT = ("A new prior cannot continue a saved simulation set: the {} saved sets for this model were made with "
               "other priors.")
#: How a posterior trained on a bounds file reads, by the kind of observation a configuration made from it has.
READS = {"chi": "a frequency response", "forced": "a spontaneous recording and one driven recording",
         "spontaneous": "a spontaneous recording only"}
PARAMETERS_TEXT = "{} parameters: {} of the model ({}) and {} {} ({})."
MODEL_ONLY_TEXT = "{} parameters, all of the model ({})."
FORCING_TEXT = "It has a forcing section."
NO_FORCING_TEXT = "It has no forcing section."
READS_TEXT = "With the kind of observation applied in step 1, a posterior trained on it reads: {}."
SAVED_PRIOR_TEXT = "Made {}, for {}: {} parameters, built on {}."
PRIOR_IN_USE_TEXT = "Built on {}, {} parameters. Saved as a record."
NOTHING_HELD_TEXT = "Choose a bounds file, then load a saved prior or build a new one."


def length_words(seconds: float) -> str:
    """A length a run took, to the second, as a clock says it: "45 s", "1 min 32 s", "12 min", "1 h 5 min"."""
    whole = max(0, math.floor(seconds + 0.5))
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes} min" if minutes else f"{hours} h"
    if minutes:
        return f"{minutes} min {secs} s" if secs else f"{minutes} min"
    return f"{secs} s"


def build_length(took) -> "float | None":
    """How long the last build took, in seconds, from ``took``, the run history's answer (its length and its name, or
    None for no build): None for none, and for a length a clock set wrong gave, below nothing or past the longest a
    build is believed to take."""
    try:
        seconds = float(took[0])
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    return seconds if math.isfinite(seconds) and 0 < seconds <= LONGEST_BUILD_S else None


def build_words(took) -> str:
    """The build's main button, named for its outcome, with how long the last build took when that can be read: "Build
    a new prior (about a minute and a half)"."""
    seconds = build_length(took)
    return f"{BUILD_WORDS} ({about_words(seconds)})" if seconds is not None else BUILD_WORDS


def bounds_words(params: Sequence[str], scales: Sequence[str], forcing: bool, mode: "str | None") -> str:
    """What a bounds file is, under its list: its parameters, the model's and the scales, named in the file's order;
    whether it has a forcing section; and how a posterior trained on it reads, by ``mode``, the kind of observation of a
    configuration made from it, said only for a ``mode``: a draft that trains for an experiment reads what the
    experiment records, not what the file declares, and hands None. A file with no scale names none."""
    scale = "scale" if len(scales) == 1 else "scales"
    if scales:
        named = PARAMETERS_TEXT.format(len(params) + len(scales), len(params), ", ".join(params), len(scales), scale,
                                       ", ".join(scales))
    else:
        named = MODEL_ONLY_TEXT.format(len(params), ", ".join(params))
    reads = () if mode is None else (READS_TEXT.format(READS.get(mode, mode)),)
    return " ".join((named, FORCING_TEXT if forcing else NO_FORCING_TEXT, *reads))


def saved_prior_words(made: str, model: str, parameters: int, built_on: "str | None") -> str:
    """A saved prior, under its list: when it was made, its model by its name, how many parameters it was made for and
    the bounds file it was built on."""
    return SAVED_PRIOR_TEXT.format(made, model_label(model), parameters,
                                   TYPED_BY_HAND if built_on is None else built_on)


def prior_in_use(label: str, built_on: "str | None", parameters: int) -> tuple[str, str]:
    """What the second step holds, as "In use" says it: the prior's label, and the bounds file its record was built on,
    with how many parameters it holds; ``("", "")`` while it holds none."""
    if not label:
        return "", ""
    return label, PRIOR_IN_USE_TEXT.format(TYPED_BY_HAND if built_on is None else built_on, parameters)


def _bounds_fact(built_on: "str | None", selected: str, edited: bool, same_box: bool) -> Fact:
    """The bounds file a saved prior was built on, against the one selected: said, never blocking, for the engine is
    the one that refuses a load."""
    if built_on is None:
        return Fact("info", TYPED_TEXT) if same_box else Fact("warn", f"{TYPED_TEXT} {TYPED_REFUSES_TEXT}")
    if built_on != selected:
        return Fact("warn", f"{OTHER_FILE_TEXT.format(built_on, selected)} "
                            f"{CHECK_PASSES_TEXT if same_box else CHECK_REFUSES_TEXT}")
    if edited:
        return Fact("warn", EDITED_TEXT.format(built_on) + ("" if same_box else f" {EDITED_REFUSES_TEXT}"))
    return Fact("fine", SAME_FILE_TEXT.format(built_on))


def _sets_fact(batches: Sequence[int]) -> Fact:
    """The simulation sets made with a saved prior, by the batches each holds."""
    if not batches:
        return Fact("info", NO_SETS_TEXT)
    if len(batches) == 1:
        return Fact("info", ONE_SET_TEXT.format(batches[0]))
    return Fact("info", SETS_TEXT.format(len(batches), max(batches)))


def _length_fact(took) -> Fact:
    """How long a build takes: what the last build on this computer took."""
    if took is None:
        return Fact("info", NEVER_BUILT_TEXT)
    seconds = build_length(took)
    if seconds is None:
        return Fact("info", NO_LENGTH_TEXT)
    said = about_words(seconds)
    return Fact("info", TOOK_TEXT.format(said[:1].upper() + said[1:], length_words(seconds)))


def prior_facts(*, view: str, needs: bool = False, bounds_error: str = "", bounds_blocks: str = BOUNDS_BLOCKS,
                prior_error: str = "", prior_blocks: str = PRIOR_BLOCKS, record_model: "str | None" = None,
                model: "str | None" = None, twin: "str | None" = None, built_on: "str | None" = None,
                selected: str = "", edited: bool = False,
                same_box: bool = True, sets_of_prior: "Sequence[int] | None" = None, rounds: "int | None" = None,
                batch: "int | None" = None, stable: "int | None" = None, steps: "int | None" = None, took=None,
                sets_for_model: int = 0, attention: Sequence[str] = (), others_pending: Sequence[str] = (),
                name_facts: Sequence[Fact] = (), field_facts: Sequence[Fact] = (),
                plan_lines: Sequence[Fact] = ()) -> tuple[Fact, ...]:
    """The facts of the second step, in the order of its table, those that block first. ``view`` is "saved" or
    "build". ``needs``: no model is applied, so nothing can be made. ``bounds_error`` and ``prior_error`` say why the
    bounds file or the saved prior chosen cannot be used, each with the words beside the button. ``twin``, the built-in
    model whose stability screen screens the prior of ``model``, for a model trained on sets of recordings, said in a
    build and of a saved prior made for it, which is then no prior of another model. A saved prior:
    ``record_model``, the model its record was made for, against ``model``, the one applied; ``built_on``, the bounds
    file it was built on (None for limits typed by hand), against ``selected``, the file the list selects, "" for none,
    with ``edited`` (the same file, edited since) and ``same_box`` (its parameters and their limits are the selected
    file's); with no file selected the record is compared with none, and what it was built on is said only in "In use"
    and under the list of saved priors; ``sets_of_prior``, the batches of
    each saved simulation set made with it, None for not read. A build: ``rounds``, ``batch`` and ``stable`` give what
    it costs, ``steps`` the steps each candidate is integrated over when they are known, any of the three None leaves
    the cost out; ``took``, the run history's last build, how long it takes; ``sets_for_model``, the saved simulation
    sets of the model, which a new prior cannot continue. Then ``attention``, what the configuration in use asks a
    person to know; ``others_pending``, the sentences of the steps before it whose changes are not applied, which do not
    block; the name's and the fields' facts; and what the plan in use says."""
    facts = [Fact("lock", NEEDS_A_MODEL, NEEDS_A_MODEL_BLOCKS)] if needs else []
    if bounds_error:
        facts.append(Fact("err", bounds_error, bounds_blocks))
    screened = Fact("info", TWIN_SCREEN_TEXT.format(model_label(twin))) if twin is not None else None
    if view == "saved":
        if prior_error:
            facts.append(Fact("err", prior_error, prior_blocks))
        elif record_model is not None and model is not None and record_model not in (model, twin):
            facts.append(Fact("err", OTHER_MODEL_TEXT.format(model_label(record_model)), OTHER_MODEL_BLOCKS))
        else:
            if record_model is not None and not bounds_error and selected:
                facts.append(_bounds_fact(built_on, selected, edited, same_box))
            if screened is not None and record_model == twin:
                facts.append(screened)
            if sets_of_prior is not None:
                facts.append(_sets_fact(sets_of_prior))
    else:
        if screened is not None:
            facts.append(screened)
        if None not in (rounds, batch, stable):
            facts.append(Fact("info", COST_TEXT.format(rounds * batch, rounds, batch,
                                                       STEPS_TEXT.format(steps) if steps else "", stable)))
        facts.append(_length_fact(took))
        if sets_for_model == 1:
            facts.append(Fact("info", ONE_OTHER_TEXT))
        elif sets_for_model > 1:
            facts.append(Fact("info", OTHERS_TEXT.format(sets_for_model)))
    facts += [Fact("warn", sentence) for sentence in attention]
    facts += [Fact("warn", said) for said in others_pending if said]
    return ordered((*facts, *name_facts, *field_facts, *plan_lines))


# ── the third step, Training ──
START_WORDS = "Start training"
NEEDS_A_PRIOR = "Needs a prior: build or load one in step 2, Prior."
NEEDS_A_PRIOR_BLOCKS = "needs a prior"
USES_TEXT = "Model {}; bounds file {}; prior {}; {}; rotation {}."
#: What a training's observation is, by the kind of observation of the configuration in use.
USES_KIND = {"chi": "frequency response with {} slots", "forced": "a spontaneous recording and one driven recording",
             "spontaneous": "a spontaneous recording only"}
BUDGET_TEXT = "{:,} batches of {:,} make {:,} simulations. Each simulates {}."
#: What each simulation of a training simulates, by the kind of observation; the frequency response's driven
#: recordings run from the fewest an observation holds to its slots.
EACH_SIMULATES = {"chi": "one spontaneous recording and {} to {} driven recordings",
                  "forced": "one spontaneous recording and one driven recording",
                  "spontaneous": "one spontaneous recording"}
LEAST_DRIVEN = 2
DRIVEN_EACH_TEXT = "one spontaneous recording and its driven recordings"
CONTINUES_TEXT = "Continues the saved simulation set: {:,} of {:,} batches are done."
NO_SIMULATIONS_TEXT = "No simulations this time: the saved {:,} are used."
NO_SIMULATIONS_BATCHES_TEXT = "No simulations this time: the saved {:,} batches are used."
NONE_SAVED_SET_TEXT = "Starts a new simulation set; none is saved for this model yet."
ONE_NOT_MATCHING_TEXT = "Starts a new simulation set. 1 saved set for this model does not match these settings:"
NOT_MATCHING_TEXT = "Starts a new simulation set. {} saved sets for this model do not match these settings:"
SET_DIFFERS_TEXT = "the set of {:,} batches ({}) differs in {}"
SET_SAID_TEXT = "the set of {:,} batches ({}): {}"
#: A saved set that differs in nothing: only a folder renamed by hand can be one.
NO_DIFFERENCE_TEXT = "No setting differs: its folder was renamed by hand, so a training does not find it."
DIFFERENCE_TEXT = "{}: {} here, {} in this set"
NOT_SAVED_TEXT = "The simulations of this training are not saved, so no saved simulation set is continued."
SETS_UNREAD_TEXT = "The saved simulation sets could not be read: {}."
NOTHING_TO_CONTINUE_TEXT = "There is no saved simulation set to continue."
NOTHING_TO_CONTINUE_BLOCKS = "there is nothing to continue"
WOULD_CONTINUE_TEXT = "A saved simulation set would be continued."
WOULD_CONTINUE_BLOCKS = "a saved simulation set would be continued"
FIT_SAVED_TEXT = "The fit is saved after every epoch, so a stop or a failure keeps it."
READ_BACK_TEXT = "A resume first reads the simulation set back, about four minutes at full size."
FIT_LOST_TEXT = ("A training whose simulation set is not kept cannot be resumed: a stop or a failure during the fit "
                 "loses it.")
SIMULATION_TAKES_TEXT = "Simulation: {}: {}."
FIT_TAKES_TEXT = "Fit: {} for {:,} epochs: {}."
EPOCH_TAKES_TEXT = "Fit: {}."
NO_ESTIMATE_TEXT = ("No time estimate: no training of this size has run on this computer, and the timing of a short "
                    "fit has not been run.")
PENDING_TEXT = "Step {}, {}, has changes that are not applied. This run uses what is in use: {}."
#: The same, for a step that holds nothing: there is nothing in use to name.
PENDING_NOTHING_TEXT = "Step {}, {}, has changes that are not applied."
POSTERIOR_IN_USE_TEXT = "{:,} epochs, network {} by {}, on {:,} simulations, prior {}. Saved as a record."
POSTERIOR_SAVED_TEXT = "Saved as a record."
FROM_ROUND_TEXT = "From a narrowing round."
LIMIT_REACHED_TEXT = "The fit reached the epoch limit; the network kept is its last epoch's."
NO_POSTERIOR_TEXT = "Start a training to make a posterior."
#: The states of the saved simulation sets in which a training continues the set of its own settings.
CONTINUING = ("resume_partial", "resume_complete")


def _whole(value) -> "int | None":
    """``value`` as a whole number above nothing a sentence can count, or None: a truth value, a fraction, a number
    a float cannot hold, or anything else is none."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


def uses_words(*, model, bounds, prior: str, kind, slots, rotate) -> str:
    """What a training uses, in one sentence: the model by its name, the bounds file (``""`` for limits typed by hand),
    the prior by its label, the kind of observation with its slots, and the rotation."""
    if kind == "chi":
        held = _whole(slots)
        observed = USES_KIND["chi"].format(f"{held:,}") if held else "frequency response"
    else:
        observed = USES_KIND.get(kind, str(kind))
    return USES_TEXT.format(model_label(model), bounds or TYPED_BY_HAND, prior, observed,
                            "on" if rotate is True else "off" if rotate is False else "unknown")


def budget_words(batches, width, kind, slots) -> str:
    """How many simulations a training makes, from its ``batches`` and the simulations of each, ``width``, and what each
    simulates by the kind of observation; "" while either count is not known."""
    batches, width = _whole(batches), _whole(width)
    if batches is None or width is None:
        return ""
    if kind == "chi":
        held = _whole(slots)
        each = EACH_SIMULATES["chi"].format(LEAST_DRIVEN, held) if held is not None else DRIVEN_EACH_TEXT
    else:
        each = EACH_SIMULATES.get(kind, "one observation")
    return BUDGET_TEXT.format(batches, width, batches * width, each)


def _raw_lines(fields) -> tuple:
    """What a saved set differs in, by the names its identity gives the entries, for a set the page named no lines
    of."""
    return tuple(DIFFERENCE_TEXT.format(one.get("field"), one.get("mine"), one.get("theirs")) if isinstance(one, dict)
                 else str(one) for one in (fields or ()))


def of_this_model(diffs) -> list:
    """The saved sets of ``diffs`` made for the model in use: a set whose model differs is another model's."""
    try:
        held = list(diffs or ())
    except TypeError:
        return []
    return [one for one in held
            if not any(isinstance(field, dict) and field.get("field") == "model"
                       for field in getattr(one, "fields", ()) or ())]


def _unmatched_fact(sets, differences) -> Fact:
    """The saved sets of this model a new set is started beside, each with what it differs in: the lines the page
    named for it in ``differences``, by the set's name, else its identity's own names."""
    head = ONE_NOT_MATCHING_TEXT if len(sets) == 1 else NOT_MATCHING_TEXT.format(len(sets))
    said = []
    for one in sets:
        batches = getattr(one, "batches", None)
        count = batches if isinstance(batches, int) and not isinstance(batches, bool) else 0
        state = "complete" if getattr(one, "complete", False) else "partial"
        fields = getattr(one, "fields", ()) or ()
        lines = differences.get(getattr(one, "name", None)) if isinstance(differences, dict) else None
        lines = tuple(lines) if lines else _raw_lines(fields)
        said.append(SET_DIFFERS_TEXT.format(count, state, "; ".join(lines)) if fields and lines
                    else SET_SAID_TEXT.format(count, state, "; ".join(lines) or NO_DIFFERENCE_TEXT))
    return Fact("warn", " ".join((head, *(f"{one[:1].upper()}{one[1:].rstrip('.')}." for one in said))))


def continue_facts(reading, *, never: bool, resume: str, batches, differences=None) -> list:
    """What a training does with the saved simulation sets, as the last reading found them, ``reading`` (a training's
    reading of them, or None for none made); and what the choice "Continue or start new", ``resume``, stops. With
    ``never`` the simulations are not saved, and nothing is read. ``differences``: what each set of this model that
    does not match differs in, as the page names it, by the set's name."""
    if never:
        return [Fact("warn", NOT_SAVED_TEXT)]
    if reading is None:
        return []
    error = getattr(reading, "checkpoint_error", None)
    if error:
        return [Fact("warn", SETS_UNREAD_TEXT.format(str(error).rstrip(".")))]
    state, facts = getattr(reading, "checkpoint", None), []
    done = _whole(getattr(reading, "batches_done", None))
    if state == "resume_partial" and done is not None and _whole(batches) is not None:
        facts.append(Fact("fine", CONTINUES_TEXT.format(done, batches)))
    elif state == "resume_complete" and done is not None:
        width = _whole(getattr(reading, "width", None))
        facts.append(Fact("fine", NO_SIMULATIONS_TEXT.format(done * width) if width is not None
                          else NO_SIMULATIONS_BATCHES_TEXT.format(done)))
    elif state in ("new", "new_with_siblings"):
        sets = of_this_model(getattr(reading, "sibling_diffs", ()))
        facts.append(_unmatched_fact(sets, differences) if sets else Fact("info", NONE_SAVED_SET_TEXT))
    if resume == "require" and state in ("new", "new_with_siblings"):
        facts.append(Fact("err", NOTHING_TO_CONTINUE_TEXT, NOTHING_TO_CONTINUE_BLOCKS))
    elif resume == "never" and state in CONTINUING:
        facts.append(Fact("err", WOULD_CONTINUE_TEXT, WOULD_CONTINUE_BLOCKS))
    return facts


def _pace(estimate) -> "tuple[float, str] | None":
    """A pace the run history gives, its seconds and its words, or None for one that says no length."""
    try:
        seconds, words = estimate
        seconds = float(seconds)
    except (TypeError, ValueError, OverflowError):
        return None
    return (seconds, str(words)) if math.isfinite(seconds) and seconds > 0 else None


def how_long_words(*, per_batch=None, per_epoch=None, batches=0, epochs=None) -> str:
    """How long a training should take: its ``batches`` still to simulate at the pace ``per_batch``, and its fit at the
    pace ``per_epoch`` for ``epochs``, each pace as the run history says it, its seconds and its words; each half left
    out when it is not known, and both together said to be unknown."""
    said = []
    pace, count = _pace(per_batch), _whole(batches)
    if pace is not None and count is not None:
        about = about_words(pace[0] * count)
        if about:
            said.append(SIMULATION_TAKES_TEXT.format(about, pace[1]))
    pace, held = _pace(per_epoch), _whole(epochs)
    if pace is not None:
        about = about_words(pace[0] * held) if held is not None else ""
        said.append(FIT_TAKES_TEXT.format(about, held, pace[1]) if about else EPOCH_TAKES_TEXT.format(pace[1]))
    return " ".join(said) or NO_ESTIMATE_TEXT


def pending_words(number: int, name: str, held: str) -> str:
    """Another step whose page shows changes it has not applied: this run uses what that step holds, ``held``; of a
    step that holds nothing, "" here, the changes alone are said."""
    return PENDING_TEXT.format(number, name, held) if held else PENDING_NOTHING_TEXT.format(number, name)


@dataclass(frozen=True)
class RemoveQuestion:
    """What a table of rows asks before it drops a row that holds something typed: the question's ``title`` and
    ``sentence``, the answer that keeps the row, ``keep``, which is preselected, and the one that removes it,
    ``remove``. The title without its question mark names the row's remove button."""
    title: str
    sentence: str
    keep: str
    remove: str


@dataclass(frozen=True)
class TableWords:
    """A ruled table as words: the titles of its ``columns`` and its ``rows``, each a cell's words to a column. The
    columns in ``right`` hold numbers and stand at the right; the rows in ``headings`` are headings over the rows after
    them, their words in the first cell and the other cells empty, set across the table's width. ``caption`` stands
    above the table and ``footnote`` below it, both in the small type. ValueError for a row of another length, a
    heading that holds words past its first cell, or a column or a row named that is not there."""
    columns: tuple
    rows: tuple
    right: frozenset = frozenset()
    headings: frozenset = frozenset()
    caption: str = ""
    footnote: str = ""

    def __post_init__(self):
        count = len(self.columns)
        if any(len(row) != count for row in self.rows):
            raise ValueError(f"a row of another length than the table's {count} columns")
        if any(not 0 <= column < count for column in self.right):
            raise ValueError(f"a column at the right that the table does not hold: {sorted(self.right)}")
        if any(not 0 <= row < len(self.rows) for row in self.headings):
            raise ValueError(f"a heading row that the table does not hold: {sorted(self.headings)}")
        if any(any(cell for cell in self.rows[row][1:]) for row in self.headings):
            raise ValueError("a heading holds its words in its first cell alone")


#: The kinds of a dimensional parameter that a configuration names a unit for.
UNIT_KINDS = ("length", "time", "force")
#: The unit of the one input a box assumes, its temperature, in kelvin as its bounds file gives it.
ASSUMED_UNIT = "K"


def parameter_units(rescale_kinds, units, assumed=()) -> dict:
    """Each parameter's unit, by its name: a dimensional one by its kind (``rescale_kinds``, its name to "length",
    "time", "force" or None) in the configuration's unit of that kind (``units``, a kind to its unit or None), an
    assumed one, a temperature, in kelvin; "" where a parameter has none. A parameter named in neither, one of the
    model's own, has no unit and is left out: a caller reads ``.get(name, "")``. Reads nothing."""
    said = {name: (units.get(kind) or "") if kind in UNIT_KINDS else "" for name, kind in rescale_kinds.items()}
    said.update({name: ASSUMED_UNIT for name in assumed})
    return said


def posterior_in_use(label: str, training, config, prior: str, narrowed: bool = False) -> tuple[str, str]:
    """What the third step holds, as "In use" says it: the posterior's label, and from its record how many epochs it
    was fitted for, its network, the simulations it was trained on and its prior, that it came from a narrowing round
    when ``narrowed``, and that a fit that ran past its limit, which a fit reaches only by running one epoch more, kept
    its last epoch's network; ``("", "")`` while it holds none. What its record does not hold is left out."""
    if not label:
        return "", ""
    training = training if isinstance(training, dict) else {}
    config = config if isinstance(config, dict) else {}
    epochs, runs, size = (_whole(training.get(key)) for key in ("epochs_trained", "n_runs", "run_size"))
    width, depth = (_whole(training.get(key)) for key in ("hidden_features", "num_transforms"))
    if None in (epochs, runs, size, width, depth) or not prior:
        said = POSTERIOR_SAVED_TEXT
    else:
        said = POSTERIOR_IN_USE_TEXT.format(epochs, width, depth, runs * size, prior)
    if narrowed:
        said = f"{said[:-len(POSTERIOR_SAVED_TEXT)]}{FROM_ROUND_TEXT} {POSTERIOR_SAVED_TEXT}"
    limit = _whole(config.get("max_num_epochs"))
    if epochs is not None and limit is not None and epochs > limit:
        said = f"{said} {LIMIT_REACHED_TEXT}"
    return label, said


# ── the third step on sets of recordings: an averaged training ──
#: The rules of the settings an averaged training reads, by field key: the least and the most for the count of
#: trainings, the least for each size. ONE table, read by the line under each field as it is typed and at the press.
SET_FIT_RULES: dict = {"trainings": (1, 8), "pass_rows": 1, "validation_rows": 1, "max_passes": 1}
NO_POSTERIOR_SETS_TEXT = "Start a new training, resume a kept one, or use a saved posterior."
NEEDS_AN_EXPERIMENT = ("Needs an experiment: apply a model and an experiment for training in step 1, Model and "
                       "options.")
NEEDS_AN_EXPERIMENT_BLOCKS = "needs an experiment"
EXPERIMENT_UNREAD_TEXT = "The experiment {} cannot be read: {}"
EXPERIMENT_UNREAD_BLOCKS = "the experiment cannot be read"
SET_PRIOR_TEXT = "The prior in use is {}, {} parameters, chosen in step 2."
SET_EXPERIMENT_TEXT = "The experiment is {}, chosen in step 1: {}."
SET_TOTAL_TEXT = "{:,} trainings of up to {} each: {} on the graphics card."
SET_ONE_TOTAL_TEXT = "1 training of up to {}: {} on the graphics card."
UNCOMMITTED_TEXT = ("The file {} under the model's folder is not committed: the records this training writes are "
                    "stamped as made from a changed tree. Commit it before a long run.")
SET_IN_USE_TEXT = "{}, for the experiment {}, trained with {}. Saved as a record."
SET_IN_USE_BARE_TEXT = "{}. Saved as a record."


def span_words(seconds) -> str:
    """A length of time as a form's hours and minutes say it: "6 hours", "1 hour 30 minutes", "45 minutes"; "" for no
    length."""
    try:
        minutes = int(round(float(seconds) / 60))
    except (TypeError, ValueError, OverflowError):
        return ""
    if minutes <= 0:
        return ""
    hours, minutes = divmod(minutes, 60)
    said = []
    if hours:
        said.append(f"{hours:,} hour" + ("" if hours == 1 else "s"))
    if minutes:
        said.append(f"{minutes} minute" + ("" if minutes == 1 else "s"))
    return " ".join(said)


def set_total_words(trainings, wall_s) -> str:
    """How long an averaged training may take on the card: its trainings, each up to its time; "" while either is not
    known."""
    count, each = _whole(trainings), span_words(wall_s)
    if count is None or not each:
        return ""
    total = about_words(count * float(wall_s))
    return SET_ONE_TOTAL_TEXT.format(each, total) if count == 1 else SET_TOTAL_TEXT.format(count, each, total)


def set_row_problem(key: str, value, *, label: str, reading: "str | None" = None) -> "tuple[str, str] | None":
    """The rule a setting ``key`` of an averaged training breaks, as the line under its field says it in its row's
    ``label`` and as a press says it, with the value found; None when it passes. ``reading`` is what the field says of
    what it holds when that is no number, or blank, which comes first."""
    if reading is not None:
        return reading, reading
    if value is None:
        return None
    rule = SET_FIT_RULES[key]
    least, most = rule if isinstance(rule, tuple) else (rule, None)
    if isinstance(value, bool) or not isinstance(value, int) or value < least or (most is not None and value > most):
        line = (f"{label} must be a whole number from {least} to {most}." if most is not None
                else f"{label} must be a whole number from {least}.")
        return line, f"{line[:-1]}; got {_shown_value(value)}."
    return None


def set_posterior_in_use(label: str, kind: str, experiment: str, prior: str) -> tuple[str, str]:
    """What the third step holds of a training on sets of recordings, as "In use" says it: the posterior's label, and
    its kind, the experiment it was trained for and its prior, as far as its record says them; ``("", "")`` for
    none."""
    if not label:
        return "", ""
    if experiment and prior:
        return label, SET_IN_USE_TEXT.format(kind, experiment, prior)
    return label, SET_IN_USE_BARE_TEXT.format(kind)


def set_training_facts(*, needs_prior: bool = False, needs_experiment: bool = False, experiment_error: str = "",
                       prior: str = "", experiment: str = "", total: str = "", memory: str = "",
                       uncommitted: Sequence[str] = (), others_pending: Sequence[str] = (),
                       name_facts: Sequence[Fact] = (), field_facts: Sequence[Fact] = (),
                       plan_lines: Sequence[Fact] = ()) -> tuple[Fact, ...]:
    """The facts of the third step's averaged training, those that block first. ``needs_prior``: no prior is in use;
    ``needs_experiment``: step 1 holds no experiment to train for, or ``experiment_error`` says why it cannot be read.
    Then the prior in use and the experiment with its family, each one sentence; how long the trainings may take,
    ``total``; the memory limit; each file under the model's folder git does not hold as committed (``uncommitted``), a
    warning that never blocks; the other steps' changes not applied; the name's and the fields' facts; and what the plan
    in use says. The two checks made before today's training, which need the frequency response, are not said: no
    training on sets of recordings reads it. Reads nothing."""
    facts = [Fact("lock", NEEDS_A_PRIOR, NEEDS_A_PRIOR_BLOCKS)] if needs_prior else []
    if needs_experiment:
        facts.append(Fact("lock", NEEDS_AN_EXPERIMENT, NEEDS_AN_EXPERIMENT_BLOCKS))
    elif experiment_error:
        facts.append(Fact("err", experiment_error, EXPERIMENT_UNREAD_BLOCKS))
    facts += [Fact("info", said) for said in (prior, experiment, total, memory) if said]
    facts += [Fact("warn", UNCOMMITTED_TEXT.format(path)) for path in uncommitted]
    facts += [Fact("warn", said) for said in others_pending if said]
    return ordered((*facts, *name_facts, *field_facts, *plan_lines))


# ── the load view ──
LOAD_POSTERIOR_WORDS = "Load this posterior"
NO_POSTERIOR_CHOSEN_TEXT = "Choose a saved posterior."
NO_POSTERIOR_CHOSEN_BLOCKS = "no saved posterior is chosen"
NO_POSTERIOR_SAVED_TEXT = "No posterior is saved yet: start a training with 'Set up a training instead…'."
NO_POSTERIOR_SAVED_BLOCKS = "no posterior is saved yet"
POSTERIOR_BLOCKS = "the posterior cannot be read"
OTHER_MODEL_POSTERIOR_TEXT = "This posterior was made for the model {}."
OTHER_MODEL_POSTERIOR_BLOCKS = "this posterior is for another model"
TRAINED_WITH_TEXT = "Trained with {}, the prior in use."
TRAINED_OTHER_TEXT = ("Trained with {}; the prior in use is {}. Calibration and a narrowing round will refuse this "
                      "pair. "
                      "Load {} in step 2 first.")
TRAINED_GONE_TEXT = ("Trained with a prior no longer in Records; the prior in use is {}. Calibration and a narrowing "
                     "round will refuse this pair.")
MADE_FOR_WORDS = "Made {}, for {}"
FOR_WORDS = "For {}"
NETWORK_WORDS = "network {} by {}"
SIMULATIONS_WORDS = "{:,} simulations"
TRAINED_ON_WORDS = "trained with {}, on {}"
ROUND_AROUND_TEXT = "From a narrowing round around {}."
OBSERVATION_WORDS = "the observation {}"
NO_OBSERVATION_WORDS = "an observation no longer in Records"
NO_PRIOR_WORDS = "a prior no longer in Records"


def saved_posterior_words(*, made: str, model, kind, network=None, simulations=None, prior: str = "",
                          bounds: "str | None" = None, narrowed: bool = False, observation: str = "") -> str:
    """A saved posterior, under its list, from its record: when it was made and for which model; the kind of
    observation it reads, its network's width by depth, the simulations it was trained on, the prior it was trained
    with and the bounds file it was built on (None for limits typed by hand); and, from a narrowing round, the
    observation it was narrowed around by its label ("" when its record is no longer in Records). What its record does
    not hold is left out, when it was made too (``made`` "")."""
    parts = [READS.get(kind, str(kind))] if kind else []
    held = [_whole(one) for one in (network or (None, None))]
    if None not in held:
        parts.append(NETWORK_WORDS.format(*held))
    if _whole(simulations) is not None:
        parts.append(SIMULATIONS_WORDS.format(simulations))
    if prior:
        parts.append(TRAINED_ON_WORDS.format(prior, TYPED_BY_HAND if bounds is None else bounds))
    head = MADE_FOR_WORDS.format(made, model_label(model)) if made else FOR_WORDS.format(model_label(model))
    said = f"{head}: {'; '.join(parts)}." if parts else f"{head}."
    if narrowed:
        around = OBSERVATION_WORDS.format(observation) if observation else NO_OBSERVATION_WORDS
        said = f"{said} {ROUND_AROUND_TEXT.format(around)}"
    return said


def load_facts(*, needs_prior: bool = False, chosen: bool = True, saved: bool = True, error: str = "",
               record_model=None, model=None, trained_with=None, trained_with_label: str = "", in_use=None,
               in_use_label: str = "", others_pending: Sequence[str] = (),
               plan_lines: Sequence[Fact] = ()) -> tuple[Fact, ...]:
    """The facts of the third step's load view, those that block first. ``needs_prior``: no prior is in use, and a
    load reads the prior first. ``chosen``: a saved posterior is selected, and ``saved``: one is saved at all.
    ``error``: why the record selected cannot be read. ``record_model``, the model its record was made for, against
    ``model``, the one in use. Then the prior it was trained with, ``trained_with`` by its id and its label (empty when
    it is no longer in Records), against the prior in use, ``in_use`` by its id and its label: never blocking, for the
    load goes through and what refuses the pair is a later step. Then the other steps' changes not applied, and what
    the plan in use says. Reads nothing, and raises on nothing a record holds."""
    facts = [Fact("lock", NEEDS_A_PRIOR, NEEDS_A_PRIOR_BLOCKS)] if needs_prior else []
    if not chosen:
        facts.append(Fact("err", NO_POSTERIOR_CHOSEN_TEXT, NO_POSTERIOR_CHOSEN_BLOCKS) if saved
                     else Fact("err", NO_POSTERIOR_SAVED_TEXT, NO_POSTERIOR_SAVED_BLOCKS))
    elif error:
        facts.append(Fact("err", error, POSTERIOR_BLOCKS))
    elif record_model is not None and model is not None and record_model != model:
        facts.append(Fact("err", OTHER_MODEL_POSTERIOR_TEXT.format(model_label(record_model)),
                          OTHER_MODEL_POSTERIOR_BLOCKS))
    elif not needs_prior and trained_with is not None:
        if trained_with == in_use:
            facts.append(Fact("fine", TRAINED_WITH_TEXT.format(in_use_label)))
        elif trained_with_label:
            facts.append(Fact("warn", TRAINED_OTHER_TEXT.format(trained_with_label, in_use_label, trained_with_label)))
        else:
            facts.append(Fact("warn", TRAINED_GONE_TEXT.format(in_use_label)))
    facts += [Fact("warn", said) for said in others_pending if said]
    return ordered((*facts, *plan_lines))


# ── the question before loading a posterior from a narrowing round ──
NARROWED_TITLE = "Load a posterior from a narrowing round?"
NARROWED_TEXT = ("{} was narrowed around {}. It is valid only near that observation; elsewhere it has seen no training "
                 "simulations and gives confident answers that are wrong.")
NARROWED_THEN = ("If you load it: calibration runs on the narrowed prior; inference on any other observation asks "
                 "first; "
                 "a further narrowing round can only be drawn around the same observation.")


def narrowed_question(label: str, observation: str) -> tuple:
    """The question asked before a posterior from a narrowing round is loaded: its title, its sentence, the sentence
    beneath it, and the answer that loads it; ``observation`` is the observation it was narrowed around by its label,
    "" when its record is no longer in Records."""
    around = OBSERVATION_WORDS.format(observation) if observation else NO_OBSERVATION_WORDS
    return NARROWED_TITLE, NARROWED_TEXT.format(label, around), NARROWED_THEN, LOAD_POSTERIOR_WORDS


# ── the fifth step, Inference ──
#: What the table of driven recordings asks before it drops a row that holds a file or a frequency typed.
INFER_REMOVE = RemoveQuestion("Remove this driven recording?",
                              "The file and the frequency typed in this row go with it.", "Keep it", "Remove it")
#: What the posterior in use reads, by the kind of observation, as "Before you start" names it.
INFER_READS = {"chi": "frequency response, up to {} driven recordings",
               "forced": "a spontaneous recording and one driven recording",
               "spontaneous": "a spontaneous recording only"}
INFER_USES_TEXT = "Posterior {}: {}."
INFER_NAMED_TEXT = "Posterior {}."
FREQUENCY_WORDS = "frequency response"
INFER_NARROWED_TEXT = "This posterior was narrowed around the observation {} and is valid only near it."
CELL_PROBLEM_TEXT = "This cell does not fit the bounds file in use: {}."
CELL_BLOCKS = "the cell does not fit"
ABOVE_TEXT = "{} s is above the {} s the posterior was trained on; it may extrapolate."
BELOW_TEXT = "{} s is below the {} s the posterior was trained on; it may extrapolate."
UNCHECKED_TEXT = ("The cell is not checked against what training saw: the prior in use is not the one this posterior "
                  "was trained with.")
SLOTS_TEXT = "This posterior takes at most {} driven recordings; remove {}."
SLOTS_BLOCKS = "too many driven recordings"
NEEDS_A_POSTERIOR = "Needs a posterior: train one in step 3, or load a saved one."
#: What a row left blank says, by its field key, with the words beside the button.
INFER_BLANKS = {"cell": ("Choose a cell file.", "no cell file is chosen"),
                "t_obs": ("Type a recording length.", "no recording length is typed"),
                "recording_spont": ("Choose the spontaneous recording.", "no spontaneous recording is chosen"),
                "recording_forced": ("Choose the driven recording.", "no driven recording is chosen"),
                "recording_probe": ("Add a driven recording.", "no driven recording is added"),
                "driven_row": ("Every driven recording needs its file and the frequency it was driven at.",
                               "a driven recording is not complete"),
                "chi_f0_si": ("Type the drive amplitude.", "no drive amplitude is typed"),
                "drive_amplitude": ("Type the drive's amplitude.", "the drive is not complete"),
                "drive_frequency": ("Type the drive's frequency.", "the drive is not complete"),
                "drive_phase": ("Type the drive's phase.", "the drive is not complete")}
#: The question a narrowed posterior asks before every inference, in both modes: its title, its sentence, what it says
#: beneath for a simulated cell and for recordings, what it says last, and the answer that runs.
INFER_NARROWED_TITLE = "Run on another observation?"
INFER_QUESTION_TEXT = "This posterior is valid only near the observation it was narrowed around, {}."
SIMULATED_NEVER_TEXT = "A cell simulated now has new noise, so it is never that observation."
SAME_RECORDINGS_TEXT = ("If these are the same recordings with the same description, PRISM finds them to be that "
                        "observation and the inference runs as on it; your answer is then not recorded, though the "
                        "observation is saved again as a new record.")
EXTRAPOLATION_TEXT = "Elsewhere the result is an extrapolation. The inference records that you accepted this."
RUN_ANYWAY = "Run inference anyway"
#: A driven recording's reading under its row, by what the engine will do with it: used whole, cut at the lock-in
#: limit, too short to be used, refused; the lead word stands before each.
USED_TEXT = "{} drive cycles."
CUT_TEXT = "{} drive cycles: only the first {} s are used."
TOO_SHORT_TEXT = "Unusable: {} drive cycles, fewer than the {} needed. Record at least {} s at this frequency."
#: What "Plan the driven recordings…" says on the page: the cell's own frequency and the band, or why it cannot plan.
PLANNED_TEXT = "The cell's own frequency is {} Hz; the band runs from {} to {} Hz."
PLAN_NEEDS_LENGTH_TEXT = "Type a recording length to plan the driven recordings."
PLAN_NEEDS_SPONTANEOUS_TEXT = "Choose the spontaneous recording to plan the driven recordings."
NOT_MEASURED_TEXT = "The cell's own frequency could not be measured from the spontaneous recording: {}."


#: What the fifth step holds, said under its label: the observation in use, by where it came from and its length.
OBSERVATION_HELD = {"simulated": "A simulated cell, {} s. Saved as a record.",
                    "experimental": "Your own recordings, {} s. Saved as a record."}
OBSERVATION_SAVED_TEXT = "Saved as a record."
NO_OBSERVATION_TEXT = "Run an inference to make an observation."


def observation_in_use(label: str, body) -> tuple[str, str]:
    """What the fifth step holds, as "In use" says it: the observation's label, and from its record where it came from
    and its length; ``("", ...)`` with what the step waits for while it holds none. What its record does not hold is
    left out."""
    if not label:
        return "", NO_OBSERVATION_TEXT
    source = body.get("source") if isinstance(body, dict) else None
    source = source if isinstance(source, dict) else {}
    said = OBSERVATION_HELD.get(source.get("kind"))
    try:
        seconds = float(source.get("T_obs_s"))
    except (TypeError, ValueError):
        seconds = None
    if said is None or seconds is None or not math.isfinite(seconds):
        return label, OBSERVATION_SAVED_TEXT
    return label, said.format(f"{seconds:g}")


#: What Inference says after its run: the table of each parameter's estimate, its columns and how an assumed input is
#: marked; how many of the observation's features fall inside what the posterior predicts; the records it saved; an
#: observation saved without the name asked for; and an observation saved by a run whose inference was refused its
#: name.
RESULT_COLUMNS = ("Parameter", "5 %", "50 %", "95 %", "Unit")
TRUE_VALUE = "True value"
ASSUMED_TEXT = "{} (assumed input)"
COVERAGE_TEXT = "Of the observation's features, {} % fall inside what the posterior predicts (90 % interval)."
SAVED_AS_TEXT = "Saved as the inference {} and the observation {}."
UNNAMED_OBSERVATION_TEXT = "It was saved without its name: '{}' was taken while the run was going."
OBSERVATION_KEPT_TEXT = "The observation was saved as {}; give the inference another name."
NARROW_WORDS = "Narrow around this observation"
ANOTHER_WORDS = "Run another inference"


def _estimate(value) -> str:
    """One estimate as the table says it: four figures, or nothing for a value the record does not hold."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return f"{number:.4g}" if math.isfinite(number) else ""


def result_table(summary, *, units, truth=None) -> "TableWords | None":
    """Each parameter's estimate, from an inference's ``posterior_summary`` in the record's order: its name, an assumed
    input marked so, its 5 %, 50 % and 95 % values and its unit (``units``, by the parameter's name; "" for none); and
    for a simulated cell the value it was simulated with, from ``truth``. None for a record that holds no estimate."""
    entries = [one for one in (summary or ()) if isinstance(one, dict) and isinstance(one.get("name"), str)]
    if not entries:
        return None
    truth = truth if isinstance(truth, dict) else None
    columns = RESULT_COLUMNS + ((TRUE_VALUE,) if truth is not None else ())
    rows = []
    for one in entries:
        name = one["name"]
        row = (ASSUMED_TEXT.format(name) if one.get("assumed") else name, _estimate(one.get("q05")),
               _estimate(one.get("median")), _estimate(one.get("q95")), units.get(name, ""))
        rows.append(row + ((_estimate(truth.get(name)),) if truth is not None else ()))
    return TableWords(columns, tuple(rows), right=frozenset({1, 2, 3, *((5,) if truth is not None else ())}))


def result_facts(*, inference: str, observation: str, coverage=None, asked: str = "", saved_as: str = "") -> tuple:
    """What Inference says under its table: the share of the observation's features inside what the posterior predicts,
    left out when the record holds none; the two records saved, by their labels; and, when the observation was asked a
    name, ``asked``, that another record took while the run went, that it was saved without it (``saved_as`` its name
    then)."""
    facts = []
    try:
        share = float(coverage) if coverage is not None else None
    except (TypeError, ValueError):
        share = None
    if share is not None and math.isfinite(share):
        facts.append(Fact("info", COVERAGE_TEXT.format(_rounded(share * 100))))
    facts.append(Fact("info", SAVED_AS_TEXT.format(inference, observation)))
    if asked and saved_as != asked:
        facts.append(Fact("warn", UNNAMED_OBSERVATION_TEXT.format(asked)))
    return tuple(facts)


def _cycles(count: float) -> str:
    """Drive cycles as a reading says them: to a tenth below ten, whole above."""
    return f"{count:.1f}" if count < 10 else f"{count:.0f}"


def _sentence(words: str) -> str:
    """The engine's own words as one sentence: its first letter up, a full stop at its end."""
    words = str(words).strip()
    if not words:
        return ""
    words = words[0].upper() + words[1:]
    return words if words.endswith(".") else f"{words}."


def driven_reading(verdict, *, least_cycles: float) -> tuple[str, str]:
    """What the line under a driven recording says of the engine's verdict on it, ``verdict`` a ``chi.probe_verdict``:
    its marker and the sentence after the marker's lead word. Used whole: how many drive cycles it gives. Cut at the
    lock-in limit: the cycles used and how many seconds of it. Too short: how many it gives against the
    ``least_cycles`` needed, and the length it needs at its frequency. Refused: the engine's reason, as an error. Read
    from the verdict's numbers, never from its reason, but for a refusal."""
    action = getattr(verdict, "action", "")
    cycles = float(getattr(verdict, "cycles", 0.0) or 0.0)
    if action == "use":
        return "fine", USED_TEXT.format(_cycles(cycles))
    if action == "truncate":
        return "fine", CUT_TEXT.format(_cycles(cycles), f"{float(verdict.max_seconds):.3g}")
    if action == "mask":
        return "warn", TOO_SHORT_TEXT.format(_cycles(cycles), f"{least_cycles:g}", f"{float(verdict.min_seconds):.3g}")
    return "err", _sentence(getattr(verdict, "reason", "")) or "This driven recording cannot be used."


def inference_uses(label: str, kind, slots) -> str:
    """What "Before you start" says the inference runs on: the posterior in use by its label and what it reads; "" while
    there is no posterior in use."""
    if not label:
        return ""
    reads = INFER_READS.get(kind)
    if reads is None:
        return INFER_NAMED_TEXT.format(label)
    if kind == "chi" and _whole(slots) is None:
        return INFER_USES_TEXT.format(label, FREQUENCY_WORDS)
    return INFER_USES_TEXT.format(label, reads.format(_whole(slots)))


def inference_facts(*, mode: str = "simulated", uses: str = "", narrowed_words: str = "", cell_problem: str = "",
                    length=None, trained=None, checked=None, slots=None, rows: int = 0, blanks: Sequence = (),
                    others_pending: Sequence[str] = (), name_facts: Sequence[Fact] = (),
                    field_facts: Sequence[Fact] = (), plan_lines: Sequence[Fact] = ()) -> tuple[Fact, ...]:
    """The facts of the fifth step, in the order of its table, those that block first. ``uses``: what the inference runs
    on, "" while no posterior is in use, which blocks: nothing can be inferred. ``narrowed_words``: the observation a
    narrowed posterior was narrowed around, by its label ("" for a posterior that is not). ``cell_problem``: why the
    cell chosen does not fit the configuration in use, which blocks until another is chosen. ``length``, the recording
    length typed, against ``trained``, the shortest and the longest the posterior was trained on, in seconds: outside
    them it may extrapolate, which never blocks. ``checked``: whether the cell is checked against what training saw
    (None where nothing is checked, in the second mode). ``rows`` driven recordings against the posterior's ``slots``
    (None where it reads none): more block, saying how many to remove. ``blanks``: the rows left blank, each by its
    field key, or as a sentence with its words beside the button. Then the other steps' changes not applied, the names',
    the fields' and the plan's facts. Reads nothing, and raises on nothing a reading or a session holds."""
    facts = []
    if uses:
        facts.append(Fact("info", uses))
    else:
        facts.append(Fact("lock", NEEDS_A_POSTERIOR, NEEDS_A_POSTERIOR_BLOCKS))
    if narrowed_words:
        facts.append(Fact("warn", INFER_NARROWED_TEXT.format(narrowed_words)))
    if mode == "simulated" and cell_problem:
        facts.append(Fact("err", cell_problem, CELL_BLOCKS))
    try:
        low, high = (float(one) for one in trained) if trained is not None else (None, None)
        typed = float(length) if length is not None else None
    except (TypeError, ValueError):
        low = high = typed = None
    if typed is not None and typed > 0 and low is not None and high is not None:
        if typed > high:
            facts.append(Fact("warn", ABOVE_TEXT.format(f"{typed:g}", f"{high:g}")))
        elif typed < low:
            facts.append(Fact("warn", BELOW_TEXT.format(f"{typed:g}", f"{low:g}")))
    if mode == "simulated" and uses and checked is False:
        facts.append(Fact("info", UNCHECKED_TEXT))
    most = _whole(slots)
    if mode == "recordings" and most is not None and rows > most:
        facts.append(Fact("err", SLOTS_TEXT.format(most, rows - most), SLOTS_BLOCKS))
    for blank in blanks:
        sentence, blocks = INFER_BLANKS[blank] if isinstance(blank, str) else blank
        facts.append(Fact("err", sentence, blocks))
    facts += [Fact("warn", said) for said in others_pending if said]
    return ordered((*facts, *name_facts, *field_facts, *plan_lines))


def narrowed_question_words(*, observation_words: str, simulated: bool) -> tuple[str, str, str, str]:
    """The question a narrowed posterior asks before every inference: its title, its sentence, naming the observation it
    was narrowed around by ``observation_words``, what it says beneath for a simulated cell or for recordings, and the
    answer that runs the inference all the same ("Cancel" is the other)."""
    beneath = f"{SIMULATED_NEVER_TEXT if simulated else SAME_RECORDINGS_TEXT} {EXTRAPOLATION_TEXT}"
    return (INFER_NARROWED_TITLE, INFER_QUESTION_TEXT.format(observation_words or NO_OBSERVATION_WORDS), beneath,
            RUN_ANYWAY)


# ── the rules of a fit's settings, which a training and a narrowing round share ──
#: The settings a training reads, in the order the stage checks them, each with its rule's floor: an int for
#: require_at_least, None for require_positive. A narrowing round reads eight of them, under the same rules. ONE table,
#: read by the line under each field as it is typed and at the press, so the two can never name different limits.
FIT_RULES: dict = {"num_runs": 1, "run_size_cap": 0, "hidden_features": 1, "num_transforms": 1, "learning_rate": None,
                   "stop_after_epochs": 1, "max_num_epochs": 1, "expected_epochs": 1, "checkpoint_every": 0,
                   "fisher_m": 1, "fisher_dz": None, "fisher_points": 1}


def _shown_value(value) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def pressed_reading(key: str, reading: str) -> str:
    """What a press says of the setting ``key`` whose field reads ``reading``: a blank with the setting's usual value,
    as the stage's own refusal of a blank names it; any other reading as it stands."""
    return f"{reading[:-1]}{default_clause(key)}." if reading.endswith(" is blank.") else reading


def fit_row_problem(key: str, value, *, label: str, reading: "str | None" = None) -> "tuple[str, str] | None":
    """The rule a fit's setting ``key`` breaks, as the line under its field says it in its row's ``label`` and as a
    press says it, with the value found and the usual one; None when it passes. ``reading`` is what the field says of
    what it holds when that is no number, or blank, which comes first. The rule is the engine's own: require_at_least
    with the setting's floor, or require_positive."""
    floor = FIT_RULES[key]
    if reading is not None:
        return reading, pressed_reading(key, reading)
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        line = f"{label} must be a finite number."
    else:
        try:
            require_positive(key, value) if floor is None else require_at_least(key, value, floor)
            return None
        except Refusal:
            line = f"{label} must be {'greater than 0' if floor is None else f'at least {floor}'}."
    return line, f"{line[:-1]}; got {_shown_value(value)}{default_clause(key)}."


# ── the sixth step, the narrowing round ──
ROUND_START_WORDS = "Start the narrowing round"
#: Below this region level a round warns before the run, as the engine warns at its entry (its default, 0.999, less
#: 0.009): narrowing a region that tight removes part of the prior for good.
REGION_WARN_BELOW = 0.99
REGION_TEXT = "Tighter than {:g}. Narrowing removes part of the prior for good; no later round gets it back."
DIRECTIONS_TEXT = "At most {0}: the model has {0} parameters."
NETWORK_HELD_TEXT = "The posterior in use was trained at {} by {}."
NETWORK_DIFFERS_TEXT = "The posterior in use was trained at {} by {}; this round trains {} by {}."
ROTATION_REUSED_TEXT = "Rotation: the posterior's own is reused."
CHANGED_TO_TEXT = "Changed to the observation just made, {}. Before: {}."
#: Under the list while an observation a next step carried waits for the step's next reading of its list.
CARRIED_TEXT = "The observation carried here, {}, is chosen once this step reads its list again."
CANNOT_BE_USED_TEXT = "Cannot be used: this posterior was narrowed around another observation"
CANNOT_BE_USED_BLOCKS = "the observation cannot be used"
ROUND_USES_TEXT = "Posterior {} and its prior {}; observation {}{}."
ROUND_SOURCE_WORDS = {"simulated": ", a simulated cell, {} s", "experimental": ", your own recordings, {} s"}
NEEDS_AN_OBSERVATION = "Needs an observation: run an inference in step 5, or choose a saved one."
NEEDS_AN_OBSERVATION_BLOCKS = "needs an observation"
OWN_PRIOR_TEXT = "This posterior was trained with the prior in use, {}."
NOT_OWN_PRIOR_TEXT = "This posterior was trained with {}; the prior in use is {}. Load {} in step 2."
#: The same once that prior is no longer in Records: nothing that cannot be loaded is asked for.
NOT_OWN_PRIOR_GONE_TEXT = ("This posterior was trained with a prior no longer in Records; the prior in use is {}. A "
                           "narrowing round refuses this pair.")
ROUND_SIMULATIONS_TEXT = ("Simulates {:,} simulations in the round's own simulation set. A round never continues a "
                          "training's simulations; if this same round was run before with the same settings, its saved "
                          "simulations are continued.")
ROUND_CONTINUES_TEXT = "Continues this round's simulation set from batch {:,}."
ROUND_RESULT_TEXT = ("The posterior made here replaces the one in use in steps 3 to 5 and is valid only near this "
                     "observation.")
NO_EARLIER_ROUND_TEXT = "There is no earlier narrowing round to estimate the fit's length from."
ROUND_FIT_TEXT = "Fit: about {} epochs{}: {}."
ROUND_IN_USE_TEXT = "In use from step 3 on: {}, narrowed around {}."
ROUND_KEPT_TEXT = "The region kept {} % of the prior's draws."
ROUND_CAME_FROM_TEXT = "The posterior it came from, {}, stays in Records; load it in step 3 to go back."
CHECK_THIS_WORDS = "Check this posterior"
SAME_OBSERVATION_WORDS = "Run inference on the same observation"
NEW_SET_ROUND_TITLE = "Start the narrowing round beside a saved simulation set?"
NEW_SET_ROUND_TEXT = "Starting now simulates this round from zero and leaves that set as it is."
#: The question before a new narrowing round with the settings of a kept one: the kept one, then what each answer does.
NEW_ROUND_TITLE = "Start a new narrowing round beside a kept one?"
KEPT_ROUND_TEXT = "The narrowing round {} was kept after epoch {} with these settings."
NEW_ROUND_TEXT = ("Resume it from the list on this page to train on from there. A new round starts its fit from the "
                  "first epoch, leaves the kept one as it is, and takes its name.")
#: The same, for a new round named otherwise than the kept one would name its posterior.
NEW_ROUND_OWN_NAME_TEXT = ("Resume it from the list on this page to train on from there. A new round starts its fit "
                           "from the first epoch and leaves the kept one as it is.")
NEW_ROUND_OTHER = "Start a new round"


def new_round_question(sentence: str, *, takes_name: bool = True) -> tuple[str, str, str, str]:
    """The question before a narrowing round started with the settings of a kept one, ``sentence`` naming it: its
    title, its text, the safe answer, preselected, and the other. The text says the new round takes the kept one's name
    only when it does (``takes_name``): when the name typed is the name the kept round's posterior would take."""
    return (NEW_ROUND_TITLE, f"{sentence} {NEW_ROUND_TEXT if takes_name else NEW_ROUND_OWN_NAME_TEXT}", CANCEL,
            NEW_ROUND_OTHER)


def round_uses(posterior: str, prior: str, observation: str, body) -> str:
    """What "Before you start" says the round uses: the posterior in use, its prior and the observation, by their
    labels, and where the observation came from and its length, from its record's body."""
    source = body.get("source") if isinstance(body, dict) else None
    source = source if isinstance(source, dict) else {}
    said = ROUND_SOURCE_WORDS.get(source.get("kind"), "")
    try:
        seconds = float(source.get("T_obs_s"))
    except (TypeError, ValueError):
        seconds = None
    tail = said.format(f"{seconds:g}") if said and seconds is not None and math.isfinite(seconds) else ""
    return ROUND_USES_TEXT.format(posterior, prior, observation, tail)


def narrows_around(posterior, digest) -> bool:
    """Whether a narrowing round from ``posterior``, the posterior in use as the session holds it (None for none), can
    be run around the observation whose digest is ``digest``: around any, unless the posterior was itself narrowed
    around one, and then around that one alone, by its digest. The round greys its list of observations by it, and an
    inference's result offers to narrow around its observation by it."""
    narrowed = getattr(getattr(posterior, "posterior", None), "x_obs_digest", None)
    return narrowed is None or digest == narrowed


def round_how_long(expected, per_epoch=None) -> str:
    """How long the round's fit should take, from the epochs the last narrowing round of this kind ran (``expected``,
    its number and the words that say where it comes from, as the run's controller gives them) and the pace of an
    epoch at this size (``per_epoch``, the run history's); with no earlier round, that there is none."""
    try:
        epochs, words = expected
        epochs = int(epochs)
    except (TypeError, ValueError):
        return NO_EARLIER_ROUND_TEXT
    source = str(words).split(": ", 1)[-1]
    pace = _pace(per_epoch)
    return ROUND_FIT_TEXT.format(epochs, f" of {about_words(pace[0])}" if pace else "", source)


def round_facts(*, needs: Sequence[str] = (), uses: str = "", prior_own=None, simulations=None, continuing_from=None,
                result: bool = True, checks: Sequence[Fact] = (), fit: str = "saved", how_long: str = "",
                memory: str = "", others_pending: Sequence[str] = (), name_facts: Sequence[Fact] = (),
                field_facts: Sequence[Fact] = (), plan_lines: Sequence[Fact] = ()) -> tuple[Fact, ...]:
    """The facts of the sixth step, in the order of its table, those that block first. ``needs``: what is missing of
    "posterior", "prior" and "observation", each blocking until a load or a run brings it. ``uses``: what the round
    uses. ``prior_own``: the prior in use by its label when it is the posterior's own, ``(the prior it was trained
    with, the prior in use)`` by their labels when it is not, which blocks, the first "" for a prior no longer in
    Records, which a sentence of its own says; None when nothing can be said. ``simulations``: the
    simulations the round makes, or with ``continuing_from`` the batch its own set is continued from. ``result``: that
    the posterior made replaces the one in use. ``checks``: the two checks' line for the prior in use. ``fit``: "saved"
    or "never", how a stop of the fit ends. Then how long, the memory, the other steps' changes not applied, the names',
    the fields' and the plan's facts. Reads nothing."""
    blocks = {"posterior": (NEEDS_A_POSTERIOR, NEEDS_A_POSTERIOR_BLOCKS),
              "prior": (NEEDS_A_PRIOR, NEEDS_A_PRIOR_BLOCKS),
              "observation": (NEEDS_AN_OBSERVATION, NEEDS_AN_OBSERVATION_BLOCKS)}
    facts = [Fact("lock", *blocks[need]) for need in needs if need in blocks]
    if uses:
        facts.append(Fact("info", uses))
    if isinstance(prior_own, str) and prior_own:
        facts.append(Fact("fine", OWN_PRIOR_TEXT.format(prior_own)))
    elif isinstance(prior_own, tuple):
        trained_with, in_use = prior_own
        facts.append(Fact("err", NOT_OWN_PRIOR_TEXT.format(trained_with, in_use, trained_with) if trained_with
                          else NOT_OWN_PRIOR_GONE_TEXT.format(in_use), OTHER_PRIOR_BLOCKS))
    if continuing_from is not None and _whole(continuing_from) is not None:
        facts.append(Fact("info", ROUND_CONTINUES_TEXT.format(continuing_from)))
    elif _whole(simulations) is not None:
        facts.append(Fact("info", ROUND_SIMULATIONS_TEXT.format(simulations)))
    if result:
        facts.append(Fact("warn", ROUND_RESULT_TEXT))
    facts += list(checks)
    facts += [Fact("warn", FIT_LOST_TEXT)] if fit == "never" else [Fact("info", FIT_SAVED_TEXT),
                                                                    Fact("info", READ_BACK_TEXT)]
    facts += [Fact("info", said) for said in (how_long, memory) if said]
    facts += [Fact("warn", said) for said in others_pending if said]
    return ordered((*facts, *name_facts, *field_facts, *plan_lines))


# ── the choice of a kept training that matches ──
NEW_TRAINING_TITLE = "Start a new training?"
ONE_KEPT_TEXT = "1 kept training matches these settings and can be resumed:"
KEPT_TEXT = "{} kept trainings match these settings and can be resumed:"
LEAVES_IT_TEXT = "A new training leaves it as it is. To resume it, cancel and press Resume beside it on this page."
LEAVES_THEM_TEXT = ("A new training leaves them as they are. To resume one, cancel and press Resume beside it on this "
                    "page.")
NEW_TRAINING_ANSWER = "Start a new training"
AFTER_ERROR_TEXT = "{} after the error '{}'"


def stopped_words(state, on_purpose, reason) -> str:
    """How a kept training stopped, in words: the listing's own word for its state, and, for one an error stopped, the
    error as its record words it."""
    said = str(state or "stopped unexpectedly")
    if on_purpose is False and isinstance(reason, str) and reason.strip():
        return AFTER_ERROR_TEXT.format(said, reason.strip())
    return said


def kept_words(label: str, how: str, passes, saved: str) -> str:
    """A kept training as the choice names it: its label, how it stopped, the epoch it was saved after and when, in the
    window's words: "retrain_2: kept when stopped, after epoch 41, saved 3 Oct 2026, 03:12"."""
    parts = [how]
    if _whole(passes) is not None:
        parts.append(f"after epoch {passes}")
    if saved:
        parts.append(f"saved {saved}")
    return f"{label}: {', '.join(parts)}"


def new_training_question(kept: Sequence[str]) -> tuple:
    """The question asked before a training starts anew while kept trainings match its settings: its title, its
    sentence, its items, ``kept`` as ``kept_words`` names each, the sentence beneath them and the answer that starts."""
    one = len(kept) == 1
    return (NEW_TRAINING_TITLE, ONE_KEPT_TEXT if one else KEPT_TEXT.format(len(kept)), tuple(kept),
            LEAVES_IT_TEXT if one else LEAVES_THEM_TEXT, NEW_TRAINING_ANSWER)


# ── the question before simulating from zero ──
NEW_SET_TITLE = "Start a new simulation set?"
NEW_SET_TEXT = ("This training will simulate {:,} batches from zero. Saved simulation sets for this model exist, and "
                "none matches these settings.")
NEW_SET_NEVER_TEXT = ("This training will simulate {:,} batches from zero. Saved simulation sets for this model exist, "
                      "and none will be continued.")
SET_BACK_TEXT = "To continue one of them, cancel and set these back."
NEW_SET_ANSWER = "Start training on a new simulation set"
NOT_SAVED_ANSWER = "Start training without saving the simulations"
CANCEL = "Cancel"
OWN_SET_TEXT = "No setting differs. It is not continued because the simulations of this training are not saved."
SET_IS_TEXT = "{:,} batches, {}"


def set_words(label: str, made: str, batches, complete: bool) -> str:
    """A saved simulation set as the question names it, by its label in Records, then in brackets when it was made,
    when that is known, the batches it holds and whether it is whole: "Simulation set for retrain_prior (2 Oct 2026,
    09:10; 10,000 batches, complete)"."""
    count = _whole(batches) or 0
    held = SET_IS_TEXT.format(count, "complete" if complete else "partial")
    return f"{label} ({made}; {held})" if made else f"{label} ({held})"


def new_set_question(*, batches, never: bool, own: str = "", sets=()) -> tuple:
    """The question asked before a training simulates from zero while saved sets of its model exist: its title, its
    sentence, its items, the sentence beneath them, and the answer that starts it. ``own``: with ``never``, the set
    these very settings would continue, as ``set_words`` names it, which heads the list; ``sets``: each other set as
    ``set_words`` names it with what it differs in, line by line. Values in, values out."""
    items = []
    if own:
        items += [f"{own}:", OWN_SET_TEXT]
    for named, lines in sets:
        items += [f"{named} differs in:", *lines]
    text = (NEW_SET_NEVER_TEXT if never else NEW_SET_TEXT).format(_whole(batches) or 0)
    return NEW_SET_TITLE, text, tuple(items), SET_BACK_TEXT, NOT_SAVED_ANSWER if never else NEW_SET_ANSWER


def training_facts(*, needs_prior: bool = False, uses: str = "", budget: str = "", reading=None, never: bool = False,
                   resume: str = "auto", batches=None, differences=None, how_long: str = "", memory: str = "",
                   checks: Sequence[Fact] = (), others_pending: Sequence[str] = (), name_facts: Sequence[Fact] = (),
                   field_facts: Sequence[Fact] = (), plan_lines: Sequence[Fact] = ()) -> tuple[Fact, ...]:
    """The facts of the third step, in the order of its table, those that block first. ``needs_prior``: no prior is in
    use, so nothing can be trained. ``uses`` and ``budget``: what the run uses and how many simulations it makes, said
    when known. ``reading``: the last reading of the saved simulation sets for this budget, or None; ``never``: the
    simulations are not saved; ``resume``, the choice "Continue or start new", and ``batches``, the batches typed, for
    what the sets say and what the choice stops; ``differences``, what each set that does not match differs in, by the
    set's name, as the page names it. Then that the fit is saved and how a resume reads back, or that it cannot be
    resumed; ``how_long`` and ``memory``, each one sentence or more; ``checks``, what the two checks made before a
    training read for the prior in use, which never blocks; ``others_pending``, the sentences of the other steps that
    hold changes not applied; the name's and the fields' facts; and what the plan in use says. Reads nothing, and
    raises on nothing a reading or a session holds."""
    facts = [Fact("lock", NEEDS_A_PRIOR, NEEDS_A_PRIOR_BLOCKS)] if needs_prior else []
    facts += [Fact("info", said) for said in (uses, budget) if said]
    facts += continue_facts(reading, never=never, resume=resume, batches=batches, differences=differences)
    facts += [Fact("warn", FIT_LOST_TEXT)] if never else [Fact("info", FIT_SAVED_TEXT), Fact("info", READ_BACK_TEXT)]
    facts += [Fact("info", said) for said in (how_long, memory) if said]
    facts += list(checks)
    facts += [Fact("warn", said) for said in others_pending if said]
    return ordered((*facts, *name_facts, *field_facts, *plan_lines))


#: The words beside a check's greyed button, by what greys it: the posterior it needs, a prior in use that is not the
#: posterior's own, a posterior trained without what the check reads, a model, a kind of observation or a bounds file
#: the check does not apply to.
NEEDS_A_POSTERIOR_BLOCKS = "needs a posterior"
OTHER_PRIOR_BLOCKS = "the prior in use is not the posterior's own"
NO_SIMULATIONS_KEPT_BLOCKS = "the posterior was trained without keeping its simulations"
NO_ROTATION_BLOCKS = "the posterior was trained without the rotation"
FREQUENCY_ONLY_BLOCKS = "it applies only with the frequency response"
NADROWSKI_ONLY_BLOCKS = "it applies only to the Nadrowski model"
NO_FORCING_BLOCKS = "the bounds file has no forcing section"
NOT_WITH_FREQUENCY_BLOCKS = "it does not apply with the frequency response"

#: The blocks that neither waiting nor an edit on the page lifts, beside which the button reads "Cannot start:": a model
#: parameter inference cannot take, a file or a record that cannot be read, a record made for another model, nothing
#: to continue, a posterior trained without what a check reads, a model, a kind of observation or a bounds file a check
#: does not apply to. Every other block is lifted on the page (a field, a
#: choice, a name, a step applied, a record chosen or made, a prior or a posterior loaded) and reads "Cannot start
#: yet:".
FINAL_BLOCKS = frozenset({UNUSABLE_BLOCKS, NO_MODEL_BLOCKS, BOUNDS_BLOCKS, PRIOR_BLOCKS, OTHER_MODEL_BLOCKS, NOTHING_TO_CONTINUE_BLOCKS,
                          POSTERIOR_BLOCKS, OTHER_MODEL_POSTERIOR_BLOCKS, NO_SIMULATIONS_KEPT_BLOCKS,
                          NO_ROTATION_BLOCKS, FREQUENCY_ONLY_BLOCKS, NADROWSKI_ONLY_BLOCKS, NO_FORCING_BLOCKS,
                          NOT_WITH_FREQUENCY_BLOCKS, EXPERIMENT_UNREAD_BLOCKS})
