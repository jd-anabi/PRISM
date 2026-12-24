"""What a step says before it starts, as values: a fact and the order facts stand in, the reason beside the main
button, the line that says when the saved records were read, where a field's value came from, and how long something
takes, in a person's words; a row that picks what a step holds; what the first step holds and says, and what the
second does.

A fact is a marker with its lead word, one or two plain sentences, and, for what stops the start, the few words that go
beside the button. Every "Error." and every "Blocked." blocks and nothing else does, and a fact that says otherwise is
refused as it is made, so that a marker never disagrees with the button.

Nothing here imports the toolkit or loads torch, and of the engine only the rule of a recording's length and the
refusals' words are read: a step's facts are worked out and tested as values, with no widget.
"""
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime

from core.experiments import length_in
from core.refusals import MOST_TRAININGS, default_clause, default_text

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
        """What the line under the row says while it reads changed, as "Changed, not applied. In use: MYMODEL."."""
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
SET_WORDS = {"generic": "the generic numbers", "between": "the numbers between variables",
             "features": "the hand-made features"}
LEARNED_WORDS = "the learned part"
#: The variables an experiment records, after its family's line.
RECORDS_TEXT = "It records {}."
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


def family_words(family, frame_interval: float, *, several: bool = False) -> str:
    """The designs a family draws, in one line, the frame interval being the experiment's: "up to 32 recordings of 1 to
    10 s, spontaneous and driven at one or two tones from 2.26 to 226 Hz, 1 ms frames". The recordings in all, their
    lengths, whether they are spontaneous, driven or both, for a model of ``several`` drives those the family draws, the
    components of a drive in words and by their kind, the frequencies a tone is drawn from, and the frames. Read from the
    family's fields alone."""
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
        on = f" on {_joined(list(family.driven))}" if several else ""
        said += (f", {'spontaneous and driven' if spontaneous else 'driven'}{on} at {count} "
                 f"{nouns[0 if high == 1 else 1]}")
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


def variables_words(names) -> str:
    """The variables of an experiment or of a design, by their names in its file, as a sentence lists them in the order
    given: "x", "x and p"."""
    return _joined(names)


def _joined(words) -> str:
    """Words joined as a sentence lists them: "a", "a and b", "a, b and c"."""
    words = [str(word) for word in words]
    return " and ".join(words) if len(words) < 3 else f"{', '.join(words[:-1])} and {words[-1]}"


def model_in_use(draft, units_said: str) -> tuple[str, str]:
    """What the first step holds, as "In use" says it: the model's name, and one sentence of the experiment it is
    trained for and what each recording is read by, then ``units_said``, the units and where they come from; ``("",
    "")`` while it holds nothing. Read from the draft held, as a session's fields are read: what it does not say is
    left out."""
    if draft is None:
        return "", ""
    experiment = getattr(draft, "experiment", "")
    parts = []
    if isinstance(experiment, str) and experiment:
        parts.append(TRAINED_FOR_TEXT.format(experiment, sets_words(getattr(draft, "sets", ()),
                                                                    getattr(draft, "learned", False) is True)))
    if units_said:
        parts.append(f"Units {units_said}.")
    return model_label(getattr(draft, "model", None)), " ".join(parts)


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
#: Said by the Prior and Training steps, and beside their main buttons, while step 1 holds a model that is not among
#: the models listed (one deleted since it was applied), so that neither step builds, trains or loads anything for it.
UNLISTED_MODEL_TEXT = "{} is not among the models listed: apply a model listed in step 1, Model and options."
UNLISTED_MODEL_BLOCKS = "this model is not listed"
NO_BOUNDS_TEXT = "Choose a bounds file."
NO_BOUNDS_BLOCKS = "no bounds file is chosen"
BOUNDS_BLOCKS = "the bounds file cannot be read"
#: A time scale too long to simulate at the frames of the experiment step 1 holds, which other limits or another
#: experiment lifts.
SLOW_BLOCKS = "the model is too slow for these frames"
NO_PRIOR_TEXT = "Choose a saved prior."
NO_PRIOR_BLOCKS = "no saved prior is chosen"
NONE_SAVED_TEXT = "No prior is saved yet: build one with 'Build a new prior instead…'."
NONE_SAVED_BLOCKS = "no prior is saved yet"
PRIOR_BLOCKS = "the prior cannot be read"
OTHER_MODEL_TEXT = "This prior was made for the model {}."
OTHER_MODEL_BLOCKS = "this prior is for another model"
#: A typed model, whose prior is screened on its own simulation kernel.
OWN_SCREEN_TEXT = "The prior is screened by the model's own simulator, each parameter under its own name."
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
COST_TEXT = "Tests {:,} candidates ({:,} rounds of {:,}){}, then walks outward until {:,} stable sets are collected."
STEPS_TEXT = ", each integrated over {:,} steps"
NEVER_BUILT_TEXT = "No prior has been built on this computer yet, so the time is not known."
NO_LENGTH_TEXT = "The last build on this computer has no length that can be read, so the time is not known."
TOOK_TEXT = "{}: the last build on this computer took {}."
#: The same where a build of another model came after it; and a last build that was another model's, or that does not say
#: whose it was, whose time is none of this one's.
TOOK_OF_THIS_TEXT = "{}: the last build of this model on this computer took {}."
TOOK_OF_ANOTHER_TEXT = ("The last build on this computer took {}, of the model {}, so the time is not known for this one.")
TOOK_OF_NONE_TEXT = ("The last build on this computer took {}, and does not say of which model, so the time is not known "
                     "for this one.")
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
#: The same with no model applied, whose folder holds the bounds files.
NOTHING_HELD_YET_TEXT = "Apply a model in step 1, then load a saved prior or build a new one."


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


def build_words(took, took_of: "str | None" = None, model: "str | None" = None) -> str:
    """The build's main button, named for its outcome, with how long the last build took when that can be read and it was
    one of ``model``, the one applied: "Build a new prior (about a minute and a half)". ``took_of`` is the model it was of,
    "" for one that does not say, and None for the model applied."""
    seconds = build_length(took) if took_of in (None, model) else None
    return f"{BUILD_WORDS} ({about_words(seconds)})" if seconds is not None else BUILD_WORDS


def bounds_words(params: Sequence[str], scales: Sequence[str], forcing: "bool | None", mode: "str | None") -> str:
    """What a bounds file is, under its list: its parameters, the model's and the scales, named in the file's order;
    whether it has a forcing section, None for a model that gives its drives itself, whose files need none; and how a posterior trained on it reads, by ``mode``, the kind of observation of a
    configuration made from it, said only for a ``mode``: a draft that trains for an experiment reads what the
    experiment records, not what the file declares, and hands None. A file with no scale names none."""
    scale = "scale" if len(scales) == 1 else "scales"
    if scales:
        named = PARAMETERS_TEXT.format(len(params) + len(scales), len(params), ", ".join(params), len(scales), scale,
                                       ", ".join(scales))
    else:
        named = MODEL_ONLY_TEXT.format(len(params), ", ".join(params))
    reads = () if mode is None else (READS_TEXT.format(READS.get(mode, mode)),)
    section = () if forcing is None else (FORCING_TEXT if forcing else NO_FORCING_TEXT,)
    return " ".join((named, *section, *reads))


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


def _length_fact(took, took_of: "str | None" = None, model: "str | None" = None) -> Fact:
    """How long a build takes: what the last build on this computer took, or the last of ``model``, the one applied;
    ``took_of`` as ``build_words`` takes it."""
    if took is None:
        return Fact("info", NEVER_BUILT_TEXT)
    seconds = build_length(took)
    if seconds is None:
        return Fact("info", NO_LENGTH_TEXT)
    if took_of not in (None, model):
        return Fact("info", TOOK_OF_ANOTHER_TEXT.format(length_words(seconds), model_label(took_of)) if took_of else
                    TOOK_OF_NONE_TEXT.format(length_words(seconds)))
    said = about_words(seconds)
    return Fact("info", (TOOK_TEXT if took_of is None else TOOK_OF_THIS_TEXT).format(said[:1].upper() + said[1:],
                                                                                      length_words(seconds)))


def prior_facts(*, view: str, needs: bool = False, bounds_error: str = "", bounds_blocks: str = BOUNDS_BLOCKS,
                prior_error: str = "", prior_blocks: str = PRIOR_BLOCKS, record_model: "str | None" = None,
                model: "str | None" = None, own_screen: bool = False, unlisted: str = "",
                built_on: "str | None" = None, selected: str = "", edited: bool = False, same_box: bool = True,
                rounds: "int | None" = None, batch: "int | None" = None, stable: "int | None" = None,
                steps: "int | None" = None, took=None, took_of: "str | None" = None, attention: Sequence[str] = (),
                others_pending: Sequence[str] = (), name_facts: Sequence[Fact] = (), field_facts: Sequence[Fact] = (),
                plan_lines: Sequence[Fact] = ()) -> tuple[Fact, ...]:
    """The facts of the second step, in the order of its table, those that block first. ``view`` is "saved" or "build".
    ``needs``: no model is applied, so nothing can be made. ``unlisted``: the model applied, as a sentence names it,
    when it is not among the models listed, so that nothing is built or loaded for it; "" for none. ``bounds_error`` and
    ``prior_error`` say why the bounds file or the saved prior chosen cannot be used, each with the words beside the
    button. ``own_screen``: the prior of ``model``, a typed model, is screened on its own simulation kernel, said in a
    build and of a saved prior made for it. A saved prior: ``record_model``, the model its record was made for, against
    ``model``, the one applied; ``built_on``, the bounds file it was built on (None for limits typed by hand), against
    ``selected``, the file the list selects, "" for none, with ``edited`` (the same file, edited since) and ``same_box``
    (its parameters and their limits are the selected file's); with no file selected the record is compared with none,
    and what it was built on is said only in "In use" and under the list of saved priors. A build: ``rounds``, ``batch``
    and ``stable`` give what it costs, ``steps`` the steps each candidate is integrated over when they are known, any of
    the three None leaves the cost out; ``took``, the run history's last build, how long it takes, and ``took_of``, the
    model it was of where that is to be said (``build_words``). Then ``attention``,
    what the configuration in use asks a person to know; ``others_pending``, the sentences of the steps before it whose
    changes are not applied, which do not block; the name's and the fields' facts; and what the plan in use says."""
    facts = [Fact("lock", NEEDS_A_MODEL, NEEDS_A_MODEL_BLOCKS)] if needs else []
    if unlisted:
        facts.append(Fact("lock", UNLISTED_MODEL_TEXT.format(unlisted), UNLISTED_MODEL_BLOCKS))
    if bounds_error:
        facts.append(Fact("err", bounds_error, bounds_blocks))
    screened = Fact("info", OWN_SCREEN_TEXT) if own_screen else None
    if view == "saved":
        if prior_error:
            facts.append(Fact("err", prior_error, prior_blocks))
        elif record_model is not None and model is not None and record_model != model:
            facts.append(Fact("err", OTHER_MODEL_TEXT.format(model_label(record_model)), OTHER_MODEL_BLOCKS))
        else:
            if record_model is not None and not bounds_error and selected:
                facts.append(_bounds_fact(built_on, selected, edited, same_box))
            if screened is not None and record_model == model:
                facts.append(screened)
    else:
        if screened is not None:
            facts.append(screened)
        if None not in (rounds, batch, stable):
            facts.append(Fact("info", COST_TEXT.format(rounds * batch, rounds, batch,
                                                       STEPS_TEXT.format(steps) if steps else "", stable)))
        facts.append(_length_fact(took, took_of, model))
    facts += [Fact("warn", sentence) for sentence in attention]
    facts += [Fact("warn", said) for said in others_pending if said]
    return ordered((*facts, *name_facts, *field_facts, *plan_lines))


# ── the third step, Training ──
START_WORDS = "Start training"
NEEDS_A_PRIOR = "Needs a prior: build or load one in step 2, Prior."
NEEDS_A_PRIOR_BLOCKS = "needs a prior"
PENDING_TEXT = "Step {}, {}, has changes that are not applied. This run uses what is in use: {}."
#: The same, for a step that holds nothing: there is nothing in use to name.
PENDING_NOTHING_TEXT = "Step {}, {}, has changes that are not applied."
def _whole(value) -> "int | None":
    """``value`` as a whole number above nothing a sentence can count, or None: a truth value, a fraction, a number
    a float cannot hold, or anything else is none."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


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


def parameter_units(rescale_kinds, units, assumed=(), of_drives=None) -> dict:
    """Each parameter's unit, by its name: a dimensional one by its kind (``rescale_kinds``, its name to "length",
    "time", "force" or None) in the configuration's unit of that kind (``units``, a kind to its unit or None), an
    assumed one, a temperature, in kelvin, and the scale of a drive in the unit ``of_drives`` gives it, whatever its name;
    "" where a parameter has none. A parameter named in none of them, one of the model's own, has no unit and is left out:
    a caller reads ``.get(name, "")``. Reads nothing."""
    said = {name: (units.get(kind) or "") if kind in UNIT_KINDS else "" for name, kind in rescale_kinds.items()}
    said.update({name: unit for name, unit in (of_drives or {}).items() if name in said})
    said.update({name: ASSUMED_UNIT for name in assumed})
    return said


# ── the third step on sets of recordings: an averaged training ──
#: The rules of the settings an averaged training reads, by field key: the least and the most for the count of
#: trainings, the least for each size. ONE table, read by the line under each field as it is typed and at the press.
SET_FIT_RULES: dict = {"trainings": (1, MOST_TRAININGS), "pass_rows": 1, "validation_rows": 1, "max_passes": 1}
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


def set_training_facts(*, unlisted: str = "", needs_prior: bool = False, needs_experiment: bool = False,
                       experiment_error: str = "", prior: str = "", experiment: str = "", total: str = "",
                       memory: str = "", others_pending: Sequence[str] = (), name_facts: Sequence[Fact] = (),
                       field_facts: Sequence[Fact] = (),
                       plan_lines: Sequence[Fact] = (), too_slow: str = "", screened: str = "") -> tuple[Fact, ...]:
    """The facts of the third step's averaged training, those that block first. ``unlisted``: the model step 1 holds, as
    a sentence names it, when it is not among the models listed, so that nothing is trained for it; "" for none.
    ``needs_prior``: no prior is in use; ``needs_experiment``: step 1 holds no experiment to train for, or
    ``experiment_error`` says why it cannot be read; ``too_slow``: the model of the prior in use is too slow for the
    experiment's frames, for which the run would be refused at once. Then the prior in use and the experiment with its
    family, each one sentence; that the prior was ``screened`` at other frames than the experiment's, a warning that
    never blocks; how long the trainings may take, ``total``; the memory limit; the other steps' changes not applied;
    the name's and the fields' facts; and what the plan in use says. The two checks the earlier design made before its
    training, which need the frequency response, are not said: no training on sets of recordings reads it. Reads
    nothing."""
    facts = [Fact("lock", UNLISTED_MODEL_TEXT.format(unlisted), UNLISTED_MODEL_BLOCKS)] if unlisted else []
    if needs_prior:
        facts.append(Fact("lock", NEEDS_A_PRIOR, NEEDS_A_PRIOR_BLOCKS))
    if needs_experiment:
        facts.append(Fact("lock", NEEDS_AN_EXPERIMENT, NEEDS_AN_EXPERIMENT_BLOCKS))
    elif experiment_error:
        facts.append(Fact("err", experiment_error, EXPERIMENT_UNREAD_BLOCKS))
    if too_slow:
        facts.append(Fact("err", too_slow, SLOW_BLOCKS))
    facts += [Fact("info", said) for said in (prior, experiment, total, memory) if said]
    facts += [Fact("warn", screened)] if screened else []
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
OBSERVATION_WORDS = "the observation {}"
NO_OBSERVATION_WORDS = "an observation no longer in Records"


def load_facts(*, unlisted: str = "", needs_prior: bool = False, chosen: bool = True, saved: bool = True,
               error: str = "", record_model=None, model=None, trained_with=None, trained_with_label: str = "",
               in_use=None, in_use_label: str = "", others_pending: Sequence[str] = (),
               plan_lines: Sequence[Fact] = ()) -> tuple[Fact, ...]:
    """The facts of the third step's load view, those that block first. ``unlisted``: the model step 1 holds, as a
    sentence names it, when it is not among the models listed, so that no posterior of it is loaded: said first, and
    then no saved posterior is spoken of. ``needs_prior``: no prior is in use, and a
    load reads the prior first. ``chosen``: a saved posterior is selected, and ``saved``: one is saved at all.
    ``error``: why the record selected cannot be read. ``record_model``, the model its record was made for, against
    ``model``, the one in use. Then the prior it was trained with, ``trained_with`` by its id and its label (empty when
    it is no longer in Records), against the prior in use, ``in_use`` by its id and its label: never blocking, for the
    load goes through and what refuses the pair is a later step. Then the other steps' changes not applied, and what
    the plan in use says. Reads nothing, and raises on nothing a record holds."""
    facts = [Fact("lock", UNLISTED_MODEL_TEXT.format(unlisted), UNLISTED_MODEL_BLOCKS)] if unlisted else []
    if needs_prior:
        facts.append(Fact("lock", NEEDS_A_PRIOR, NEEDS_A_PRIOR_BLOCKS))
    if unlisted:                     # nothing is listed for a model not listed: no record is spoken of
        chosen, error, record_model, trained_with = True, "", None, None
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
INFER_NARROWED_TEXT = "This posterior was narrowed around the observation {} and is valid only near it."
CELL_PROBLEM_TEXT = "This cell does not fit the bounds file in use: {}."
CELL_BLOCKS = "the cell does not fit"
NEEDS_A_POSTERIOR = "Needs a posterior: train one in step 3, or load a saved one."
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


#: What the fifth step holds, said under its label: the observation in use, by where it came from and its length.
OBSERVATION_HELD = {"simulated": "A simulated cell, {} s. Saved as a record.",
                    "experimental": "Your own recordings, {} s. Saved as a record."}
OBSERVATION_SAVED_TEXT = "Saved as a record."
#: What goes before it for an observation of an experiment of several variables: those its recordings record.
OBSERVATION_RECORDS_TEXT = "It records {}. "
ONE_OF_SEVERAL_WORDS = "{} alone"
NO_OBSERVATION_TEXT = "Run an inference to make an observation."


def _recorded_of_several(body) -> tuple:
    """The variables the recordings of an observation record, from its record's body, where its experiment has several;
    none for an experiment of one, and for a record that does not say, as one made before an observation could hold
    several."""
    conditioning = body.get("conditioning") if isinstance(body, dict) else None
    conditioning = conditioning if isinstance(conditioning, dict) else {}
    return tuple(conditioning.get("variables") or ()) if len(conditioning.get("channels") or ()) > 1 else ()


def recorded_words(body) -> str:
    """The variables the recordings of an observation record, as a sentence says them: "x alone", "x and p"; "" for an
    experiment of one variable (``_recorded_of_several``)."""
    names = _recorded_of_several(body)
    return ONE_OF_SEVERAL_WORDS.format(names[0]) if len(names) == 1 else variables_words(names) if names else ""


def observation_in_use(label: str, body) -> tuple[str, str]:
    """What the fifth step holds, as "In use" says it: the observation's label, and from its record where it came from
    and its length, or the variables it records where its experiment has several; ``("", ...)`` with what the step waits
    for while it holds none. What its record does not hold is left out."""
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
        recorded = recorded_words(body)
        return label, (OBSERVATION_RECORDS_TEXT.format(recorded) if recorded else "") + OBSERVATION_SAVED_TEXT
    return label, said.format(f"{seconds:g}")


#: What Inference says after its run: the column of a simulated cell's true value and how an assumed input is marked;
#: the records it saved, and the variables the observation records where its experiment has several; an observation
#: saved without the name asked for; and an observation saved by a run whose inference was refused its name.
TRUE_VALUE = "True value"
ASSUMED_TEXT = "{} (assumed input)"
SAVED_AS_TEXT = "Saved as the inference {} and the observation {}."
SAVED_AS_RECORDING_TEXT = "Saved as the inference {} and the observation {}, which records {}."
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


def narrowed_question_words(*, observation_words: str, simulated: bool) -> tuple[str, str, str, str]:
    """The question a narrowed posterior asks before every inference: its title, its sentence, naming the observation it
    was narrowed around by ``observation_words``, what it says beneath for a simulated cell or for recordings, and the
    answer that runs the inference all the same ("Cancel" is the other)."""
    beneath = f"{SIMULATED_NEVER_TEXT if simulated else SAME_RECORDINGS_TEXT} {EXTRAPOLATION_TEXT}"
    return (INFER_NARROWED_TITLE, INFER_QUESTION_TEXT.format(observation_words or NO_OBSERVATION_WORDS), beneath,
            RUN_ANYWAY)


# ── the fifth step on sets of recordings ──
#: What stops an inference: a posterior in use that was not trained on sets of recordings.
NOT_ON_SETS_POSTERIOR_INFER_TEXT = ("The posterior in use was not trained on sets of recordings, and this step "
                                    "reads only one that was: train one in step 3, or load a saved one.")
NOT_ON_SETS_POSTERIOR_INFER_BLOCKS = "the posterior in use is not one of sets of recordings"
#: What the inference runs on, said first: the posterior in use, and the experiment it was trained for.
SET_INFER_USES_TEXT = "Posterior {}, trained for the experiment {}."
#: What a table of recordings left incomplete says, and the words beside the button.
NO_RECORDING_TEXT = "Add a recording: choose its file."
FILE_BLANK_TEXT = "Recording {}: its file is blank."
INTERVAL_BLANK_TEXT = "Recording {}: its frame interval is blank."
FREQUENCY_BLANK_TEXT = "{}: its frequency is blank."
AMPLITUDE_BLANK_TEXT = "{}: its amplitude is blank."
AMPLITUDES_BLANK_TEXT = "{}: an amplitude is blank."
EMPTY_DRIVE_TEXT = "{} holds no recording: add a file, or remove the drive."
#: A drive that stands in the table while several may be meant, and while the posterior in use reads none.
WHICH_DRIVE_TEXT = "{}: say which drive it is on."
NO_DRIVE_READ_TEXT = ("{}: the posterior in use was trained on spontaneous recordings alone, and reads no driven one. "
                      "Remove this drive.")
#: What of the table no set the posterior in use was trained on has: a number of a drive or of a recording outside its
#: range, or another than the only one there was; a drive that is of tones, or has no constant part, where each had one;
#: and how many recordings, drives or tones there are.
OUTSIDE_THE_RANGE_TEXT = "{}: {}, {}, is outside {}, the range the posterior was trained on."
NOT_THE_ONE_TEXT = "{}: {}, {}, is not {}, the one the posterior was trained on."
#: What to do with a recording whose length is outside, after either: the first frames of a longer one are a recording.
CUT_TEXT = "Cut its file to its first {:,} frames, the most that range takes."
ONLY_LONGER_TEXT = "Only a longer recording will do."
NO_TONE_READ_TEXT = "{}: the posterior in use was trained on drives of other kinds, and reads no tone. Remove this drive."
CONSTANT_PART_READ_TEXT = ("{}: the posterior in use was trained on drives with a constant part, which a drive here has "
                           "not. Remove this drive.")
SET_HOLDS_TEXT = "The table holds {}, and each set the posterior was trained on holds {}."
DRIVE_HAS_TEXT = "{}: it has {}, and each drive the posterior was trained on has {}."
#: Under the list of saved experiments, once one has filled the table but for a drive the table does not hold.
ONE_LEFT_OUT_TEXT = "One drive of {} is left out, with its recordings: {}."
LEFT_OUT_TEXT = "{} drives of {} are left out, with their recordings: {}."
TABLE_BLOCKS = "the table of recordings is not complete"
TABLE_REFUSED_BLOCKS = "a recording cannot be used"
#: The row of the variables recorded, shown for a posterior of several: what each file holds for those ticked, in the
#: order it holds them, or what is read of a simulated cell; what it asks for with none ticked (what the engine refuses
#: of those ticked stands there in its own words); and the words beside the button for either.
COLUMNS_TEXT = "Each file holds a column for each, in this order: {}. In a .csv they are the last columns."
COLUMN_TEXT = "Each file holds one column, {}. In a .csv it is the last column."
CELL_READS_TEXT = "Of the simulated cell, the inference reads {}."
NO_VARIABLE_TEXT = "Tick at least one variable."
VARIABLES_BLOCKS = "the variables recorded cannot be used"
#: Under the row of a .csv of more than one column, whose last are read whatever stands before them: which of them are
#: read as which variable (``columns_words``).
LAST_COLUMN_TEXT = "Holds {} columns: the last is read as {}."
EVERY_COLUMN_TEXT = "Holds {} columns: they are read as {}, in that order."
LAST_COLUMNS_TEXT = "Holds {} columns: the last {} are read as {}, in that order."
#: What follows it where the file holds a column for each of the posterior's variables and fewer are read: the variables
#: that may stand where those read are taken from (``columns_fact``).
MAY_HOLD_TEXT = " The file may hold {} there: to read {} alone, give one whose {}."
LAST_IS_WORDS, LAST_ARE_WORDS = "last column is {}", "last columns are those"
#: What the run writes of the drives, said before it starts.
BENCH_SAVED_TEXT = ("The drives are saved as an experiment named after the observation, {}, in the model's folder of "
                    "bench experiments, when the inference starts.")
BENCH_UNNAMED_TEXT = ("The drives are saved as an experiment named after the observation, in the model's folder of bench "
                      "experiments, when the inference starts.")
#: What a simulated cell says: one not chosen, one that does not fit, the set that cannot be read
#: (``design_unread_words``), and what is run.
CHOOSE_A_CELL_TEXT = "Choose a cell file."
CELL_BLANK_BLOCKS = "no cell file is chosen"
DESIGN_NAMED = "The design '{}'"           # how the pass rule's own refusal of a set names it
DESIGN_UNREAD_TEXT = "{} cannot be read: {}"
DESIGN_UNREAD_BLOCKS = "the set of recordings cannot be read"
CELL_FINE_TEXT = "{} is a cell of {}, the model in use."
CELL_DESIGN_TEXT = "The cell is simulated at {}, {}; then the posterior draws {} values."


def design_unread_words(name: str, called: str, refused: str) -> str:
    """Why the set of recordings ``name``, which the window calls ``called``, cannot be used, from its refusal's words
    ``refused``: alone where they open by naming it, as the pass rule's do of one whose files are of other variables;
    else after the set that cannot be read, as a file's own trouble, which names no set, is said."""
    return refused if refused.startswith(DESIGN_NAMED.format(name)) else DESIGN_UNREAD_TEXT.format(called, refused)


#: The result of an inference on sets of recordings: its table's columns and caption, each recording's reading against
#: what the training saw, and what an outside reading means.
SET_RESULT_COLUMNS = ("Parameter", "5 %", "Median", "95 %", "Unit")
RANGES_CAPTION = "Ranges. 90 % of the draws lie between the 5 % and 95 % values."
TRUTH_CAPTION = " True values from the cell file; this column is there only for a simulated cell."
INSIDE_TEXT = "Recording {} ({}): inside what the training saw."
OUTSIDE_TEXT = "Recording {} ({}): outside what the training saw: {}."
PAST_RANGE_TEXT = "{} lies at {}, past the range the training read, {} to {}"
#: A number of a recording of several variables, by the variable it is read from, or by both for a number of a pair.
NUMBER_OF_TEXT = "{} of {}"
FAR_TEXT = "its numbers lie far from those of the recordings the training read"
OUTSIDE_MEANS_TEXT = ("Outside is a warning, never a stop: the training read no recording like this one, so read its "
                      "ranges with that in mind.")
SPONTANEOUS_KIND = "spontaneous, {} s"
DRIVEN_KIND = "driven at {} Hz, {} s"
DRIVEN_ON_KIND = "driven at {} Hz on {}, {} s"
#: The same under a drive with no frequency, a step or an exponential: by the name the experiment gives the drive.
DRIVEN_BY_KIND, DRIVEN_BY_ON_KIND = "driven by {}, {} s", "driven by {} on {}, {} s"
#: The predictive check of the observation the result stands on: its button, what it says beneath, and its run's name.
CHECK_OBSERVATION_WORDS = "Check this observation against the posterior's draws"
CHECK_OBSERVATION_BENEATH = ("The predictive check of this observation: it informs, and decides nothing; it writes a "
                             "record of its own.")
CHECK_OBSERVATION_NAME = "Predictive check of the observation"
#: What the page says once the predictive check of the observation has ended, as information: whether it flagged the
#: observation, and that it decides nothing.
CHECK_FLAGGED_TEXT = ("The predictive check flagged this observation: recordings simulated from the posterior's draws "
                      "do not look like it. It informs, and decides nothing.")
CHECK_NOT_FLAGGED_TEXT = ("The predictive check did not flag this observation: recordings simulated from the "
                          "posterior's draws look like it. It informs, and decides nothing.")


def check_observation_fact(results) -> "Fact | None":
    """What the predictive check of one recorded observation found, from its record's ``results``, as information:
    flagged or not, and that it decides nothing; None for results that do not say."""
    flagged = results.get("flagged") if isinstance(results, dict) else None
    if isinstance(flagged, bool) or not isinstance(flagged, int):
        return None
    return Fact("info", CHECK_FLAGGED_TEXT if flagged else CHECK_NOT_FLAGGED_TEXT)


def columns_words(columns: "int | None", names: Sequence[str]) -> str:
    """What the columns of a recording's .csv of ``columns`` columns are read as, for the variables ``names`` in the
    order of its columns: its last ones, as many as they. "" for one of a single column, for a file that counts none
    (None), and with no variable to read."""
    if columns is None or columns < 2 or not names:
        return ""
    if len(names) == 1:
        return LAST_COLUMN_TEXT.format(columns, names[0])
    if columns == len(names):
        return EVERY_COLUMN_TEXT.format(columns, variables_words(names))
    return LAST_COLUMNS_TEXT.format(columns, len(names), variables_words(names))


def columns_fact(columns: "int | None", names: Sequence[str], every: Sequence[str]) -> "Fact | None":
    """What the columns of a recording's .csv are read as (``columns_words``), as information; None where that says
    nothing. A warning where the file holds a column, or more, for each of ``every``, the posterior's variables in their
    order, and fewer are read: its last columns, taken for ``names``, may hold others, and nothing in the file tells."""
    said = columns_words(columns, names)
    if not said:
        return None
    last = tuple(every)[-len(names):]
    if len(names) >= len(every) or columns < len(every) or tuple(names) == last:
        return Fact("info", said)
    own = LAST_IS_WORDS.format(names[0]) if len(names) == 1 else LAST_ARE_WORDS
    return Fact("warn", said + MAY_HOLD_TEXT.format(variables_words(last), variables_words(names), own))


def _past_number_words(past: dict) -> str:
    """A number past its range by its name and, for a posterior of several variables, the variable it is read from, its
    record naming a pair's two with a dash between: "offset of p", "coherence_01 of x and p"."""
    name, variable = past.get("name"), past.get("variable")
    return NUMBER_OF_TEXT.format(name, variables_words(variable.split("-"))) if isinstance(variable, str) and variable \
        else f"{name}"


def set_inference_facts(*, uses: str = "", earlier: bool = False, narrowed_words: str = "", troubles: Sequence = (),
                        writes: str = "", others_pending: Sequence[str] = (), name_facts: Sequence[Fact] = (),
                        field_facts: Sequence[Fact] = (), plan_lines: Sequence[Fact] = ()) -> tuple[Fact, ...]:
    """The facts of the fifth step on sets of recordings, those that block first. ``uses``: what the inference runs on,
    "" while no posterior is in use, which blocks; ``earlier``: the posterior in use is one of the earlier design, which
    blocks. ``narrowed_words``: the observation a narrowed posterior was narrowed around ("" for one that is not).
    ``troubles``: what stops the run in what the form holds, each ``(sentence, words beside the button)``. ``writes``:
    what the run writes beyond its records. Then the other steps' changes not applied, the names', the fields' and the
    plan's facts. Reads nothing."""
    facts = []
    if earlier:
        facts.append(Fact("lock", NOT_ON_SETS_POSTERIOR_INFER_TEXT, NOT_ON_SETS_POSTERIOR_INFER_BLOCKS))
    elif uses:
        facts.append(Fact("info", uses))
    else:
        facts.append(Fact("lock", NEEDS_A_POSTERIOR, NEEDS_A_POSTERIOR_BLOCKS))
    if narrowed_words:
        facts.append(Fact("warn", INFER_NARROWED_TEXT.format(narrowed_words)))
    facts += [Fact("err", sentence, blocks) for sentence, blocks in troubles]
    if writes:
        facts.append(Fact("info", writes))
    facts += [Fact("warn", said) for said in others_pending if said]
    return ordered((*facts, *name_facts, *field_facts, *plan_lines))


def set_result_table(summary, *, units) -> "TableWords | None":
    """Each parameter's range, from a set inference's ``posterior_summary`` in the record's order: its name, its 5 %,
    median and 95 % values and its unit, and its true value where the record holds one for a simulated cell; the caption
    says what the range is, and where the true values come from. None for a record that holds no range."""
    entries = [one for one in (summary or ()) if isinstance(one, dict) and isinstance(one.get("name"), str)]
    if not entries:
        return None
    truth = any("truth" in one for one in entries)
    columns = SET_RESULT_COLUMNS + ((TRUE_VALUE,) if truth else ())
    rows = []
    for one in entries:
        name = one["name"]
        row = (ASSUMED_TEXT.format(name) if one.get("assumed") else name, _estimate(one.get("q05")),
               _estimate(one.get("median")), _estimate(one.get("q95")), units.get(name, ""))
        rows.append(row + ((_estimate(one.get("truth")),) if truth else ()))
    return TableWords(columns, tuple(rows), right=frozenset({1, 2, 3, *((5,) if truth else ())}),
                      caption=RANGES_CAPTION + (TRUTH_CAPTION if truth else ""))


def _outside_a_box(named: str, what: str, value: float, box, unit: str = "") -> str:
    """That ``value``, ``what`` of the one ``named``, lies outside ``box``, with its unit and the range; "" inside."""
    ends = _ends(box)
    if ends is None or ends[0] <= value <= ends[1]:
        return ""
    said, low, high = (f"{one:.10g}" for one in (value, *ends))
    if ends[0] == ends[1]:
        return NOT_THE_ONE_TEXT.format(named, what, f"{said} {unit}".rstrip(), f"{low} {unit}".rstrip())
    return OUTSIDE_THE_RANGE_TEXT.format(named, what, f"{said} {unit}".rstrip(), f"{low} to {high} {unit}".rstrip())


def drive_outside(named: str, tones, phase: float, family, unit: str) -> str:
    """Why the drive ``named``, of ``tones``, each its frequency and its amplitude in ``unit``, at ``phase``, is none that
    ``family``, the designs the posterior in use was trained on, draws: the first of them; "" for one it draws."""
    if "sin" not in family.kinds:
        return NO_TONE_READ_TEXT.format(named)
    low, high = family.components
    if not low <= len(tones) <= high:
        return DRIVE_HAS_TEXT.format(named, _counted(len(tones), "tone"), _span(low, high))
    boxes = family.boxes.get("sin", {})
    one = len(tones) == 1
    for what, setting, values, its_unit in (
            ("its frequency" if one else "a frequency", "freq", [frequency for frequency, _amplitude in tones], "Hz"),
            ("its amplitude" if one else "an amplitude", "amp", [amplitude for _frequency, amplitude in tones], unit),
            ("its phase", "phase", [phase], "rad")):
        for value in values:
            said = _outside_a_box(named, what, value, boxes.get(setting), its_unit)
            if said:
                return said
    # a drive of the table is written with no constant part
    return CONSTANT_PART_READ_TEXT.format(named) if _outside_a_box(named, "", 0.0, boxes.get("offset")) else ""


def set_outside(spontaneous: int, drives: Sequence, family) -> list:
    """What of a table's counts no design of ``family`` has: of its ``spontaneous`` recordings, of its different
    ``drives``, each ``(how a sentence names it, its recordings)``, and of the recordings in all. Each a sentence with the
    place of the drive it is of among them, None for one of the table."""
    def holds(count, allowed, what, after=""):
        if allowed[0] <= count <= allowed[1]:
            return []
        there = "none" if allowed[1] == 0 else _span(*allowed) + (after if allowed[1] > 1 else "")
        return [(SET_HOLDS_TEXT.format(what, there), None)]

    said = holds(spontaneous, family.spontaneous, _counted(spontaneous, "spontaneous recording"))
    said += holds(len(drives), family.conditions, _counted(len(drives), "drive"), " different ones")
    low, high = family.repeats
    said += [(DRIVE_HAS_TEXT.format(named, _counted(count, "recording"), _span(low, high)), at)
             for at, (named, count) in enumerate(drives) if not low <= count <= high]
    total = spontaneous + sum(count for _named, count in drives)
    return said + holds(total, family.recordings, f"{_counted(total, 'recording')} in all")


def length_outside(number: int, length: float, family, interval: float) -> str:
    """That the recording ``number`` lasts ``length`` seconds, which none of ``family`` does, and what to do: to cut its
    file to as many of its frames, ``interval`` seconds apart, as the range takes, where it takes any; "" for one that
    may. Each length is held to the range as the experiment written of the table holds it (``length_in``)."""
    def outside(seconds: float) -> str:
        return _outside_a_box(f"Recording {number}", "its length", length_in(family.length, seconds), family.length, "s")

    said = outside(length)
    if not said:
        return ""
    low, high = _ends(family.length)
    if length < low:
        return f"{said} {ONLY_LONGER_TEXT}"
    most = math.floor(high / interval) + 1
    while most > 0 and length_in(family.length, most * interval) > high:      # however the quotient rounds
        most -= 1
    return said if most < 1 or outside(most * interval) else f"{said} {CUT_TEXT.format(most)}"


def _counted(count: int, noun: str) -> str:
    return f"{count or 'no'} {noun}{'' if count in (0, 1) else 's'}"


def left_out_words(name: str, left: Sequence[str]) -> str:
    """That the drives ``left`` of the saved experiment ``name``, each in words, are not in the table filled from it; ""
    when every one is."""
    if not left:
        return ""
    said = "; ".join(left)
    return ONE_LEFT_OUT_TEXT.format(name, said) if len(left) == 1 else LEFT_OUT_TEXT.format(len(left), name, said)


def recording_kind(recording, *, several: bool = False) -> str:
    """How a recording of a set observation is said beside its number: "spontaneous, 10 s", or "driven at 31.64 Hz, 10
    s" (each tone's frequency, joined; the drive's name in its experiment where none has one, "driven by pushed, 10 s"),
    from its condition and its length in seconds; with ``several`` drives it might be of, which it is: "driven at 30 Hz on
    F, 10 s"."""
    length = f"{float(getattr(recording, 'length', 0.0)):g}"
    condition = getattr(recording, "condition", None)
    if condition is None:
        return SPONTANEOUS_KIND.format(length)
    frequencies = [component.settings.get("freq") for component in getattr(condition, "components", ())]
    tones = " and ".join(f"{float(one):g}" for one in frequencies if one is not None)
    said = tones or condition.name
    if several:
        on = dict.fromkeys(component.entry_point for component in getattr(condition, "components", ()))
        return (DRIVEN_ON_KIND if tones else DRIVEN_BY_ON_KIND).format(said, " and ".join(on), length)
    return (DRIVEN_KIND if tones else DRIVEN_BY_KIND).format(said, length)


def recording_readings(readings, kinds) -> tuple[Fact, ...]:
    """Each recording read against what the training saw, from a set inference's ``recordings`` readings, by its number
    and its kind (``kinds``, by number, ``recording_kind``'s): inside as fine; outside as a warning, naming the first
    number past the range the training read, and for a posterior of several variables the one it is of, or else that its
    numbers lie far from the training's; and, when any is outside, that outside is a warning and never a stop."""
    facts, outside = [], False
    for reading in readings or ():
        if not isinstance(reading, dict):
            continue
        number = reading.get("recording")
        kind = kinds.get(number, "")
        if not reading.get("outside"):
            facts.append(Fact("fine", INSIDE_TEXT.format(number, kind)))
            continue
        outside = True
        past = [one for one in reading.get("past_range") or () if isinstance(one, dict)]
        if past:
            first = past[0]
            why = PAST_RANGE_TEXT.format(_past_number_words(first), _estimate(first.get("value")),
                                         _estimate(first.get("lo")), _estimate(first.get("hi")))
        else:
            why = FAR_TEXT
        facts.append(Fact("warn", OUTSIDE_TEXT.format(number, kind, why)))
    if outside:
        facts.append(Fact("info", OUTSIDE_MEANS_TEXT))
    return tuple(facts)


# ── what a press says of a setting ──
def _shown_value(value) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def pressed_reading(key: str, reading: str, usual=None) -> str:
    """What a press says of the setting ``key`` whose field reads ``reading``: a blank with the setting's usual value,
    as the stage's own refusal of a blank names it, or ``usual`` where the page has a usual value of its own; any other
    reading as it stands."""
    clause = default_clause(key) if usual is None else default_text(str(usual))
    return f"{reading[:-1]}{clause}." if reading.endswith(" is blank.") else reading


# ── the sixth step, the narrowing round ──
ROUND_START_WORDS = "Start the narrowing round"
#: Below this region level a round warns before the run, as the engine warns at its entry (its default, 0.999, less
#: 0.009): narrowing a region that tight removes part of the prior for good.
REGION_WARN_BELOW = 0.99
REGION_TEXT = "Tighter than {:g}. Narrowing removes part of the prior for good; no later round gets it back."
DIRECTIONS_TEXT = "At most {0}: the model has {0} parameters."
#: What the Narrowing round step says of the trainings a round trains: the posterior in use's own count, never typed.
ROUND_TRAININGS_TEXT = "Trainings: {}, as the posterior in use"
CHANGED_TO_TEXT = "Changed to the observation just made, {}. Before: {}."
#: Under the list while an observation a next step carried waits for the step's next reading of its list.
CARRIED_TEXT = "The observation carried here, {}, is chosen once this step reads its list again."
CANNOT_BE_USED_TEXT = "Cannot be used: this posterior was narrowed around another observation"
CANNOT_BE_USED_BLOCKS = "the observation cannot be used"
ROUND_USES_TEXT = "Posterior {} and its prior {}; observation {}{}."
ROUND_SOURCE_WORDS = {"simulated": ", a simulated cell, {} s", "experimental": ", your own recordings, {} s"}
#: What follows them for an observation of an experiment of several variables: those its recordings record.
ROUND_VARIABLE_TEXT = ", of the variable {}"
ROUND_VARIABLES_TEXT = ", of the variables {}"
NEEDS_AN_OBSERVATION = "Needs an observation: run an inference in step 5, or choose a saved one."
NEEDS_AN_OBSERVATION_BLOCKS = "needs an observation"
OWN_PRIOR_TEXT = "This posterior was trained with the prior in use, {}."
NOT_OWN_PRIOR_TEXT = "This posterior was trained with {}; the prior in use is {}. Load {} in step 2."
#: The same once that prior is no longer in Records: nothing that cannot be loaded is asked for.
NOT_OWN_PRIOR_GONE_TEXT = ("This posterior was trained with a prior no longer in Records; the prior in use is {}. A "
                           "narrowing round refuses this pair.")
ROUND_RESULT_TEXT = ("The posterior made here replaces the one in use in steps 3 to 5 and is valid only near this "
                     "observation.")
ROUND_IN_USE_TEXT = "In use from step 3 on: {}, narrowed around {}."
ROUND_CAME_FROM_TEXT = "The posterior it came from, {}, stays in Records; load it in step 3 to go back."
#: Of a round around an observation simulated from a cell, whose truth is known: where it lies, by the directions
#: narrowed.
ROUND_TRUTH_INSIDE_TEXT = ("The truth the observation was simulated from lies inside the region along every direction "
                           "narrowed, {0} of {0}.")
ROUND_TRUTH_OUTSIDE_TEXT = ("The truth the observation was simulated from lies outside the region along {} of the {} "
                            "directions narrowed (counted from 0, the best constrained): {}. This posterior cannot answer "
                            "with that truth.")
CHECK_THIS_WORDS = "Check this posterior"
SAME_OBSERVATION_WORDS = "Run inference on the same observation"
#: What a kept narrowing round's Resume does, as the step's list of kept rounds says it beneath them.
ROUND_RESUME_TEXT = "Resume trains on in the region it was drawn in; the region is never drawn again."
#: The question before a round of a posterior that a round narrowed already goes on after a reopening, which reads that
#: posterior again: its title, its sentence, what it says beneath, and the answer that goes on.
ROUND_ON_NARROWED_TITLE = "Go on from a narrowed posterior?"
ROUND_ON_NARROWED_TEXT = ("This round narrows {} further, which was itself narrowed around {} and is valid only near that "
                          "observation.")
ROUND_ON_NARROWED_THEN = "If you go on, the round's record says that you accepted this."
GO_ON_WORDS = "Go on"


def round_uses(posterior: str, prior: str, observation: str, body) -> str:
    """What "Before you start" says the round uses: the posterior in use, its prior and the observation, by their
    labels, and, from the observation's record's body, where it came from and its recordings' length, when every
    recording is as long, and, for an experiment of several variables, those its recordings record."""
    source = body.get("source") if isinstance(body, dict) else None
    source = source if isinstance(source, dict) else {}
    said = ROUND_SOURCE_WORDS.get(source.get("kind"), "")
    lengths = set()
    for recording in source.get("recordings") or ():
        try:
            lengths.add(float(recording.get("length")))
        except (AttributeError, TypeError, ValueError):
            lengths.add(None)
    seconds = lengths.pop() if len(lengths) == 1 else None
    tail = said.format(f"{seconds:g}") if said and seconds is not None and math.isfinite(seconds) else ""
    variables = _recorded_of_several(body)
    if variables:
        tail += (ROUND_VARIABLE_TEXT if len(variables) == 1 else ROUND_VARIABLES_TEXT).format(variables_words(variables))
    return ROUND_USES_TEXT.format(posterior, prior, observation, tail)


def narrows_around(posterior, digest) -> bool:
    """Whether a narrowing round from ``posterior``, the posterior in use as the session holds it (None for none), can
    be run around the observation whose digest is ``digest``: around any, unless the posterior was itself narrowed
    around one, and then around that one alone, by its digest. The round greys its list of observations by it, and an
    inference's result offers to narrow around its observation by it. A posterior trained on sets of recordings holds
    that digest in its region, one of the earlier design in its posterior."""
    narrowed = getattr(getattr(posterior, "region", None), "observation_digest", None)
    if narrowed is None:
        narrowed = getattr(getattr(posterior, "posterior", None), "x_obs_digest", None)
    return narrowed is None or digest == narrowed


def round_facts(*, needs: Sequence[str] = (), uses: str = "", prior_own=None, total: str = "", tight: bool = False,
                result: bool = True, memory: str = "", others_pending: Sequence[str] = (),
                name_facts: Sequence[Fact] = (), field_facts: Sequence[Fact] = (),
                plan_lines: Sequence[Fact] = ()) -> tuple[Fact, ...]:
    """The facts of the sixth step, in the order of its table, those that block first. ``needs``: what is missing of
    "posterior", "prior" and "observation", each blocking until a load or a run brings it. ``uses``: what the round
    uses. ``prior_own``: the prior in use by its label when it is the posterior's own, ``(the prior it was trained with,
    the prior in use)`` by their labels when it is not, which blocks, the first "" for a prior no longer in Records,
    which a sentence of its own says; None when nothing can be said. ``total``: how long the round's trainings may take
    on the card. ``tight``: the region's level is under ``REGION_WARN_BELOW``, a warning that never blocks. ``result``:
    that the posterior made replaces the one in use. Then the memory limit, the other steps' changes not applied, the
    names', the fields' and the plan's facts. Reads nothing."""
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
    if total:
        facts.append(Fact("info", total))
    if tight:
        facts.append(Fact("warn", REGION_TEXT.format(REGION_WARN_BELOW)))
    if result:
        facts.append(Fact("warn", ROUND_RESULT_TEXT))
    if memory:
        facts.append(Fact("info", memory))
    facts += [Fact("warn", said) for said in others_pending if said]
    return ordered((*facts, *name_facts, *field_facts, *plan_lines))


#: The answer of a page's question that starts nothing.
CANCEL = "Cancel"


#: The words beside a check's greyed button, by what greys it: the posterior it needs, a prior in use that is not the
#: posterior's own.
NEEDS_A_POSTERIOR_BLOCKS = "needs a posterior"
OTHER_PRIOR_BLOCKS = "the prior in use is not the posterior's own"

#: The blocks that neither waiting nor an edit on the page lifts, beside which the button reads "Cannot start:": a model
#: parameter inference cannot take, a file or a record that cannot be read, a record made for another model. Every
#: other block is lifted on the page (a field, a
#: choice, a name, a step applied, a record chosen or made, a prior or a posterior loaded) and reads "Cannot start
#: yet:".
FINAL_BLOCKS = frozenset({UNUSABLE_BLOCKS, NO_MODEL_BLOCKS, BOUNDS_BLOCKS, PRIOR_BLOCKS, OTHER_MODEL_BLOCKS,
                          POSTERIOR_BLOCKS, OTHER_MODEL_POSTERIOR_BLOCKS, EXPERIMENT_UNREAD_BLOCKS,
                          DESIGN_UNREAD_BLOCKS})
