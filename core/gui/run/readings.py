"""What the run's page reads off the engine's lines: one table, a row for each line it reads, and the window's own
sentence for each warning and error it can say in its own words.

A row holds the line's exact form as the engine writes it, ``<name>`` standing for what varies, and the line is
matched on its whole shape, never on how it begins: a pass saved and a save that failed both begin ``[fit]``. A line no row matches is text, never an error. Each row names the engine module that writes its line,
as a dotted path written out: nothing of the engine is imported here, and neither is the toolkit, so the table can be read and tested with no window and no engine
loaded. A test holds each row to the module it names, so a line reworded in the engine fails it.

``message`` says which rows are messages on the run's page: a warning or an error, and the lines of information
of a training on sets of recordings, each said in the window's own words: its start, each pass, its end, a resume, a
training of an average begun and the averaging. Any
other warning or error is a message too, said from the engine as it stands. A print (a line at ``info`` from the
output stream, or at ``err``) never is.
"""
import re
from dataclasses import dataclass

from ..texts import duration_text, number_text

# What each placeholder of a form matches, and how its text is read. A whole number may carry the commas the
# engine writes between thousands; a real number is any the engine prints, an infinity and a non-number among
# them; a text is the shortest that lets the rest of the line match.
_WHOLE = r"-?\d[\d,]*"
_REAL = r"[-+]?(?:inf|nan|\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?)"
_TEXT = r".+?"

_PLACES: dict[str, str] = {
    **{name: _WHOLE for name in (
        "batches", "rows", "n", "passes", "pass_rows", "validation_rows", "max_passes", "seed", "member",
        "trainings", "calls", "recordings", "redrawn", "over")},
    **{name: _REAL for name in ("training_loss", "validation_loss", "best", "rate", "minutes", "wall_s")},
    **{name: _TEXT for name in (
        "id", "error", "reason", "path", "what", "how", "progress", "model", "experiment", "whose", "name",
        "redrawn_what", "sizes")},
}
# The placeholders read as numbers; every other is kept as written.
_WHOLES = frozenset(name for name, rx in _PLACES.items() if rx == _WHOLE)
_REALS = frozenset(name for name, rx in _PLACES.items() if rx == _REAL)
_PLACEHOLDER = re.compile(r"<(\w+)>")


@dataclass(frozen=True)
class Reading:
    """One line read: the row's name, what its placeholders held (whole numbers and real numbers read as numbers,
    the rest as written) and the level the line arrived at."""
    name: str
    values: dict
    level: str


@dataclass(frozen=True)
class Row:
    """One line the window reads. ``form`` is the line as the engine writes it, ``<name>`` for what varies;
    ``pattern`` the expression made from it; ``module`` the engine module that writes it, a dotted path; ``sentence``
    the window's own words for it, with the same placeholders; ``message``: "warning", "error", "information" or
    None."""
    name: str
    form: str
    pattern: re.Pattern
    module: str
    sentence: str | None
    message: str | None


def _pattern(form: str) -> re.Pattern:
    """The expression that matches a line of ``form`` whole: its fixed words as they are, each placeholder as
    ``_PLACES`` gives it."""
    parts, at = [], 0
    for found in _PLACEHOLDER.finditer(form):
        parts.append(re.escape(form[at:found.start()]))
        name = found.group(1)
        parts.append(f"(?P<{name}>{_PLACES[name]})")
        at = found.end()
    parts.append(re.escape(form[at:]))
    return re.compile("".join(parts), re.DOTALL)


def _row(name, form, module, *, sentence=None, message=None) -> Row:
    return Row(name, form, _pattern(form), module, sentence, message)


_FIT = "core.SBI.fit_state"
_SETS, _AVERAGE, _SET_FIT = "core.SBI.set_training", "core.SBI.set_average", "core.SBI.set_fit_state"
# What a training on sets of recordings is started with, as its first line says it and its sentence repeats it.
_SET_SIZES = ("<pass_rows> rows a pass, <validation_rows> validation rows, at most <max_passes> passes, seed <seed>")

ROWS: tuple[Row, ...] = (
    # the training saved as it goes, kept, resumed: the lines a training on sets of recordings writes as it saves
    _row("fit_resume_fallback", "[fit] the newest saved pass of the kept training <id> could not be read; it "
         "resumes from the pass before it, pass <passes>.", _FIT,
         sentence="The newest saved pass of the kept training could not be read; it resumes from the pass before "
                  "it, pass <passes>.", message="warning"),
    _row("fit_mark_failed", "[fit] could not mark the kept training <id> as one that cannot be resumed (<error>).",
         _FIT, message="warning"),
    _row("fit_folder_left", "[fit] could not remove the folder <path>, which holds no kept training (<error>); the "
         "store lists it as a leftover to clear.", _FIT,
         sentence="A folder of a training that was not kept could not be removed; Records lists it as a leftover "
                  "to clear.", message="warning"),
    _row("fit_saved", "[fit] saved after pass <passes>.", _FIT),
    _row("fit_save_failed", "[fit] the last save failed: <reason>; the kept training stands at pass <passes>.", _FIT,
         sentence="The last save of the training failed (<reason>); the kept training stands at pass <passes>.",
         message="warning"),
    _row("fit_save_failed_nothing_kept", "[fit] the last save failed: <reason>; nothing is kept yet.", _FIT,
         sentence="The last save of the training failed (<reason>); nothing of it is kept yet.",
         message="warning"),
    _row("fit_stopped_not_saved_here", "[fit] the training stopped before it saved a pass in this process; it is "
         "kept as fit <id>, as it was after pass <passes>.", _FIT),
    _row("fit_stopped_kept", "[fit] the training stopped after pass <passes> and is kept as fit <id> (<how>).",
         _FIT),
    _row("fit_stop_write_failed", "[fit] could not write the kept training's <what> as it stopped (<error>).", _FIT,
         message="warning"),
    _row("fit_finish_mark_failed", "[fit] could not mark the kept training <id> finished (<error>).", _FIT,
         message="warning"),
    _row("fit_remove_failed", "[fit] the kept training <id> could not be removed after its posterior was written "
         "(<error>); it can be deleted.", _FIT, message="warning"),
    # a training on sets of recordings: its start, each pass, its cap, its end, a resume, a stop that kept nothing;
    # a training of an average begun, the averaging and the average written
    _row("sets_training", "[sets] training a posterior of <model> on sets of recordings drawn from the family of the "
         f"experiment '<experiment>': {_SET_SIZES}.", _SETS,
         sentence=f"The training began: {_SET_SIZES}.", message="information"),
    _row("sets_training_resumed", "[sets] training a posterior of <model> on sets of recordings drawn from the family "
         f"of the experiment '<experiment>': {_SET_SIZES}; resuming the kept training <id>.", _SETS,
         sentence=f"The kept training <id> resumed: {_SET_SIZES}.", message="information"),
    _row("sets_pass", "[sets] pass <passes>: training loss <training_loss>, validation loss <validation_loss>, the "
         "best <best>; learning rate <rate>; <calls> calls of <batches> batches, <rows> rows and <recordings> "
         "recordings left out, <redrawn> <redrawn_what> drawn again; <minutes> minutes in.", _SETS,
         sentence="Pass <passes> ended; the best so far is pass <best_pass>.", message="information"),
    _row("sets_cap", "[sets] the training stopped at its wall-clock cap of <wall_s> s, after <passes> passes and "
         "<minutes> minutes, before its patience ran out: it is cut short.", _SETS,
         sentence="The training reached its time limit after <passes> passes, before its patience ran out: it is cut "
                  "short.", message="warning"),
    _row("sets_stopped", "[sets] the training stopped (<how>) after <passes> passes and <minutes> minutes, its best "
         "validation loss <best>.", _SETS,
         sentence="The training ended <ended> after <passes> passes and <took>; its best validation loss is <best>.",
         message="information"),
    _row("sets_resuming", "[sets] resuming the kept training <id> after pass <passes> (<progress>); nothing is read "
         "back first.", _SET_FIT,
         sentence="The kept training <id> resumes after pass <passes> (<progress>).", message="information"),
    _row("sets_nothing_kept", "[sets] the training stopped before its fit saved a pass, so no kept training was made.",
         _SET_FIT, sentence="The training stopped before its first pass was saved, so no kept training was made.",
         message="information"),
    _row("sets_member", "[sets] training <member> of <trainings> for <whose>, seed <seed>.", _AVERAGE,
         sentence="Training <member> of <trainings> began, from seed <seed>.", message="information"),
    _row("sets_averaging", "[sets] the <trainings> trainings are averaged into '<name>'.", _AVERAGE,
         sentence="The <trainings> trainings are being averaged into '<name>'.", message="information"),
    _row("sets_averaging_unnamed", "[sets] the <trainings> trainings are averaged, the average unnamed.", _AVERAGE,
         sentence="The <trainings> trainings are being averaged; the average has no name.", message="information"),
    _row("sets_average_written", "[sets] every recording a check reads is read by all <n> members' encoders: its sizes "
         "are the members' least over <over>, <sizes>.", _AVERAGE,
         sentence="The average is written: every recording a check reads is read by all <n> trainings' encoders.",
         message="information"),
    # the window's own file
    _row("text_file_broken", "The run's text file could not be written (<error>); the full text is still on the "
         "page.", "core.gui.run.textfile",
         sentence="The run's text file could not be written (<error>); the full text is still on the page.",
         message="warning"),
)
NAMES: tuple[str, ...] = tuple(row.name for row in ROWS)
_BY_NAME = {row.name: row for row in ROWS}
# What a set training's end says stopped it, by the trainer's own word for it; a word not here is said as written.
SET_STOPS = {"patience": "when its patience ran out", "wall_clock": "at its time limit",
             "max_passes": "at its pass limit"}
# What a row's sentence says that its line does not hold as written: how a set training ended, and how long it
# took, in words.
_SAID = {"sets_stopped": lambda values: {"ended": SET_STOPS.get(values["how"], f"({values['how']})"),
                                         "took": duration_text(values["minutes"] * 60)}}


def read(text: str, level: str) -> Reading | None:
    """The reading of one line, or None when no row matches it whole. The line is read without the spaces around
    it; a whole number loses its commas, and a real number is read as one."""
    line = text.strip()
    for row in ROWS:
        found = row.pattern.fullmatch(line)
        if found is not None:
            return Reading(row.name, {name: _value(name, said) for name, said in found.groupdict().items()}, level)
    return None


def sentence(reading: Reading, *, count: int = 1, given: dict | None = None) -> str | None:
    """The window's own sentence for a reading, its placeholders filled in (a number as the window writes one), or
    None when its row has none. ``count`` is how many such lines a message stands for; ``given`` what the sentence
    says that the line does not hold, as the run's model reads it (a set training's best pass so far)."""
    row = _BY_NAME[reading.name]
    if row.sentence is None:
        return None
    values = {**reading.values, **(given or {}), "count": count}
    values.update(_SAID.get(row.name, lambda _: {})(values))
    return _PLACEHOLDER.sub(lambda found: _said(values[found.group(1)]), row.sentence)


def _value(name: str, said: str | None):
    if said is None:
        return None
    if name in _WHOLES:
        return int(said.replace(",", ""))
    if name in _REALS:
        return float(said.replace(",", ""))
    return said


def _said(value) -> str:
    return number_text(value) if isinstance(value, int) and not isinstance(value, bool) else str(value)
