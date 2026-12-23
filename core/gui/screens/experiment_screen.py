"""The page an experiment is typed on: what a person records of a cell, which a training then simulates.

The left column holds the name, the frame interval and what is recorded, then the usual set of recordings, then how far
sets may differ from it, with what is rarely changed shut under them. Beside them stand three sets a training might draw
from those ranges, and the three it will be checked on. Under both stands what a save would do and what stands in its way.
The experiment itself, half typed or wrong, is an ``experiment_draft.ExperimentDraft``: the page shows it, keeps it as the
fields stand, and hands it on to be read and saved. No rule about experiments is written here, and the page never says
what is not in the draft's words.

THE RANGES are PRISM's until a person types one: each reading shows what the usual set proposes, and writes in no field but
theirs, and in none a person typed in. So a number half typed anywhere, "1e-" or "6,5", stays as it stands.

AN EXPERIMENT THAT STAYS AS IT IS opens closed, saying why: one a training was made for, one of a name PRISM keeps for a
set it checks a training on, and one that holds what no field here shows. "Save a copy…" opens the first two under another
name.

The page is reached from the list of Your own models and from the first step of Parameter inference, which its way back
returns to.
"""
import logging

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLineEdit, QPushButton, QVBoxLayout, QWidget

from core.artifacts import used
from core.Helpers import experiment_draft, model_store
from core.Helpers.experiment_draft import FULL_CIRCLE, SETS_SHOWN
from core.Helpers.model_draft import Line
from core.refusals import Refusal

from .. import design
from ..run.view import WordsAndButtons
from ..session import USUAL_EXPERIMENT
from ..step_facts import family_words
from ..widgets.ask import ask_text
from ..widgets.choice import Choice
from ..widgets.form import FOLD_WORDS
from ..widgets.labeled_inputs import _NumberField
from ..widgets.message_row import MessageRow
from ..widgets.page import Sentence, _may_wrap
from ..widgets.ruled import Ruled, SectionHead
from .experiment_rows import (END_W, CheckedSet, DrawnSet, DrivenRow, DrivesRow, FieldRow, HeldNumber, RangeRow, RareFold,
                              RecordedRow, SpontaneousRow, bars_key, recorded_titles, usual_titles)
from .model_rows import _label, comma_in, flat
from .typed_page import NOTHING_CHANGED, Rows, TypedPage, lets_go, link, note

log = logging.getLogger(__name__)

TITLE, TITLE_OF = "Experiment", "Experiment for {}"
SENTENCE = "What you record of a cell. The training simulates recordings like these, so it can read yours."
SENTENCE_OF = "For {}. " + SENTENCE
#: The longest name of a model the title holds; a longer one stands in the sentence, which wraps.
TITLE_MOST = 26
NOTHING_OPEN = "No experiment is open. Choose Experiments beside a model of your own."

SHOWN_WORDS, NEW_WORDS, UNSAVED_WORDS = "Experiment shown", "New experiment", "not saved yet"
RECORDED_NOTE = ("One row a variable. The noise is the standard deviation of what the instrument adds, in the unit the "
                 "variable is shown in.")
USUAL_NOTE = "What you would record of a typical cell."
RANGES_TITLE = "How far your sets may differ"
RANGES_NOTE = ("Filled from your usual set; a range you type stays as you typed it. The training draws a new set for every "
               "example, anywhere inside.")
DRAWN_TITLE, AGAIN_WORDS = "Three sets it might draw", "Draw again"
NONE_DRAWN = "None can be drawn from what is typed yet."
CHECKED_TITLE = "Your training will be checked on"
FRAMES_WORDS = "{} frames a second"
ANY_PHASE, NO_FORCE = "any phase", "none"

#: Each range the form shows, by its key: its label, its unit ("" for a count, None for the drive's own), whether it is a
#: count. The first ones stand in the open, the others under "Rarely changed".
IN_THE_OPEN = {"spontaneous": ("Spontaneous recordings", "", True), "conditions": ("Different drives", "", True),
               "repeats": ("Recordings of each drive", "", True), "recordings": ("Recordings in all", "", True),
               "length": ("Length of a recording", "s", False), "freq": ("Drive frequency", "Hz", False),
               "amp": ("Drive amplitude", None, False)}
RARELY = {"components": ("Tones at once", "", True), "phase": ("Phase", "rad", False),
          "offset": ("Constant force", None, False)}
DRIVES_WORDS = "Drives a set may have"

COPY_WORDS, COPY_TITLE = "Save a copy…", "Save a copy"
COPY_SENTENCE = "The copy opens here with every field open. {} stays as it is, and nothing is written until you save."
LEAVE_AND_OPEN, LEAVE_AND_BEGIN = "Leave it and open {}", "Leave it and begin a new one"
NO_NAME_YET = "an experiment with no name yet"
CANNOT_OPEN = "The experiment {} cannot be opened. {}"
CANNOT_READ = "Its file cannot be read."
CANNOT_BEGIN, CANNOT_READ_MODEL = "No new experiment can be begun. {}", "The files of its model cannot be read."
#: What is said of a number typed while another unit stood beside it than the one it is read in now: an amplitude, with its
#: drive and its unit, a noise, with its variable and what that is shown in, and the two ends of a range, by its label, or
#: the one of them that was.
AMPLITUDE_TYPED_IN = "The amplitude {} was typed in {}, and {} is given in {}: the number stands as it was typed."
THE_VARIABLE = "the variable"
NOISE_TYPED_IN = "The noise {} of {} was typed {}, and {} is shown {} now: the number stands as it was typed."
RANGE_TYPED_IN = ("The range of the {}, {} to {}, was typed in {}, and is in {} now: its numbers stand as they were typed.")
END_TYPED_IN = "The {} end of the range of the {}, {}, was typed in {}, and is in {} now: it stands as it was typed."
#: How often a variable is recorded, in the line of what is rarely changed.
EVERY_SET, HALF_THE_SETS, SHARE_OF_THE_SETS = "every set", "half the sets", "{:g} % of the sets"
NO_SHARE = "a share of the sets that is still to be typed"
SAVED = "Saved {}."


def _another(was: str, unit: str) -> bool:
    """Whether a number typed in ``was`` is another one in ``unit``; not where either is not known."""
    return bool(was and unit) and not model_store.one_unit(was, unit)


def _in_unit(unit: str) -> str:
    """What a number is given in, ``unit``, as a sentence says it; "" is no unit."""
    return f"in {unit}" if unit else "with no unit"


def _how_often(share: "float | None") -> str:
    """How often a variable is recorded, ``share`` of the sets, as a person says it."""
    return (NO_SHARE if share is None else EVERY_SET if share == 1 else HALF_THE_SETS if share == 0.5 else
            SHARE_OF_THE_SETS.format(float(f"{100 * share:.3g}")))


class ExperimentScreen(TypedPage):
    """The page. ``on_saved(model, name)`` is called after a save that wrote; ``on_back()`` when the page it was opened from
    is asked for. ``load`` opens an experiment of a model, ``begin`` a new one, and ``open_for`` the one a person most
    likely wants."""

    SAVE_WORDS, BACK_WORDS = "Save experiment", "Back to your models"
    CLOSED_TITLE = "About this experiment"
    BUSY_TEXT = "Wait for the running task to finish before saving an experiment."
    NOT_SAVED = "Experiment not saved"
    NOT_READ = "PRISM could not read the experiment as it stands here. What went wrong is in the window's log file."
    SAYS_ITS_OWN = ("experiment",)

    def __init__(self, on_saved=None, on_back=None, parent=None) -> None:
        super().__init__(on_back, parent)
        self._on_saved = on_saved
        self._reading = None                                 # the last reading shown
        self._asked = False                                  # a save was stopped: what is only blank is said too
        self._of = None                                      # the model the rows were made for
        self._gone = ()                                      # the drives named in the ranges that the model has not
        self._lay_out(TITLE, SENTENCE, self._left(), self._right(), self._above())
        for row in (self.name_row, self.about_row):
            row.field.textChanged.connect(self._typed)
        self.interval_edit.textChanged.connect(self._typed)
        self._clear()

    # ── the parts ──
    def _above(self) -> QWidget:
        """Why an experiment opened closed, with what can be done with it; or that none is open."""
        held = QWidget()
        lines = QVBoxLayout(held)
        flat(lines)
        lines.setSpacing(0)
        self.used_line = MessageRow("lock", "")
        self.copy_button = QPushButton(COPY_WORDS)
        self.copy_button.clicked.connect(self._copy_pressed)
        self.used_box = WordsAndButtons(self.used_line, [self.copy_button])
        self.nothing_open = Sentence(NOTHING_OPEN)
        for part in (self.used_box, self.nothing_open):
            lines.addWidget(part)
        return held

    def _left(self) -> QWidget:
        held = QWidget()
        lines = QVBoxLayout(held)
        flat(lines)
        lines.setSpacing(design.scaled(design.GAP["block"]))
        self.shown_box, self.new_button = Choice(most=260), QPushButton(NEW_WORDS)
        self.shown_box.setPlaceholderText(UNSAVED_WORDS)
        self.shown_box.setAccessibleName(SHOWN_WORDS)
        self.shown_box.activated.connect(self._other_experiment)
        self.new_button.clicked.connect(self._new_pressed)
        self.shown_row = FieldRow(SHOWN_WORDS, self.shown_box, self.new_button)
        self.name_edit, self.about_edit = QLineEdit(), QLineEdit()
        self.name_edit.setAccessibleName("Name of the experiment")
        self.name_edit.setFixedWidth(design.scaled(260))
        self.about_edit.setAccessibleName("Description of the experiment")
        self.interval_edit = HeldNumber("Frame interval", END_W, per=1000.0)
        self.frames_note = _label("", "small")
        self.name_row = FieldRow("Name", self.name_edit)
        self.interval_row = FieldRow("Frame interval", self.interval_edit, _label("ms"), self.frames_note)
        for row in (self.shown_row, self.name_row, self.interval_row):
            lines.addWidget(row)
        self._tables = QVBoxLayout()                         # what is recorded and the usual set: each model has its own
        flat(self._tables)
        self._tables.setSpacing(design.scaled(design.GAP["block"]))
        lines.addLayout(self._tables)
        self.recorded = self.usual = self.spontaneous = None

        self.ranges: dict = {}
        ranges = QVBoxLayout()
        flat(ranges)
        ranges.setSpacing(design.scaled(design.GAP["side_block"]))
        ranges.addWidget(SectionHead(RANGES_TITLE))
        ranges.addWidget(note(RANGES_NOTE))
        self._open_ranges = ranges
        self.fold = RareFold()
        for box, rows in ((ranges, IN_THE_OPEN), (self.fold.held, RARELY)):
            for key, (words, unit, whole) in rows.items():
                row = self.ranges[key] = RangeRow(words, unit or "", whole=whole)
                row.changed.connect(self._typed)
                box.addWidget(row)
        lines.addLayout(ranges)
        lines.addWidget(self.fold)
        self.fold.setVisible(True)                           # only once it has its place: it would show as a window
        self.fold.button.clicked.connect(lambda _checked=False: self._chain())
        self._shares, self._held_shares = QVBoxLayout(), []
        flat(self._shares)
        self._shares.setSpacing(design.scaled(design.GAP["side_block"]))
        self.fold.held.addLayout(self._shares)
        self.about_row = FieldRow("Description", self.about_edit, wide=True)
        self.fold.held.addWidget(self.about_row)
        lines.addStretch(1)
        return held

    def _right(self) -> QWidget:
        """The sets a training might draw, and those it is checked on."""
        held = QWidget()
        lines = QVBoxLayout(held)
        flat(lines)
        lines.setSpacing(design.scaled(design.GAP["field_message"]))
        head = SectionHead(DRAWN_TITLE)
        self.again_button = link(AGAIN_WORDS)
        self.again_button.clicked.connect(self._again_pressed)
        head.add_right(self.again_button)
        lines.addWidget(head)
        self.drawn = [DrawnSet(at) for at in range(SETS_SHOWN)]
        self.none_drawn, self.key = note(NONE_DRAWN), bars_key()
        for part in (*self.drawn, self.key, self.none_drawn):
            lines.addWidget(part)
        self.checked_box = QWidget()
        checked = QVBoxLayout(self.checked_box)
        flat(checked)
        checked.addSpacing(design.scaled(design.GAP["block"]))
        checked.addWidget(SectionHead(CHECKED_TITLE))
        room = design.scaled(design.GAP["side_block"])
        table = Ruled(bottom=design.SIZE["rule"], gap_top=room, gap_bottom=room)
        table.box.setSpacing(room)
        self.checked = [CheckedSet() for _at in range(3)]
        for row in self.checked:
            table.box.addWidget(row)
        checked.addWidget(table)
        lines.addWidget(self.checked_box)
        lines.addStretch(1)
        held.setMinimumWidth(design.scaled(340))
        return held

    def _build_tables(self, of, gone: tuple = ()) -> None:
        """The table of what is recorded and that of the usual set, for the model ``of``: what a variable is shown in and
        which drives there are is its own. Which of them a set may have is asked of several, and of the drives ``gone``,
        which the experiment names and the model has not."""
        for part in (self.recorded, self.usual):
            if part is not None:
                self._tables.removeWidget(part)
                part.hide()
                part.deleteLater()
        self._of, self._gone = of, gone
        self.recorded = Rows("What is recorded", "Add a variable", RECORDED_NOTE, lambda: RecordedRow(of.scales), None,
                             recorded_titles(of.scales), added=lambda: experiment_draft.another_variable(self._draft))
        units = tuple(of.drives.values()) or ("",)
        self.spontaneous = SpontaneousRow(units)
        above = QWidget()
        lines = QVBoxLayout(above)
        flat(lines)
        lines.setSpacing(0)
        lines.addWidget(usual_titles(units))
        lines.addWidget(self.spontaneous)
        lines.addSpacing(design.scaled(design.GAP["side_block"]))
        self.usual = Rows("Your usual set of recordings", "Add a drive", USUAL_NOTE, lambda: DrivenRow(of.drives), None,
                          above, added=lambda: experiment_draft.another_drive(self._draft))
        self.usual.add_button.setVisible(bool(of.drives))
        self.spontaneous.changed.connect(self._typed)
        for table in (self.recorded, self.usual):
            self._tables.addWidget(table)
            table.changed.connect(self._typed)
            table.joined.connect(self._joined)
        old = self.ranges.pop("entries", None)
        if old is not None:
            self._open_ranges.removeWidget(old)
            old.hide()
            old.deleteLater()
        if len(of.drives) > 1 or gone:
            row = self.ranges["entries"] = DrivesRow(DRIVES_WORDS, of.drives, gone)
            row.changed.connect(self._typed)
            self._open_ranges.addWidget(row)

    def _is_of(self, of) -> bool:
        """Whether the tables were made for the model ``of``, its drives and its scales in the units it gives them in."""
        return self._of is not None and (self._of.name, self._of.scales, self._of.drives) == (of.name, of.scales, of.drives)

    @staticmethod
    def _not_the_models(draft, of) -> tuple:
        """The drives a person's own choice of those a set may have names, or the file's, that the model ``of`` has not."""
        return tuple(name for name in draft.ranges.get("entries", ()) if "entries" in draft.typed and name not in of.drives)

    def _joined(self) -> None:
        """A row came or went: each variable has its row of how often it is recorded, and the Tab key goes through."""
        held, self._held_shares = self._held_shares, [row.share for row in self.variables]
        for share in held:
            if share not in self._held_shares:
                self._shares.removeWidget(share)
                share.hide()
                share.deleteLater()
        for share in self._held_shares:
            if share not in held:
                self._shares.addWidget(share)
        self._chain()

    # ── what stands on the page ──
    @property
    def variables(self) -> list:
        """The rows of what is recorded, in order; so for the drives of the usual set."""
        return self.recorded.rows if self.recorded is not None else []

    @property
    def drives(self) -> list:
        return self.usual.rows if self.usual is not None else []

    def is_closed(self) -> bool:
        return self._draft is None or bool(self._reading is not None and self._reading.stays)

    def first_focus(self) -> QWidget:
        """Where the keyboard starts: the experiment's name; on a page that opened closed, the first thing that can be
        done."""
        return next((part for part in (self.name_edit, self.copy_button)
                     if self._draft is not None and part.isEnabled() and not part.isHidden()), self.back_button)

    def set_back(self, words: str) -> None:
        """What the way back says: the page this one was opened from."""
        self.back_button.setText(words)

    def unsaved(self) -> str:
        """The experiment on the page, as a question names it, where something was typed since it was opened, saved or
        begun; "" where nothing was."""
        if self._draft is None or not self._has_changed(self._draft):
            return ""
        name = self._draft.name.strip()
        return f"the experiment {name}" if name else NO_NAME_YET

    _has_changed = staticmethod(experiment_draft.has_changed)

    # ── opening ──
    def _clear(self) -> None:
        """The page with no experiment open."""
        self._draft = self._reading = None
        for part in (self.columns, self.used_box, self.before_box):
            part.setVisible(False)
        self.nothing_open.setVisible(True)
        self.save_button.setEnabled(False)

    def begin(self, model: str) -> None:
        """A new experiment of ``model``."""
        self._open(experiment_draft.new_experiment(model))

    def load(self, model: str, name: str) -> None:
        """The experiment ``name`` of ``model``, read from its file; one that stays as it is, closed. An error reading it
        goes to the caller, and the page keeps what it held."""
        self._open(experiment_draft.open_experiment(model, name))

    def open_for(self, model: str) -> None:
        """The experiment of ``model`` a person most likely wants: ``development``, else the first of its folder that can be
        opened, else a new one. One that cannot be opened is said at the foot."""
        names, faults = experiment_draft.experiments_of(model), []
        for name in sorted(names, key=lambda name: name != USUAL_EXPERIMENT):
            try:
                draft = experiment_draft.open_experiment(model, name)
            except (OSError, ValueError) as error:           # a refusal is a ValueError too
                faults.append(self.cannot_open(name, error))
                continue
            break
        else:
            draft = experiment_draft.new_experiment(model)
        self._open(draft)
        if faults:
            self._say_foot("warn", faults[0])

    @staticmethod
    def cannot_open(name: str, error: Exception) -> str:
        """Why the experiment ``name`` cannot be opened, in words for a person; the error itself goes to the log."""
        log.warning("The experiment %s could not be opened.", name, exc_info=error)
        return CANNOT_OPEN.format(name, error.message if isinstance(error, Refusal) else CANNOT_READ)

    def _open(self, draft) -> None:
        self._asked = False
        self._show(draft)
        self.scroller.verticalScrollBar().setValue(0)
        self.read_now()

    def _show(self, draft) -> None:
        """``draft`` in the fields. The ranges PRISM proposes, and the sets beside them, follow with its reading."""
        self._showing = True
        try:
            gone = self._not_the_models(draft, draft.of)
            if not self._is_of(draft.of) or gone != self._gone:
                self._build_tables(draft.of, gone)
            self._draft, self._reading = draft, None
            self.nothing_open.setVisible(False)
            self.columns.setVisible(True)
            in_title = len(draft.model) <= TITLE_MOST
            self.head.title.setText(TITLE_OF.format(draft.model) if in_title else TITLE)
            self.head.set_sentence(SENTENCE if in_title else SENTENCE_OF.format(_may_wrap(draft.model)))
            for field in self.findChildren(HeldNumber):
                field.drop_half_typed()
            names = experiment_draft.experiments_of(draft.model)
            self.shown_box.clear()
            self.shown_box.addItems(names)
            self.shown_box.setCurrentIndex(names.index(draft.original) if draft.original in names else -1)
            self.shown_row.setVisible(bool(names))
            self.name_edit.setText(draft.name)
            self.about_edit.setText(draft.about)
            self.about_edit.setCursorPosition(0)             # a long one is read from its beginning
            self.interval_edit.hold(draft.interval)
            self.recorded.show_rows(draft.variables)
            self.spontaneous.show_value(draft.spontaneous)
            self.usual.show_rows(draft.drives)
            for key, row in self.ranges.items():
                row.show_ends(() if key == "entries" else (None, None))
                if key in draft.ranges:
                    row.show_ends(draft.ranges[key])
                row.take_typed()
            self._say_foot("", "")
        finally:
            self._showing = False

    # ── reading as typed ──
    def _gather(self) -> None:
        """The draft as the fields stand. A range PRISM proposes is no person's until one of its ends is typed."""
        draft = self._draft
        draft.name, draft.about = self.name_edit.text(), self.about_edit.text()
        draft.interval = self.interval_edit.value_or_none()
        draft.variables, draft.drives = self.recorded.values(), self.usual.values()
        draft.spontaneous = self.spontaneous.value()
        for key, row in self.ranges.items():
            if row.take_typed():
                draft.typed.add(key)
            if key in draft.typed and not row.isHidden():
                draft.ranges[key] = row.held()
        for at, row in enumerate(self.variables):
            row.share.call(row.name.text().strip(), at)

    def _read(self, draft):
        return experiment_draft.read_experiment_draft(draft)

    def _shows(self, reading) -> None:
        """What the reading proposes, says and draws. It writes in the fields of the ranges alone, and in none of a range a
        person typed."""
        self._reading, draft = reading, self._draft
        ranges = reading.filled.ranges
        self._showing = True
        try:
            for key, row in self.ranges.items():
                row.setVisible(key in ranges)
                if key in ranges and key not in draft.typed:
                    row.show_ends(ranges[key])
                    row.take_typed()
                elif key in ranges and not any(end is not None for end in row.held()):
                    row.show_ends(ranges[key])               # a range typed before its drives went, and came back
                    row.take_typed()
        finally:
            self._showing = False
        for key in ("amp", "offset"):
            self.ranges[key].set_unit(reading.unit)
        interval = draft.interval
        self.frames_note.setText(FRAMES_WORDS.format(f"{1 / interval:,.6g}") if interval and interval > 0 else "")
        phase, force = (ranges.get(key) for key in ("phase", "offset"))
        self.ranges["phase"].comes_to.setText(ANY_PHASE if phase == list(FULL_CIRCLE) else "")
        self.ranges["offset"].comes_to.setText(NO_FORCE if force == [0, 0] else "")
        constant = experiment_draft.constant_words(reading.unit)
        self.ranges["offset"].call(constant[:1].upper() + constant[1:])
        self._say_the_fold(ranges)
        self._show_the_sets(reading)
        self._say(self._lines_of(reading))
        self._dress()

    def _say_the_fold(self, ranges: dict) -> None:
        """What stands under "Rarely changed", counted and in one line."""
        said = []
        for key in RARELY:
            if key in ranges:
                row = self.ranges[key]
                ends = [field.text().strip() or "blank" for field in (row.lo, row.hi)]
                come = row.comes_to.text().removesuffix(" phase") or (
                    ends[0] if ends[0] == ends[1] else " to ".join(ends) + f" {row.unit.text()}".rstrip())
                said.append(f"{row.label.text()}: {come}.")
        shares = [f"{row.name.text().strip() or 'it'} in {_how_often(row.share.share.value_or_none())}"
                  for row in self.variables]
        said.append(f"Recorded: {', '.join(shares)}.")
        count = len(said) + len(shares)                      # a row a range, a row a variable, and the description
        self.fold.say(FOLD_WORDS.format(count=f"{count} settings"), _may_wrap(" ".join(said)))

    def _show_the_sets(self, reading) -> None:
        """The sets a training might draw, in words and as bars of one measure, and those it is checked on."""
        drawn, variables = reading.drawn, len(self._draft.variables)
        most = (max((sum(held.length for held in one.recordings) for one in drawn), default=1.0),
                max((len(one.recordings) for one in drawn), default=1))
        for row, one in zip(self.drawn, drawn):
            row.words.setText(_may_wrap(experiment_draft.drawn_words(one, reading.unit, variables)))
            row.bars.show_set(((held.length, held.condition is not None) for held in one.recordings), most)
        for at, row in enumerate(self.drawn):
            row.setVisible(at < len(drawn))
        self.key.setVisible(bool(drawn))
        self.none_drawn.setVisible(not drawn)
        self.again_button.setEnabled(bool(drawn))
        for row, (name, one) in zip(self.checked, reading.checked):
            called, words = experiment_draft.checked_words(name, one)
            row.name.setText(called)
            row.words.setText(_may_wrap(words))
        self.checked_box.setVisible(bool(reading.checked))

    # ── what is said ──
    def _places(self) -> dict:
        """Where each thing that can be wrong stands: the row and the field, None for a row with no one field, by the part
        and the row an error names."""
        found = {("name", None): (self.name_row, self.name_edit), ("interval", None): (self.interval_row, self.interval_edit)}
        for at, row in enumerate(self.variables):
            found.update({("variable", at): (row, row.name), ("expr", at): (row, row.expr), ("scale", at): (row, row.scale),
                          ("noise", at): (row, row.noise), ("keep", at): (row.share, row.share.share)})
        for part in ("count", "length"):
            found[part, "spontaneous"] = (self.spontaneous, getattr(self.spontaneous, part))
        found["usual", None] = (self.spontaneous, None)
        for at, row in enumerate(self.drives):
            found.update({(part, at): (row, getattr(row, part)) for part in ("entry", "freq", "amp", "count", "length")})
        for key, row in self.ranges.items():
            found[key, None] = (row, None if key == "entries" else row.wrong()[0])
        return found

    def _place(self, line) -> tuple:
        return self._places().get((line.part, line.row), (None, None))

    def _first_of(self, row, line) -> "QWidget | None":
        """Where the keyboard goes for an error about no one field."""
        return row.stops()[0] if row is not None and row.stops() else self.recorded.add_button if line.part == "variables" \
            else None

    def _lines_of(self, reading) -> tuple:
        """What is said before a save of ``reading``: its errors, with those of the fields that hold no number; what a person
        should know, the numbers typed in another unit first; then the rest."""
        errors = [line for line in reading.lines if line.kind == "err"]
        return (*self._not_numbers(reading.lines), *errors, *self._typed_elsewhere(),
                *(line for line in reading.lines if line.kind != "err"))

    def _typed_elsewhere(self) -> list:
        """That a number stands as it was typed while another unit stood beside it: an amplitude of the usual set, once another
        drive is chosen, a variable's noise, once it is shown in another unit or in none, and each end of a range a person
        typed, once the usual set is of another drive. Until it is typed again."""
        said = []
        for amplitude, was, drive, unit in (row.typed_elsewhere() for row in self.drives):
            if amplitude and drive and _another(was, unit):
                said.append(AMPLITUDE_TYPED_IN.format(amplitude, was, drive, unit))
        for noise, was, name, unit in (row.typed_elsewhere() for row in self.variables):
            if noise and None not in (was, unit) and (_another(was, unit) or bool(was) != bool(unit)):
                said.append(NOISE_TYPED_IN.format(noise, name or THE_VARIABLE, _in_unit(was), name or THE_VARIABLE,
                                                  _in_unit(unit)))
        for key in ("amp", "offset"):
            row = self.ranges[key]
            if key not in self._draft.typed or row.isHidden() or None in row.held():
                continue
            ((lo, lo_was), (hi, hi_was)), unit = row.typed_elsewhere()
            label = row.label.text()[:1].lower() + row.label.text()[1:]
            elsewhere = [_another(lo_was, unit), _another(hi_was, unit)]
            if all(elsewhere) and not _another(lo_was, hi_was):
                if any(row.held()):                                      # zero is zero in any unit
                    said.append(RANGE_TYPED_IN.format(label, lo, hi, lo_was, unit))
                continue
            said += [END_TYPED_IN.format(which, label, end, was, unit) for which, end, was, value, moved in
                     zip(("lower", "upper"), (lo, hi), (lo_was, hi_was), row.held(), elsewhere) if moved and value]
        return [Line("warn", sentence) for sentence in said]

    def _not_numbers(self, lines) -> list:
        """An error for each field whose text is no number and of which ``lines`` say nothing is wrong: the draft holds a
        blank for it, which is no error everywhere."""
        said = {(line.part, line.row) for line in lines if line.kind == "err"}
        found = [(place, field) for place, (_row, field) in self._places().items()
                 if place not in said and isinstance(field, _NumberField) and place[0] not in self.ranges]
        return [Line("err", f"{field.accessibleName()} is no number: {field.text().strip()}", field="experiment", row=row,
                     part=part)
                for (part, row), field in found if field.text().strip() and field.value_or_none() is None]

    def _comma_at(self, row, field) -> "QWidget | None":
        """The field of an error's row that holds a comma typed for a point; None for none."""
        fields = row.wrong() if isinstance(row, RangeRow) else (field,)
        return next((one for one in fields if comma_in(one)), None)

    def _told_by_its_comma(self, line):
        """``line``, or, for an error about a number typed with a comma, that a point is wanted."""
        row, field = self._place(line) if line.kind == "err" else (None, None)
        typed = self._comma_at(row, field) if row is not None else None
        if typed is None:
            return line
        return Line("err", f"{typed.accessibleName()} is typed as {typed.text().strip()}. {comma_in(typed)}", field="experiment",
                    row=line.row, part=line.part)

    def _only_blank(self, row, field) -> bool:
        """Whether what is wrong is only that something is not typed yet, of a name no one gave or a row just added: said
        before the save, and under its row once a save was pressed."""
        if self._asked:
            return False
        if field is self.name_edit:
            return not field.text().strip()
        return getattr(row, "began", None) is not None and not row.is_typed()

    def _mark(self, lines) -> None:
        """Each error of ``lines`` under the row it is about, and none anywhere else."""
        said, places = {}, self._places()
        for line in lines:
            row, field = places.get((line.part, line.row), (None, None))
            if line.kind == "err" and row is not None and row not in said and not self._only_blank(row, field):
                wrong = row.wrong() if isinstance(row, RangeRow) else [field] if field is not None else []
                said[row] = (line.sentence, wrong)
        for row in dict.fromkeys(row for row, _field in places.values()):
            sentence, wrong = said.get(row, ("", ()))
            row.say(sentence, *wrong)
        folded = {self.about_row, *(row.share for row in self.variables), *(self.ranges[key] for key in RARELY)}
        self.fold.set_wrong(any(row in folded for row in said))

    def _dress(self) -> None:
        """What is open and what is closed, as the page stands."""
        reading, on = self._reading, not self.is_closed()
        for row in (self.name_row, self.interval_row, self.about_row, self.spontaneous, *self.ranges.values(),
                    *(row.share for row in self.variables)):
            row.setEnabled(on)
        for table in (self.recorded, self.usual):
            table.open_for(on)
        self.save_button.setEnabled(on)
        self.used_box.setVisible(not on)
        if on:
            return
        held = self._draft.opened.experiment
        words = family_words(held.family, held.frame_interval, several=len(self._draft.of.drives) > 1)
        sets = f" Its sets: {words}." if self._draft.not_held else ""
        self.used_line.set_sentence(_may_wrap(reading.stays + sets))
        self.copy_button.setVisible(reading.can_copy)
        self.used_box.fit()

    def _way(self) -> list:
        """Down the left column, down the right, then the foot."""
        folded = [stop for row in (*(self.ranges[key] for key in RARELY), *(row.share for row in self.variables))
                  for stop in ([row.share] if hasattr(row, "share") else row.stops())]
        opened = [stop for key, row in self.ranges.items() if key not in RARELY for stop in row.stops()]
        return [self.copy_button, self.shown_box, self.new_button, self.name_edit, self.interval_edit,
                *(self.recorded.stops() if self.recorded is not None else ()),
                *((self.usual.add_button, *self.spontaneous.stops(), *self.usual.stops()[1:]) if self.usual is not None else ()),
                *opened, self.fold.button, *folded, self.about_edit, self.again_button, self.scroller, self.back_button,
                self.save_button]

    # ── what a press does ──
    def _again_pressed(self) -> None:
        """"Draw again": three other sets from the same ranges."""
        self._draft.seed += 1
        self.read_now()

    def _new_pressed(self) -> None:
        """"New experiment", of the model shown."""
        if lets_go(self, self.unsaved(), LEAVE_AND_BEGIN):
            try:
                self.begin(self._draft.model)
            except (OSError, ValueError) as error:           # a refusal is a ValueError too: the model is gone, say
                log.warning("No new experiment of %s could be begun.", self._draft.model, exc_info=error)
                self._say_foot("err", CANNOT_BEGIN.format(error.message if isinstance(error, Refusal) else CANNOT_READ_MODEL))
                return
            self.first_focus().setFocus(Qt.TabFocusReason)

    def _other_experiment(self, _at: int) -> None:
        """Another of the model's experiments in place of the one shown; asked first where something was typed. One that
        cannot be opened is said at the foot, and the page stays as it was."""
        name, original = self.shown_box.currentText(), self._draft.original
        if name == original and not self.unsaved() and experiment_draft.same_one(self._draft):
            return
        if lets_go(self, self.unsaved(), LEAVE_AND_OPEN.format(name)):
            try:
                self.load(self._draft.model, name)
                return
            except (OSError, ValueError) as error:           # a refusal is a ValueError too
                self._say_foot("err", self.cannot_open(name, error))
        self.shown_box.setCurrentIndex(self.shown_box.findText(original) if original else -1)

    def _copy_pressed(self) -> None:
        """"Save a copy…": its name is asked for, and every field opens under it."""
        draft = self._draft

        def trouble(name: str) -> "str | None":
            return experiment_draft.copy_trouble(draft, name) or None

        name = ask_text(self, COPY_TITLE, COPY_SENTENCE.format(draft.original), "Its name", "Open the copy", check=trouble,
                        room=(trouble("-"),))
        if name:
            draft.copied = True
            self.name_edit.setText(name)
            self.read_now()
            self.name_edit.setFocus(Qt.TabFocusReason)

    # ── the save ──
    def _use_read_again(self) -> None:
        """The model as its files hold it now, and what holds the experiment opened, read again. Where the model gives its
        drives or its scales otherwise, the tables are made again for it; and where that is another unit for a number typed
        here, the save is refused, saying which."""
        draft, now = self._draft, experiment_draft.of_model(self._draft.model)
        changed = experiment_draft.units_changed(draft, now)
        draft.of = now
        if not self._is_of(now):
            self._make_the_tables_again(now)
        if draft.original is not None:
            draft.used = tuple(used.records_of_experiment(draft.model, draft.opened.experiment))
            draft.copied |= bool(draft.used) and not experiment_draft.same_one(draft)
        if changed:
            self.read_now()
            raise Refusal(changed, field="experiment")

    def _make_the_tables_again(self, of) -> None:
        """The tables for the model ``of``, whose drives or scales are given otherwise than they were made for, with what
        was typed in them standing letter for letter."""
        variables, alone, driven = self.variables, self.spontaneous, self.drives
        ticks = self.ranges.get("entries")
        self._showing = True
        try:
            self._build_tables(of, self._not_the_models(self._draft, of))
            self.spontaneous.take_over(alone)
            self.recorded.take_over(variables)
            self.usual.take_over(driven)
            if ticks is not None and "entries" in self.ranges:
                self.ranges["entries"].show_ends(ticks.held())
        finally:
            self._showing = False

    def _show_what_stops_it(self) -> None:
        self._asked = True
        self._say(self._lines_of(self._reading))
        super()._show_what_stops_it()

    def _write(self, draft) -> str:
        self._wrote = experiment_draft.has_changed(draft) or not experiment_draft.same_one(draft)
        return experiment_draft.save_experiment_draft(draft)

    def _go_on_with(self, draft, name: str) -> None:
        """The experiment just saved, as its file holds it now: a second save changes it. The page stays where it was, and
        shows the sets it showed."""
        at, fresh = self.scroller.verticalScrollBar().value(), experiment_draft.open_experiment(draft.model, name)
        fresh.seed = draft.seed
        self._open(fresh)
        self.scroller.verticalScrollBar().setValue(at)
        self._say_foot("fine", SAVED.format(name) if self._wrote else NOTHING_CHANGED)
        if self._wrote and self._on_saved:
            self._on_saved(draft.model, name)
