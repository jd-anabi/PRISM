"""Step 1, Model and options: the model, the experiment its posterior is trained for and what is read from each
recording, applied at once as what every later step is made for.

The step holds a draft and never a configuration: a configuration cannot be built before a bounds file, which declares
the parameters inferred, and the Prior step chooses that. Applying reads the fields through the page's one table of
rules, which the line under each field reads as it is typed; asks before it lets go of the records the session holds;
and replaces the session with one that holds the new draft. Every row picks what the step holds, so a choice that
differs from it reads "Changed, not applied" under its field, and in the rail.

The models listed are the typed ones, those a training on sets of recordings trains first (``set_models``), read when the
page is built, at its readings and when a model of one's own is saved or deleted; a line under the list says when it
holds one model alone. One with no experiment that can be used says so under the experiment, where it offers to make
one, and cannot be applied. The experiment for training is one of the files at the top of the model's folder of
experiments, read with the model and at the page's readings, opening on the one named ``development``, where there is
one, else on the first, when nothing is remembered; the family it draws from and the variables it records are said under
it in one line. "Open" and "New…" beside it ask the window for the page an experiment is typed on
(``experiment_wanted``), which shows the one it saved here (``choose_experiment``), nothing applied. With no model in the
list the two ways to give PRISM one stand in the form's place (``model_wanted``). What each recording is read by, the
statistic sets and the learned part, opens at the hybrid (the generic numbers whole and the learned part, with the
numbers between variables for an experiment that records several) at every launch and is never remembered. Its usual
value follows the experiment shown, and so do sets nobody chose; a choice, by an edit, a plan or a chain of loads,
stands, but for the numbers between variables, which an experiment of one variable leaves out, the row saying so, until
one of several brings them back. A choice that reads nothing is refused under the learned part, as the trainer refuses
it. The model and the experiment are put back as they were last applied, as choices; nothing else is read from the
settings file, and nothing is written but by applying.

A chain of loads, as Home's "Continue with these" starts one, applies its model and its options asking nothing
(``apply_quietly``), a model the list holds alone; one it does not hold applies nothing, and the chain says why
(``cannot_take``). The rows of the new design stand only while a model of the new design is shown.

Plans stand under "Experiment for training", since a plan belongs to a model: the list of the model's plans, read again
each time it opens and at the page's readings; what the plan shown holds, or why it cannot be used; and the three
presses. Choosing in the list changes nothing. "Fill the forms from this plan" fills every step's form, asking first
when it would replace a value a person typed or that was put back; with "No plan" shown it returns them to the usual
values. "Save as a plan…" writes the settings that differ from their usual values. The plan in use is the screen's, so
it outlives the session applying replaces; a model chosen on the form leaves no plan in use and the values as they
stand. Nothing of the folder is read while a run is live, and the choice in the list is never remembered: every launch
opens on "No plan".

"The rough report…", under the experiment, opens a page of its own (``rough_page``) in the place of the form: what the
recordings of the experiment shown would tell of each parameter, before any training. It stands on the form as it is
shown, applied or not, so it opens only once the form's rules hold, and changes nothing that is applied. Opening it
reads files and records alone; its button starts its run, as a check's.
"""
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSizePolicy,
                               QVBoxLayout, QWidget)

from core import cli, config, experiments, registry
from core import plans as engine_plans
from core.artifacts import default_store
from core.artifacts.provenance import sha256_file
from core.Helpers import file_manager
from core.Helpers.experiment_draft import longest_time_scale
from core.refusals import Refusal
from core.SBI import check_sets, frame_steps, set_models, statistic_sets

from ... import chain, check_lineage, design, fields, plans, settings, style, texts
from ...file_chooser import choose_file
from ...remembered import (EXPERIMENT_KEY, LAST_USED_AT_KEY, LAST_USED_KEY, SETS_BOUNDS_KEY, SETS_MODEL_KEY,
                           experiment_names)
from ...outdated import UNITS_BLOCKS
from ...reported import reported
from ...run.controller import controller
from ...run.model import RunSpec
from ...session import HYBRID, USUAL_EXPERIMENT, ConfigDraft, opens_on, usual_sets
from ...step_facts import (NO_MODEL_BLOCKS, NOT_HELD, RECORDS_TEXT, UNLISTED_MODEL_BLOCKS, Fact, SelectionRow,
                           family_words, held_value, model_facts, model_in_use, sets_words, units_words,
                           variables_words)
from ...widgets import labeled_inputs
from ...widgets.artifact_picker import LIST_MOST
from ...widgets.ask import ask, ask_text
from ...widgets.choice import Choice
from ...widgets.form import TickedField, _may_wrap
from ...widgets.labeled_inputs import FloatField, IntField
from ...widgets.marker import painted_icon
from ...widgets.message_row import MessageRow
from ...widgets.rule_table import Column, RuleTable, TextCell
from ...widgets.ruled import SectionHead
from ...widgets.ways_in import WaysIn
from .check_forms import check_spec
from .help_text import HELP
from .prior_tab import bounds_folder_of, configuration_on
from .report_page import cells_holding, cells_read
from .rough_page import RoughOffered, RoughPage
from .step_page import StepPage, opening_model

TITLE = "Model and options"
SENTENCE = "Chooses the model, the experiment its posterior is trained for, and what is read from each recording."
APPLY = "Apply model and options"
NOTHING_YET = "Choose the model and the experiment, then apply them."
GO_TO_PRIOR = "Go to Prior"
UNIT_SOURCES = (("From the model's units file", "file"), ("Typed here", "typed"))
#: The third choice of the units row, offered while what step 1 holds names a units file other than the model's, as a
#: Resume of a training kept with one does: that file, by its name.
OWN_UNITS_ITEM = "From the file {}"
OWN_UNITS = "own"
OWN_UNITS_FROM = "{} from the file {}"
#: Under the units row: a units file of any folder, chosen in the system's file chooser, which opens at the units folder
#: of the model shown and becomes the row's third choice.
CHOOSE_UNITS_WORDS = "Choose a units file…"
CHOOSE_UNITS_TITLE = "Choose a units file"
UNITS_FILTER = "Units file (*.json *.txt);;All files (*)"
UNREADABLE_UNITS_TEXT = "The units file {} cannot be read: {}"
#: Under the units row, for a file the engine's reader finds no units in: a bounds file or a cell file, most often.
NO_UNITS_TEXT = "The file {} holds no units: a units file lists them under \"# Units\"."
#: Beside the main button while a units file chosen in the chooser is refused on its row: no start was made.
UNITS_FILE_BLOCKS = "the units file chosen cannot be used"
TYPED_TEXT = "Typed units cannot continue a simulation set made with the model's units file, even when they match it."
KEPT = "kept from last time"
UNITS_FROM = "{}, from {}"
UNITS_UNREAD = "This model's units cannot be read: {}"
#: Units held from a units file that gave no words, as a line under the row names them.
THE_UNITS_FILE = "the model's units file"
TYPED_HERE = "typed here"
#: Where units in use come from that the model's file no longer gives.
FILE_AS_IT_WAS = "the model's file as it was"
#: Under the list of models, when it holds one alone.
ONLY_MODEL_TEXT = "The only model listed."
#: Said, and beside the main button (``NO_MODEL_BLOCKS``, which nothing on the page lifts), while the list holds no
#: model: with none in PRISM, and with none that has a parameter to infer; and the same under "In use". The two ways to
#: give PRISM one stand in the form's place, under the heading.
NO_MODEL_TEXT = "Needs a model: type one, or import one."
NONE_TO_TRAIN_TEXT = "Needs a model with a parameter to infer: type one, or import one."
NO_MODEL_YET = "PRISM holds no model."
NONE_TO_TRAIN_YET = "No model here has a parameter to infer, which a training needs."
NO_MODEL_HEADING = "Start with a model"
#: Said, and beside the main button, while the model shown is not among the models listed.
NOT_LISTED_TEXT = "{} is not among the models listed: choose one of them."
#: Why the step cannot take a model a press names, which the form never shows: in words a sentence of the press
#: carries, the model by its name.
NOT_LISTED_WORDS = "the model {} is not among the models"
NO_PARAMETERS_WORDS = "the model {} has no free parameters to infer, so parameter inference cannot use it"
#: The rough report: the button under the experiment that opens its page, the link above the page that goes back, where
#: its runs stand, and what the report the page shows was made from, or why one is not shown.
ROUGH_WORDS = "The rough report…"
BACK_WORDS = "Back to the model and options"
ROUGH_PLACE = ("inference", "model")
ROUGH_FROM_TEXT = "The rough report of '{}' on the bounds file {}, made on {}."
ROUGH_CHANGED_TEXT = ("The one of {} was read from an experiment, a bounds file or units that have changed since, so "
                      "it is not shown.")
ROUGH_NOW_TEXT = "The experiment is now '{}'. Look at what this page offers, then press again."
#: The experiment for training: its family under it, then the variables it records (``RECORDS_TEXT``), or why it cannot
#: be used. The line says of no family that it passed: the page holds no record of a check of it.
FAMILY_TEXT = "Its family: {}."
#: Under the experiment PRISM writes a model that has none, while it stands as it was written, for a model with a drive.
FIRST_WRITTEN_TEXT = ("PRISM wrote it, for a start, and its recordings are all spontaneous: to train on recordings driven by "
                      "{}, type an experiment of your own.")
NO_EXPERIMENT_TEXT = "This model's folder of experiments holds no experiment file at its top."
EXPERIMENT_OPEN, EXPERIMENT_NEW, EXPERIMENT_FIRST = "Open", "New…", "New experiment"
#: Beside the main button for a model with no experiment that can be used, and why the step cannot take it, in words a
#: sentence of the press carries.
NO_EXPERIMENT_BLOCKS = "this model has no experiment to train for"
NO_EXPERIMENT_WORDS = "the model {} has no experiment that can be used"
EXPERIMENT_TROUBLE_TEXT = "The experiment {} cannot be read: {}"
#: The same of one that reads, and records or drives what the model has not, or drives it in several units.
EXPERIMENT_UNFIT_TEXT = "The experiment {} cannot be used. {}"
#: The fault of the experiment shown, of a model none of whose experiments can be used.
NONE_USABLE_TEXT = "No experiment of {} can be used. {}"
#: The statistic sets: each part's tick and the words beside it, the list of the generic numbers' groups, and the line
#: under the row, which says the default: for an experiment of one variable, and for one of several.
GENERIC_WORDS = "The generic numbers"
GROUPS_WORDS = "groups"
ALL_GROUPS = "all"
GENERIC_TEXT = "{} numbers computed the same way for any model, in groups."
BETWEEN_WORDS = "The numbers between variables"
BETWEEN_TEXT = "{} numbers read off each pair of variables, for an experiment that records several."
LEARNED_WORDS = "The learned part"
LEARNED_TEXT = "Reads each recording's trace and spectrogram."
FEATURES_WORDS = "The hand-made features"
FEATURES_TEXT = "{} numbers."
HYBRID_TEXT = "The default is the hybrid: the generic numbers and the learned part."
HYBRID_OF_SEVERAL_TEXT = ("The default is the hybrid: the generic numbers, the numbers between variables and the "
                          "learned part.")
#: Under the row, of a choice that named the numbers between variables, for an experiment that has none.
BETWEEN_LEFT_OUT_TEXT = "The numbers between variables are not read: this experiment records one variable."
#: A choice that reads nothing, in the trainer's own words.
NOTHING_TO_READ_TEXT = "A choice with nothing to read: neither the learned part nor any statistic set's numbers."
#: The words for the learned part read or not, as a plan's sentence says them.
LEARNED_ON_WORDS = "the learned part read"
LEARNED_OFF_WORDS = "the learned part not read"
NO_SETS_WORDS = "no statistic set"
#: What "Before you start" says of what applying does, and of the model's own units. A Resume or a Continue trains on
#: with its record's own statistic sets, whatever this step holds.
APPLYING_TEXT = ("Applying runs nothing. Steps 2 to 6 then use this model, the experiment {} and these statistic sets; "
                 "a Resume or a Continue keeps the statistic sets its own record holds.")
UNITS_FINE_TEXT = "The model's units file gives {}."
#: The words beside the main button while a field breaks a rule of the page.
SETTING_BLOCKS = "a setting cannot be used"
QUESTION = "Start a new session?"
QUESTION_TEXT = ("Applying releases what this session holds: {}. A different model, experiment or units makes them "
                 "invalid. Each stays in Records and can be loaded again.")
KEEP = "Keep this session"
APPLY_ANSWER = "Apply and start a new session"
#: The rows the page's rules read, in the order a press reads them, and the field a refusal of one is under where the
#: two differ: a choice that reads nothing is the learned part's, as the trainer refuses it.
RULED = ("experiment", "sets", "units")
FIELD_OF = {"sets": "learned"}

# ── plans ──
PLAN_LABEL = "Plan"
NO_PLAN_ITEM = "No plan"
LAST_USED_TEXT = "Last used: {}, {}"
LAST_USED_UNDATED_TEXT = "Last used: {}"
LAST_USED_GONE_TEXT = "Last used: {} (the file is no longer there)"
ONE_SETTING = "1 setting"
SETTINGS = "{} settings"
ONE_STEP = "1 step"
STEPS = "{} steps"
HOLDS_TEXT = "{} in {}"
SHOW_HOLDS = "Show what it holds"
HOLDS_COLUMNS = ("Step", "Setting", "In the plan", "Usual")
IN_USE_TEXT = "In use: {}."
#: Under the list while it shows another plan than the plan in use: choosing in the list fills nothing, and applying the
#: step does not fill it either, so the plan shown is not "Changed, not applied".
NOT_FILLED_TEXT = "Not filled yet. In use: {}."
PLAN_FILLED_WORDS = "plan {}, filled {}"
SOURCE_FILLED_WORDS = "settings from {} {}, filled {}"
#: The two, for a source that keeps no moment of its fill.
PLAN_WORDS = "plan {}"
SOURCE_WORDS = "settings from {} {}"
NO_PLAN_WORDS = "no plan"
FILL_WORDS = "Fill the forms from this plan"
USUAL_WORDS = "Return the forms to the usual values"
SAVE_WORDS = "Save as a plan…"
OPEN_WORDS = "Open the plans folder"
#: Beside the fill button while the plan shown cannot be used: the table's own sentence for a plan to correct.
FILL_BLOCKED_TEXT = fields.CONTROL["plan"]
#: Beside the fill button while the plan in use is no longer in the folder: the list fell back to "No plan", and the
#: button returns the forms to their usual values, as it does with "No plan" chosen.
FILL_GONE_TEXT = "The plan in use is no longer in the plans folder."
NOTHING_TO_SAVE_TEXT = "Every setting is at its usual value, so there is nothing to save."
FILL_TITLE = "Fill the forms from plan {}?"
FILL_ONE_TEXT = ("Filling from plan {} sets every setting a plan can hold: 1 from the plan, the rest to their usual "
                 "values.")
FILL_TEXT = ("Filling from plan {} sets every setting a plan can hold: {} from the plan, the rest to their usual "
             "values.")
KEEP_WHAT_IS_THERE = "Keep what is there"
FILL_ANSWER = "Fill the forms"
USUAL_TITLE = "Return the forms to the usual values?"
USUAL_TEXT = "This sets every setting a plan can hold to its usual value."
USUAL_ANSWER = "Return to the usual values"
SAVE_TITLE = "Save as a plan"
SAVE_TEXT = ("Only the settings that differ from their usual values are written. A setting left out follows the usual "
             "value.")
SAVE_LABEL = "Plan name"
SAVE_ANSWER = "Save"
WRITTEN_ITEM = "{} ({}): {}"
TYPED_BOUNDS_TEXT = "The bounds were typed by hand, so this plan names no bounds file."
OTHER_BOUNDS_TEXT = ("The bounds list holds another model's files, not those of the model shown, so this plan names no "
                     "bounds file.")
NOT_APPLIED_SAVED_TEXT = "Saved as the forms show them, though not applied: {}."
REPLACE_TITLE = "Replace plan {}?"
REPLACE_TEXT = "{} was last changed on {}. The earlier file cannot be brought back."
KEEP_PLAN = "Keep the existing plan"
REPLACE_ANSWER = "Replace it"
SAVED_TEXT = "Saved as plan {}."
CANNOT_SAVE_TEXT = "This plan cannot be saved: {}"
NOT_WRITTEN_TEXT = "This plan cannot be saved: {} could not be written ({})."
BLANK_TEXT = "{} is blank."
OK_TEXT = "OK"
MORE_TEXT = "And {} more."
#: How many of a plan's problems are shown under the list, and how much of each: a file of notes gives one a line, each
#: echoing its line whole, and a page that grew with them would push every setting out of reach. One more is said
#: whole in the line that would count it.
PROBLEMS_SHOWN = 8
PROBLEM_MOST = 300


def needs_an_experiment() -> str:
    """The first model a training could be made of, where none of them has an experiment that can be used, for Home to
    say; "" where one has, and with no such model."""
    typed = set_models.typed_models()
    return typed[0][0] if typed and all(why for _name, why in typed) else ""


class _ModelChoice(Choice):
    """The list of models: each shown by its name on screen, spoken of by its engine name. ``addItems``,
    ``currentText`` and ``setCurrentText`` take and give engine names, as every list of models in the window does."""

    def addItems(self, names) -> None:
        for name in names:
            self.addItem(chain.model_label(name), name)

    def currentText(self) -> str:
        name = self.currentData()
        return name if isinstance(name, str) else super().currentText()

    def setCurrentText(self, name) -> None:
        found = self.findData(name)
        if found >= 0:
            self.setCurrentIndex(found)


def _choice(items, *, most: "int | None" = None) -> Choice:
    choice = Choice(most=most)
    for words, value in items:
        choice.addItem(words, value)
    return choice


def _listed(words) -> str:
    """Words as a sentence lists them: "a", "a and b", "a, b and c"."""
    words = list(words)
    return " and ".join(words) if len(words) < 3 else f"{', '.join(words[:-1])} and {words[-1]}"


def _one_plan(one, other) -> bool:
    """Whether two names are the one plan: the same, or the same without regard to case, as Windows keeps one file for
    both; None is "No plan"."""
    return one == other or (one is not None and other is not None and one.casefold() == other.casefold())


def _listed_as(names, name) -> "str | None":
    """The name in ``names`` the plan ``name`` stands under: its own where it is listed, else the first listed in
    another case, as Windows keeps one file for both; None for "No plan" and for a plan not listed. A file system that
    keeps case may list both spellings, and the plan is then its own."""
    if name is None:
        return None
    if name in names:
        return name
    return next((listed for listed in names if listed.casefold() == name.casefold()), None)


def _counted(count: int, one: str, many: str) -> str:
    return one if count == 1 else many.format(count)


def _cannot_use(units) -> str:
    """Why the units a units file gave cannot be used, in the units library's own words; "" when they can."""
    try:
        cli.units_to_factors(tuple(units))
    except Refusal as refused:
        return refused.message
    except Exception as error:                       # noqa: BLE001 -- a units library's own error on a word
        return str(error) or type(error).__name__    # an error with no words of its own still refuses
    return ""


def _unreadable_units(name: str, error: Exception) -> str:
    """Why the units file ``name`` cannot be read, in a sentence: a refusal's own, which names the file and the place in
    it, and any other error's after the page's opening."""
    return error.message if isinstance(error, Refusal) else UNREADABLE_UNITS_TEXT.format(name, error)


def _file_trouble(label: str, name: str, units) -> str:
    """Why the units file ``name``, its units as the engine's reader gave them, cannot be used, as the units row,
    labelled ``label``, says it: a file with none in it in words of its own, any other cause in the units library's;
    "" when they can be used."""
    if not units:
        return NO_UNITS_TEXT.format(name)
    why = _cannot_use(units)
    return f"{OWN_UNITS_FROM.format(label, name)} cannot be used: {why}" if why else ""


class _PlanChoice(Choice):
    """The list of a model's plans, "No plan" first: as wide as its longest name up to the cap of a list of names, and
    read again, by ``before_opening``, each time it opens."""

    def __init__(self) -> None:
        super().__init__(most=LIST_MOST)
        self.before_opening = None

    def showPopup(self):
        if callable(self.before_opening):
            self.before_opening()
        super().showPopup()


class _UnitsField:
    """The units as a plan holds them, over the units row: the words typed here as one text, or None for the model's
    units file."""

    key = "units"

    def __init__(self, page) -> None:
        self._page, self._row = page, page.form.rows["units"]

    @property
    def kept(self) -> bool:
        return self._row.kept

    @kept.setter
    def kept(self, on: bool) -> None:
        self._row.kept = on

    def value(self):
        """The words typed; a units file other than the model's by the words it was read with, as a plan holds units;
        None for the model's file."""
        page = self._page
        if page.units_choice.currentData() == OWN_UNITS:
            return " ".join(page._file_units.get(str(page._own_units), ()))
        return " ".join(page.units_text.text().split()) if page._typed() else None

    def set_value(self, value) -> None:
        """The model's units file for None, else the words typed."""
        choice = self._page.units_choice
        if value is None:
            choice.setCurrentIndex(choice.findData("file"))
            return
        choice.setCurrentIndex(choice.findData("typed"))
        self._page.units_text.setText(str(value))

    def usual(self):
        return None

    def label_text(self) -> str:
        return self._row.label_text()

    def set_origin(self, text: str) -> None:
        self._row.set_origin(text)

    def in_error(self) -> bool:
        return self._row.in_error()

    def words_of(self, value) -> str:
        return THE_UNITS_FILE if value is None else units_words(str(value).split())


class _SetsChoice(QWidget):
    """What each recording is read by, one under another, each with its sentence under it: the generic numbers, whole or
    by a group of theirs; the numbers between variables; the learned part; the hand-made features. ``sets`` and
    ``learned`` read it, ``set_sets`` sets it, ``text`` names it, and ``changed`` says each change; the list of groups
    can be chosen in only while the generic numbers are ticked, and the numbers between variables ticked only while the
    experiment records several (``set_several``). A choice of groups the list does not hold, a plan's, stands as one
    more item while it is chosen. One under another, it keeps the step inside the window's least width."""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        generic = statistic_sets.GENERIC
        self._several = False                # whether the experiment records several variables: the box follows it, and
                                             # reads as disabled on any form that is
        self.generic_box = QCheckBox(GENERIC_WORDS)
        self.groups = Choice(most=LIST_MOST)
        self.groups.addItem(ALL_GROUPS, None)
        for group in generic.groups:
            self.groups.addItem(group.replace("_", " "), (group,))
        self.between_box = QCheckBox(BETWEEN_WORDS)
        self.between_box.setEnabled(False)
        self.learned_box = QCheckBox(LEARNED_WORDS)
        self.features_box = QCheckBox(FEATURES_WORDS)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(design.scaled(design.GAP["field_message"]))
        groups = QWidget()
        line = QHBoxLayout(groups)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(design.scaled(design.SIZE["row_gap"]))
        self.groups_label = QLabel(GROUPS_WORDS)
        self.groups_label.setBuddy(self.groups)
        line.addWidget(self.groups_label)
        line.addWidget(self.groups)
        line.addStretch(1)
        for box, beside, said in (
                (self.generic_box, groups, GENERIC_TEXT.format(len(generic.names))),
                (self.between_box, None, BETWEEN_TEXT.format(len(statistic_sets.SETS["between"].names))),
                (self.learned_box, None, LEARNED_TEXT),
                (self.features_box, None, FEATURES_TEXT.format(len(statistic_sets.FEATURES.names)))):
            column.addWidget(box)
            small = style.set_class(QLabel(said), cls="small")
            small.setTextFormat(Qt.PlainText)
            small.setWordWrap(True)
            column.addWidget(small)
            if beside is not None:
                column.addWidget(beside)
        self.set_sets(HYBRID, True)
        for box in (self.generic_box, self.between_box, self.learned_box, self.features_box):
            box.toggled.connect(self._heard)
        self.groups.currentIndexChanged.connect(self._heard)

    def _heard(self, *_args) -> None:
        self.groups.setEnabled(self.generic_box.isChecked())
        self.changed.emit()

    def sets(self) -> tuple:
        """The statistic sets ticked, in the order the row lists them, the generic numbers first, each with the groups
        chosen from it (None for the whole set; the numbers between variables are read whole): the one order the row
        holds, which a plan's sets in another order are read in too."""
        chosen = []
        if self.generic_box.isChecked():
            only = self.groups.currentData()
            chosen.append(("generic", tuple(only) if only else None))
        if self.between_box.isChecked():
            chosen.append(("between", None))
        if self.features_box.isChecked():
            chosen.append(("features", None))
        return tuple(chosen)

    def learned(self) -> bool:
        return self.learned_box.isChecked()

    def value_or_none(self) -> tuple:
        """What the row reads: the sets and whether the learned part is read."""
        return self.sets(), self.learned()

    def set_sets(self, sets, learned: "bool | None" = None) -> None:
        """Tick the sets of ``sets`` (each a name and its groups or numbers, None for the whole set), and the learned
        part as ``learned`` says (None leaves it); a part of the generic numbers the list does not hold stands as one
        more item, the last. The numbers between variables are ticked only for an experiment of several."""
        held = dict(sets or ())
        self.generic_box.setChecked("generic" in held)
        self.between_box.setChecked(self._several and "between" in held)
        self.features_box.setChecked("features" in held)
        only = held.get("generic")
        only = tuple(only) if only else None
        at = self._group_at(only)
        if at < 0:
            while self.groups.count() > len(statistic_sets.GENERIC.groups) + 1:
                self.groups.removeItem(self.groups.count() - 1)
            self.groups.addItem(", ".join(part.replace("_", " ") for part in only), only)
            at = self.groups.count() - 1
        self.groups.setCurrentIndex(at)
        if learned is not None:
            self.learned_box.setChecked(bool(learned))
        self.groups.setEnabled(self.generic_box.isChecked())

    def set_several(self, on: bool) -> None:
        """Whether the experiment records several variables: the numbers between them can then be ticked; for one they
        are unticked and greyed."""
        self._several = bool(on)
        self.between_box.setEnabled(self._several)
        if not self._several:
            self.between_box.setChecked(False)

    def _group_at(self, only) -> int:
        """Where the list of groups holds the choice ``only`` (None for every group), -1 where it holds none: compared
        by value, as the toolkit's own search compares a tuple by its identity."""
        return next((at for at in range(self.groups.count()) if self.groups.itemData(at) == only), -1)

    def reads_nothing(self) -> bool:
        return not self.learned() and not self.sets()

    def text(self) -> str:
        """The choice as a sentence names it."""
        return sets_words(self.sets(), self.learned())

    def stops(self) -> list:
        """The controls the Tab key stops at, in the order they are read."""
        return [self.generic_box, self.groups, self.between_box, self.learned_box, self.features_box]


#: How sure each origin a plan's code says of one part of the statistic sets is, as the row's one origin shows the two:
#: a part changed from its source first, then one from it, then one put back, then the usual.
def _origin_rank(text: str) -> int:
    return 3 if text.startswith("changed") else 2 if text.startswith("from ") else 1 if text == KEPT else 0


class _SetsField:
    """One part of the statistic sets as a plan holds it, over the row of the statistic sets: ``sets``, the sets as a
    plan writes them (``core.plans.sets_text``), whose usual value follows the experiment, or ``learned``, whether the
    learned part is read. The row shows one origin for the two, the surer of theirs."""

    def __init__(self, page, key: str) -> None:
        self.key, self._page = key, page
        self._row = page.form.rows["sets"]

    @property
    def kept(self) -> bool:
        return self._row.kept

    @kept.setter
    def kept(self, on: bool) -> None:
        self._row.kept = on

    def value(self):
        widget = self._page.sets_choice
        return engine_plans.sets_text(widget.sets()) if self.key == "sets" else widget.learned()

    def set_value(self, value) -> None:
        if self.key == "sets":
            self._page.put_sets(engine_plans.read_sets(str(value)) if isinstance(value, str) else tuple(value or ()))
        else:
            self._page.put_learned(bool(value))

    def usual(self):
        return engine_plans.sets_text(self._page.usual_sets_of()) if self.key == "sets" else True

    def usual_beside(self, held):
        """The usual value beside the settings ``held`` of the step, by their names: the sets' is that of the experiment
        held there, and where none is, that of the experiment the model's list opens on."""
        if self.key != "sets":
            return self.usual()
        return engine_plans.sets_text(self._page.usual_sets_of(held.get("experiment")
                                                              or self._page.form.rows["experiment"].usual()))

    def label_text(self) -> str:
        return self._row.label_text()

    def set_origin(self, text: str) -> None:
        origins = self._page._sets_origins
        origins[self.key] = text
        self._row.set_origin(max(origins.values(), key=_origin_rank))

    def in_error(self) -> bool:
        return self._row.in_error()

    def words_of(self, value) -> str:
        if self.key == "learned":
            return LEARNED_ON_WORDS if value else LEARNED_OFF_WORDS
        try:
            read = engine_plans.read_sets(str(value))
        except Refusal:
            return str(value)
        return sets_words(read, False) if read else NO_SETS_WORDS


@dataclass(frozen=True)
class _Moved:
    """The form as it stood when it left a model that went from the list, by itself: that ``model`` and the ``experiment``
    shown of it, the ``draft`` held, the rows that differed from it already (``changed``), and what each row ``shows``
    since, by its key."""
    model: str
    experiment: "str | None"
    draft: object
    changed: frozenset
    shows: dict = field(default_factory=dict)


class ConfigPanel(StepPage):
    """Step 1: a model and its options, held as a draft once applied. ``model_combo`` lists the models;
    ``experiment_choice`` the model's experiments; ``sets_choice`` what each recording is read by; ``units_choice`` and
    ``units_text`` the units. ``plan_choice`` lists the model's plans, with ``fill_button``, ``save_button`` and
    ``open_button`` under it. ``rough_button`` opens ``rough_page`` in the place of the form (``rough_open``), under
    ``back``."""

    #: The row a refusal stands under where its field is not the row's own key.
    ROW_OF = {"learned": "sets"}
    #: Whether the rough report's page stands in the place of the form.
    rough_open = False

    def __init__(self, screen, parent=None):
        super().__init__(screen, TITLE, SENTENCE, step="model", parent=parent)
        self._units_read: dict = {}
        self._file_units: dict = {}          # each units file other than the model's a draft held, by path: its words
        self._own_units = None               # the units file other than the model's the units row offers, by its path
        self._seeded = ""                    # what the box of typed units was last filled with from a units file
        self._shown_plan = None              # the plan the list shows, as it was last read, or why it cannot be used
        self._listed_for = None              # the model whose folder the list of plans was last read for
        self._folder_there = False           # whether that folder stood there at that reading
        self._hint = ""                      # the plan last used with the model shown, beside the list
        self._gone = None                    # the plan the list showed until its file went, "No plan" shown since
        self._unlisted = False               # the list was set back to "No plan" by a change of model, not by a choice
        self._moved = None                   # the form as it left a model that is gone (``_Moved``), until it is back
        self._trainable, self._untrained = self._models_now()
        self._experiments: dict = {}         # the experiments of the model shown, by name: (the experiment, or None,
                                             # and why it cannot be read)
        self._longest = None                 # the model's longest time scale, in seconds, as its ranges were read last
        self._variables = 1                  # how many variables the experiment shown last and read records, which the
                                             # statistic sets' usual value follows
        self._sets_chosen = False            # whether the statistic sets were chosen, and so follow no experiment
        self._sets_held = usual_sets(self._variables)        # the statistic sets as they were last put or edited, which
                                             # an edit of the learned part alone leaves
        self._between_left_out = False       # whether an experiment of one variable left the numbers between variables
                                             # out of what was named: the row says so, until one of several brings
                                             # them back
        self._sets_origins = {"sets": "", "learned": ""}
        self._rough_moved = False            # whether the last reading moved a choice on the rough report's page
        self._rough_shown = None             # what that page shows of its record
        self._rough_asked = False            # whether its button was the one pressed last, for a refusal of its run
        self.model_combo = _ModelChoice()
        self.model_combo.addItems(self._listed())
        self.model_combo.currentIndexChanged.connect(self._model_chosen)
        self.experiment_choice = Choice(most=LIST_MOST)
        self.experiment_choice.currentIndexChanged.connect(self._experiment_chosen)
        self.sets_choice = _SetsChoice()
        # Capped as a list of names a person gives is: its third choice names a units file.
        self.units_choice = _choice(UNIT_SOURCES, most=LIST_MOST)
        self.units_text = QLineEdit()
        self.units_text.setPlaceholderText("e.g. kHz ms nm pN")
        form = self.form
        form.add("model", self.model_combo, usual=next(iter(self._listed()), None),
                 help_text=HELP["model"])
        self.models_line = form.add_sentence("", under="model")
        experiment = form.add("experiment", self.experiment_choice, usual=USUAL_EXPERIMENT, help_text=HELP["experiment"])
        self.family_line = form.add_sentence("", under="experiment")
        self.open_experiment_button, self.new_experiment_button = QPushButton(EXPERIMENT_OPEN), QPushButton(EXPERIMENT_NEW)
        self.open_experiment_button.setAccessibleName("Open this experiment")
        self.open_experiment_button.clicked.connect(lambda _checked=False: self._want_experiment(self._experiment_shown()))
        self.new_experiment_button.clicked.connect(lambda _checked=False: self._want_experiment(""))
        for button in (self.open_experiment_button, self.new_experiment_button):
            experiment.add_beside(button)
        self.rough_button = QPushButton(ROUGH_WORDS)
        self.rough_button.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)            # as wide as its words
        self.rough_button.clicked.connect(self._rough_wanted)
        experiment.add_under(self.rough_button)
        self._build_the_plans_block()
        form.add("sets", self.sets_choice, usual=(usual_sets(self._variables), True), folded=True,
                 help_text=HELP["sets"])
        self.between_line = form.add_sentence("", under="sets")
        self.between_line.setVisible(False)
        self.default_line = form.add_sentence(HYBRID_TEXT, under="sets")
        self.sets_choice.changed.connect(self._sets_edited)
        units = form.add("units", self.units_choice, usual="file", folded=True, help_text=HELP["units"])
        self.units_line = form.add_sentence("", under="units")
        units.add_under(self.units_text)
        units.hear(self.units_text)
        self.typed_note = form.add_sentence(TYPED_TEXT, under="units")
        self.choose_units_button = QPushButton(CHOOSE_UNITS_WORDS)
        self.choose_units_button.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)     # as wide as its words
        self.choose_units_button.clicked.connect(self._choose_units_file)
        units.add_under(self.choose_units_button)
        self.units_choice.currentIndexChanged.connect(self._units_chosen)
        self.back = style.set_class(QPushButton(BACK_WORDS, self), cls="link")
        self.back.setCursor(Qt.PointingHandCursor)
        self.back.clicked.connect(lambda: self.show_rough(False))
        self.rough_page = RoughPage(bounds_folder_of(opening_model()), self)
        self.rough_page.pressed.connect(self._rough_pressed)
        self.rough_page.bounds_changed.connect(self._rough_bounds_changed)
        self.rough_page.joined.connect(self._a_stop_joined)
        self.ways_in = WaysIn()
        self.ways_in.asked.connect(self._want_a_model)
        self.none_block = QWidget(self)
        lines = QVBoxLayout(self.none_block)
        lines.setContentsMargins(0, 0, 0, 0)
        lines.setSpacing(design.scaled(design.GAP["block"]))
        lines.addWidget(SectionHead(NO_MODEL_HEADING))
        lines.addWidget(self.ways_in)
        at = self._body.indexOf(self.in_use) + 1
        self._body.insertWidget(at, self.back, 0, Qt.AlignLeft)
        self._body.insertWidget(at + 1, self.rough_page)
        self._body.insertWidget(at + 2, self.none_block)
        self.back.setVisible(False)
        self.rough_page.setVisible(False)
        self._units_field = _UnitsField(self)
        self._fields = {"sets": _SetsField(self, "sets"), "learned": _SetsField(self, "learned")}
        self._say_the_models()
        self.restore_settings(settings.settings())
        self._units_chosen()
        self.refresh_local_gates()

    @property
    def reads_the_disk(self) -> bool:
        """Whether a plan is in use, whose file the page reads, or the rough report's page is open, which reads files and
        records: the line of when it read, and "Check again", stand only then."""
        return self.rough_open or getattr(getattr(self._screen, "plan_source", None), "kind", None) == "plan"

    # ── what the step holds ──
    def _draft(self):
        """The draft the step holds, or None; None too on a page with no screen."""
        return getattr(getattr(self._screen, "session", None), "draft", None)

    @staticmethod
    def _models_now() -> tuple:
        """The models a training can be made of, by name; and, of every other typed model, why none can, by its name: one
        reading of their experiments."""
        typed = tuple(set_models.typed_models())
        return tuple(name for name, why in typed if not why), {name: why for name, why in typed if why}

    def _listed(self) -> tuple:
        """The models the list holds: those a training can be made of, then the other typed ones."""
        return (*self._trainable, *self._untrained)

    def _shown_trainable(self) -> bool:
        """Whether the model shown is one the new design trains, whose rows of the new design stand."""
        return self.model_combo.currentText() in self._trainable

    def _experiment_shown(self) -> "str | None":
        """The experiment the list shows, by name; None while it shows none."""
        name = self.experiment_choice.currentData()
        return name if isinstance(name, str) and name else None

    def _typed(self) -> bool:
        return self.units_choice.currentData() == "typed"

    def _units_override(self):
        """What the draft's units are: None for the model's units file, the path of the other units file the row offers,
        else the words typed here."""
        if self.units_choice.currentData() == OWN_UNITS:
            return self._own_units
        return tuple(self.units_text.text().split()) if self._typed() else None

    def _offer_own_units(self, path: "str | None") -> None:
        """The units row's third choice, the units file ``path`` other than the model's, offered by its name; None takes
        the choice away, and the model's file is chosen if it was the one chosen. The row's signals are held while the
        list changes, then the choice heard."""
        choice = self.units_choice
        at = choice.findData(OWN_UNITS)
        if path == self._own_units and (at >= 0) == (path is not None):
            return
        was = choice.currentData()
        choice.blockSignals(True)
        try:
            if at >= 0:
                choice.removeItem(at)
            if path is not None:
                choice.addItem(OWN_UNITS_ITEM.format(Path(path).name), OWN_UNITS)
                choice.setItemData(choice.count() - 1, str(path), Qt.ToolTipRole)
            self._own_units = path
            if was == OWN_UNITS:
                choice.setCurrentIndex(choice.findData(OWN_UNITS if path is not None else "file"))
        finally:
            choice.blockSignals(False)
        self._units_chosen()

    def _units_of(self, model) -> tuple:
        """The model's units file as the units line says it, read once each time the model is chosen, never as the page
        is drawn: its words, its path from the resources folder, and why it could not be read."""
        if model not in self._units_read:
            try:
                path = cli.resolve_units_file(model)
                tokens = file_manager.parse_units_file(path)
                where = Path(path).resolve().relative_to(Path(config.RESOURCES_ROOT).resolve()).as_posix()
                self._units_read[model] = (units_words(tokens), where,
                                           "" if tokens else NO_UNITS_TEXT.format(Path(path).name))
            except Refusal as refused:
                self._units_read[model] = ("", "", refused.message)
            except Exception as error:               # noqa: BLE001 -- a model's units file is the model's own trouble
                self._units_read[model] = ("", "", f"{type(error).__name__}: {error}")
        return self._units_read[model]

    def _read_the_units(self, model: str) -> None:
        """The units file of the model shown, read again, for one written since: its line, and the box of typed units while
        they come from that file."""
        was = self._units_read.pop(model, None)
        if not model or self._units_of(model) == was:
            return
        self._say_the_units_file()
        if not self._typed():
            self.units_text.blockSignals(True)
            try:
                self._seeded = self._units_of(model)[0]
                self.units_text.setText(self._seeded)
            finally:
                self.units_text.blockSignals(False)

    def _units_said(self, override, model) -> str:
        """Units held as a sentence names them, and where they come from: "kHz ms nm pN, from the model's file"; a units
        file other than the model's, by its name."""
        if override is None:
            words = self._units_of(model)[0]
            return UNITS_FROM.format(words, "the model's file") if words else ""
        if isinstance(override, (tuple, list)):
            return (UNITS_FROM.format(units_words(override), FILE_AS_IT_WAS) if self._own_units_changed() else
                    f"{units_words(override)}, {TYPED_HERE}")
        if isinstance(override, (str, Path)) and str(override) in self._file_units:
            return UNITS_FROM.format(units_words(self._file_units[str(override)]), f"the file {Path(override).name}")
        return ""

    def _held_units(self, draft):
        """The units a draft holds as the form compares them: a units file other than the model's by its path, which the
        row's third choice names; the words the model's own file held, once it holds others that what is in use was not made
        in; else as held."""
        held = held_value(draft, "units_override")
        if held is None and self._own_units_changed():
            return tuple(self._screen.session.cfg.units_dict)
        return str(held) if isinstance(held, Path) else held

    def _own_units_changed(self) -> bool:
        """Whether the units of the model's file have changed since the step was applied, as the screen last read them, so
        that applying it again takes them."""
        told = getattr(self._screen, "outdated", dict)()
        return getattr(told.get("model"), "blocks", "") == UNITS_BLOCKS

    def _unusable(self, model) -> tuple:
        """Why the form cannot apply ``model``, and the words beside the main button, or two empty strings when it can:
        no model listed, a model the list does not hold, or one with no experiment that can be used."""
        if not isinstance(model, str) or not model:
            return NO_MODEL_TEXT if not registry.user_model_names() else NONE_TO_TRAIN_TEXT, NO_MODEL_BLOCKS
        if model in self._untrained:
            return self._why_untrained(model), NO_EXPERIMENT_BLOCKS
        if model not in self._trainable:
            return NOT_LISTED_TEXT.format(chain.model_label(model)), UNLISTED_MODEL_BLOCKS
        return "", ""

    def _why_untrained(self, model: str) -> str:
        """Why no training can be set up for ``model``, none of whose experiments can be used: the fault of the one shown,
        while the list shows its; else as the models were read."""
        if model == self.model_combo.currentText() and self._experiment_shown() is not None:
            trouble = self._experiment_trouble()
            if trouble:
                return NONE_USABLE_TEXT.format(chain.model_label(model), trouble)
        return self._untrained[model]

    def cannot_take(self, model) -> str:
        """Why ``apply_quietly`` would apply nothing for ``model`` before the model stands on the form, in words a
        press's sentence carries: a model the new design does not train; "" else, where what the step reads says why
        itself."""
        label = chain.model_label(model)
        if isinstance(model, str) and model in self._trainable:
            return ""
        if isinstance(model, str) and model in self._untrained:
            return NO_EXPERIMENT_WORDS.format(label)
        if isinstance(model, str) and registry.is_user_model(model) and not set_models.is_typed(model):
            return NO_PARAMETERS_WORDS.format(label)
        return NOT_LISTED_WORDS.format(label)

    # ── the models ──
    def list_models(self) -> None:
        """The typed models, read again: the selection stands while it is listed, and else the first is chosen and heard as
        a change of model, until the one let go of is listed again (``_relist``). A model shown that has an experiment now,
        or has none any more, has its rows told so."""
        was, model = self._shown_trainable(), self.model_combo.currentText()
        self._trainable, self._untrained = self._models_now()
        self.form.rows["model"].set_usual(next(iter(self._listed()), None))
        self._relist()
        if model and model == self.model_combo.currentText() and was != self._shown_trainable():
            self._on_model_changed(model)

    def _relist(self) -> None:
        """The list of models as the models read last make it, changed only when it differs; reads no more than a change of
        model does. The model shown gone from it, the form moves to another by itself; and once that model is listed again,
        with nothing applied and nothing chosen meanwhile, back to it and the experiment it showed."""
        names = self._listed()
        combo = self.model_combo
        listed = tuple(combo.itemData(at) for at in range(combo.count()))
        if listed == names:
            return
        current, moved = combo.currentText(), self._moved if self._stands_as_it_moved() else None
        stood = moved or _Moved(current, self._experiment_shown(), self._draft(),
                                frozenset(row.key for row in self.selection_rows() if row.changed()))
        wanted = moved.model if moved is not None and moved.model in names else current
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItems(names)
            if wanted in names:
                combo.setCurrentText(wanted)
        finally:
            combo.blockSignals(False)
        self._say_the_models()
        if combo.currentText() == current:
            return
        self._moved = None
        self._on_model_changed(combo.currentText())
        if combo.currentText() == stood.model:
            at = self.experiment_choice.findData(stood.experiment)
            if at >= 0:
                self.experiment_choice.setCurrentIndex(at)
        elif stood.model:
            self._moved = replace(stood, shows={row.key: row.chosen() for row in self.selection_rows()})
        self.redraw()

    def _stands_as_it_moved(self) -> bool:
        """Whether the form moved to another model by itself and nothing was applied, or chosen on it, since."""
        return (self._moved is not None and self._moved.draft is self._draft()
                and all(row.chosen() == self._moved.shows.get(row.key) for row in self.selection_rows()))

    def moved_by_itself(self, selection) -> bool:
        """A row that differs from what the step holds because the form left a model that is gone, and stands as that left
        it."""
        moved = self._moved
        return (moved is not None and moved.draft is self._draft() and selection.key not in moved.changed
                and selection.key in moved.shows and selection.chosen() == moved.shows[selection.key])

    def _say_the_models(self) -> None:
        """The line under the list of models: that it is the only one, when the list holds one alone; and with none in the
        list, the two ways to give PRISM a model in the place of the form, which has nothing to choose from, and of the
        rough report's page, which reads the form."""
        none = not self._listed()
        if none and self.rough_open:
            self.show_rough(False)
        moved = none == self.none_block.isHidden()
        self.none_block.setVisible(none)
        self.form.setVisible(not none and not self.rough_open)
        if moved:
            self._a_stop_joined()
        self.models_line.set_text(ONLY_MODEL_TEXT if len(self._listed()) == 1 else "")
        self.models_line.setVisible(len(self._listed()) == 1)      # an empty line would keep its room under the list

    # ── the experiments ──
    def _read_experiments(self, model, units: tuple = ()) -> None:
        """The experiments at the top of the model's folder of experiments, each read whole and held to the model, listed
        again: the one shown stands while it is listed, else the one the list opens on (``opens_on``), the row's usual one;
        with them the model's longest time scale, in the ``units`` of its file where they were just read. The line of
        its family and the statistic sets follow."""
        names = experiment_names(config.experiments_folder(model)) if model else ()
        compiled, read = getattr(registry.get(model), "compiled", None) if names else None, {}
        ranged = set_models.scales_ranged(set_models.bounds_files(model)) if names else None
        self._longest = longest_time_scale(model, units) if names else None
        for name in names:
            try:
                held = experiments.read_experiment(config.experiments_folder(model) / f"{name}.json")
                why = set_models.cannot_use(held, model, compiled, ranged) if compiled is not None else ""
                read[name] = (None, EXPERIMENT_UNFIT_TEXT.format(name, why)) if why else (held, "")
            except Refusal as refused:
                read[name] = (None, EXPERIMENT_TROUBLE_TEXT.format(name, refused.message))
            except Exception as error:               # noqa: BLE001 -- a file that cannot be read is said, not raised
                read[name] = (None, EXPERIMENT_TROUBLE_TEXT.format(name, f"{type(error).__name__}: {error}"))
        self._experiments = read
        first = opens_on(names)
        self.form.rows["experiment"].set_usual(first)
        choice, shown = self.experiment_choice, self._experiment_shown()
        listed = tuple(choice.itemData(at) for at in range(choice.count()))
        if listed != names:
            choice.blockSignals(True)
            try:
                choice.clear()
                for name in names:
                    choice.addItem(name, name)
                choice.setCurrentIndex(choice.findData(shown if shown in names else first) if names else -1)
            finally:
                choice.blockSignals(False)
            if self._experiment_shown() != shown:
                self.form.rows["experiment"].kept = False
        for part in (choice, self.open_experiment_button, self.rough_button):
            part.setVisible(bool(names) and self.form.rows["experiment"].is_shown())
        self.new_experiment_button.setText(EXPERIMENT_NEW if names else EXPERIMENT_FIRST)
        self._say_the_family()
        self._follow_the_experiment()

    def _experiment_trouble(self) -> str:
        """Why the experiment shown cannot be used, "" when it can."""
        name = self._experiment_shown()
        if name is None:
            return NO_EXPERIMENT_TEXT
        return self._experiments.get(name, (None, EXPERIMENT_TROUBLE_TEXT.format(name, "")))[1]

    def _say_the_family(self) -> None:
        """The line under the experiment: the family it draws from, and the variables it records by their names in its
        file; and of the one PRISM wrote itself, that it did, where the model has a drive that is in none of its
        recordings. Reads nothing."""
        read, _trouble = self._experiments.get(self._experiment_shown(), (None, ""))
        model = self.model_combo.currentText()
        self.family_line.set_text("" if read is None else " ".join(
            (FAMILY_TEXT.format(family_words(read.family, read.frame_interval,
                                             several=set_models.has_several_drives(model))),
             RECORDS_TEXT.format(variables_words(channel.name for channel in read.channels)),
             *self._written_by_prism(read, model))))

    @staticmethod
    def _written_by_prism(read, model: str) -> tuple:
        """What is said of ``read``, an experiment of ``model``, where it is the one PRISM writes a model first, as it was
        written, and the model has a drive."""
        driven, compiled = tuple(set_models.drives_of(model) or ()), getattr(registry.get(model), "compiled", None)
        if not driven or experiments.experiment_text(read) != experiments.experiment_text(
                experiments.default_experiment(model, compiled.var_names[0])):
            return ()
        return (FIRST_WRITTEN_TEXT.format(_listed(driven)),)

    def _want_a_model(self, way: str) -> None:
        """One of the two ways to give PRISM a model: the window's own, as Home's."""
        self._screen.model_wanted.emit(way)

    def _want_experiment(self, name: "str | None") -> None:
        """"Open" and "New…": the page the experiment shown, or a new one for "", is typed on, which the window leads to."""
        model = self.model_combo.currentText()
        if model and name is not None:
            self._screen.experiment_wanted.emit(model, name)

    def choose_experiment(self, model: str, name: str) -> None:
        """Show the experiment ``name`` of ``model``, which was just saved, as a person's choice; nothing is applied, and
        nothing for another model than the one shown."""
        if model != self.model_combo.currentText():
            return
        self.list_models()
        self._read_experiments(model)
        at = self.experiment_choice.findData(name)
        if at >= 0:
            self.experiment_choice.setCurrentIndex(at)
        self._edited()

    def _experiment_chosen(self, _index: int = 0) -> None:
        self._say_the_family()
        self._follow_the_experiment()

    # ── the statistic sets an experiment is read by ──
    def _variables_of(self, name) -> "int | None":
        """How many variables the experiment ``name`` records, as it was last read; None for one not read."""
        read, _trouble = self._experiments.get(name, (None, ""))
        return None if read is None else len(read.channels)

    def usual_sets_of(self, experiment: "str | None" = None) -> tuple:
        """The usual statistic sets of ``experiment``, by its name; of the experiment the row follows for None, and for
        one not read."""
        return usual_sets(self._variables_of(experiment) or self._variables)

    def _follow_the_experiment(self) -> None:
        """The statistic sets as the experiment shown has them: the numbers between variables can be ticked for one of
        several variables alone, and the row's usual value is that experiment's. Sets nobody chose stand at it; a choice
        stands as it was made, though it be another experiment's usual, but for the numbers between variables, which an
        experiment of one leaves out, the row saying so, and one of several brings back. An experiment that cannot be
        read leaves the row as it stands. The row's own signals are held: whoever changed the experiment, or read it
        again, draws the page."""
        count = self._variables_of(self._experiment_shown())
        if count is None or count == self._variables:
            return
        choice, named = self.sets_choice, self.sets_choice.sets()
        left_out = count == 1 and self._sets_chosen and any(name == "between" for name, _only in named)
        if self._between_left_out:
            named = (*named, ("between", None))
        self._variables = count
        choice.blockSignals(True)
        try:
            choice.set_several(count > 1)
            choice.set_sets(named if self._sets_chosen else usual_sets(count))
        finally:
            choice.blockSignals(False)
        self._sets_held = choice.sets()
        self.form.rows["sets"].set_usual((usual_sets(count), True))
        self.default_line.set_text(HYBRID_OF_SEVERAL_TEXT if count > 1 else HYBRID_TEXT)
        self._say_left_out(left_out)

    def _say_left_out(self, left_out: bool) -> None:
        """Under the statistic sets, whether the numbers between variables a choice named were left out of it."""
        self._between_left_out = left_out
        self.between_line.set_text(BETWEEN_LEFT_OUT_TEXT if left_out else "")
        self.between_line.setVisible(left_out)

    def _hold_the_choice(self) -> None:
        """The statistic sets the row shows, as an edit, a plan or a chain of loads left them: a choice where they are
        not the usual ones of the experiment shown, and else none, so that they follow the experiment."""
        self._sets_held = self.sets_choice.sets()
        self._sets_chosen = self._sets_held != usual_sets(self._variables)

    def _sets_edited(self) -> None:
        """An edit of the row: the statistic sets it changed are the choice from now on, and one of the learned part
        alone chooses none. What was left out of an earlier choice is said no longer, and does not come back."""
        if self.sets_choice.sets() != self._sets_held:
            self._hold_the_choice()
        self._say_left_out(False)

    def put_sets(self, sets: tuple) -> None:
        """Show the statistic sets ``sets``, as a plan or a chain of loads gives them, each a name and what is chosen of
        it: the numbers between variables among them are left out for an experiment of one variable, and the row says
        so. They are a choice where they are not the usual ones of the experiment shown."""
        self.sets_choice.set_sets(sets)
        self._hold_the_choice()
        self._say_left_out(self._variables == 1 and any(name == "between" for name, _only in sets))

    def put_learned(self, on: bool) -> None:
        """Show the learned part read or not, as a plan or a chain of loads gives it: what the row says of the sets it
        was given beside it stands."""
        left_out = self._between_left_out
        self.sets_choice.learned_box.setChecked(on)
        self._say_left_out(left_out)

    # ── the rules ──
    def problems(self) -> dict:
        """Every rule of the page the form breaks now, by row key in the order a press reads them: the line under the
        field, and what the press says. The experiment and the statistic sets are read only while a model of the new
        design is shown; typed units only while they are typed, and a units file of its own, as its units were read,
        while it is chosen."""
        rows, found = self.form.rows, {}

        def label(key) -> str:
            return rows[key].label_text()

        model = self.model_combo.currentText()
        if self._shown_trainable() or model in self._untrained:
            trouble = self._why_untrained(model) if model in self._untrained else self._experiment_trouble()
            if trouble:
                found["experiment"] = (trouble, trouble)
        if self._shown_trainable():
            if self.sets_choice.reads_nothing():
                found["sets"] = (NOTHING_TO_READ_TEXT, NOTHING_TO_READ_TEXT)
        if self._typed():
            typed = self._units_override()
            if not typed:
                found["units"] = (f"{label('units')} typed here are blank.",
                                  f"{label('units')} typed here are blank: type at least one unit, or use the model's "
                                  "units file.")
            else:
                try:
                    cli.units_to_factors(typed)
                except Refusal as refused:
                    found["units"] = (f"{label('units')} typed here cannot be used: {refused.message}",) * 2
                except Exception as error:           # noqa: BLE001 -- what a units library raises on a word it
                                                     # cannot read
                    found["units"] = (f"{label('units')} typed here cannot be used: {error}",) * 2
        elif self.units_choice.currentData() == OWN_UNITS and self._own_units is not None:
            # A units file of its own, whatever model it is applied with, is held to the rule of units typed here.
            why = _file_trouble(label("units"), Path(self._own_units).name,
                                self._file_units.get(str(self._own_units), ()))
            if why:
                found["units"] = (why,) * 2
        return {key: found[key] for key in RULED if key in found}

    def _read(self) -> dict:
        """What a draft is made of, read through the rules: the first rule broken is refused, under its field, and
        nothing changes."""
        for key, (_line, said) in self.problems().items():
            raise Refusal(said, field=FIELD_OF.get(key, key))
        return {"units": self._units_override(), "experiment": self._experiment_shown() or "",
                "sets": self.sets_choice.sets(), "learned": self.sets_choice.learned()}

    # ── what a page answers ──
    def main_words(self) -> str:
        return APPLY

    def nothing_to_apply(self) -> bool:
        """A draft is held and every choice shows what it holds."""
        return self._draft() is not None and not any(row.changed() for row in self.selection_rows())

    def selection_rows(self) -> tuple:
        """Every row of the step: each picks what the step holds."""
        draft = self._draft()

        def held(name):
            return lambda: held_value(draft, name)

        def sets_held():
            held_sets, held_learned = held_value(draft, "sets"), held_value(draft, "learned")
            if held_sets is NOT_HELD or held_learned is NOT_HELD:
                return NOT_HELD
            return held_sets, held_learned

        model = getattr(draft, "model", None)
        return (SelectionRow("model", held("model"), self.model_combo.currentText, chain.model_label),
                SelectionRow("experiment", held("experiment"), self._experiment_shown, str),
                SelectionRow("sets", sets_held, self.sets_choice.value_or_none, lambda value: sets_words(*value)),
                SelectionRow("units", lambda: self._held_units(draft), self._units_override,
                             lambda value: self._units_said(value, model) or THE_UNITS_FILE))

    def plan_fields(self) -> dict:
        """The settings a plan holds, of the rows that stand: the experiment and the statistic sets only while a model
        of the new design is shown."""
        if not self._shown_trainable():
            return {"units": self._units_field}
        return {"experiment": self.form.rows["experiment"], **self._fields, "units": self._units_field}

    def plan_read(self, applied: bool) -> dict:
        """What a run reads of this step: the draft applied, or the form as a draft would read it."""
        if not applied:
            return {key: field.value() for key, field in self.plan_fields().items()}
        draft = self._draft()
        if draft is None:
            return {}
        read = {"experiment": getattr(draft, "experiment", ""), "sets": engine_plans.sets_text(getattr(draft, "sets", ()) or ()),
                "learned": getattr(draft, "learned", True) is True}
        units = getattr(draft, "units_override", None)
        if isinstance(units, (str, Path)) and str(units) in self._file_units:
            units = self._file_units[str(units)]             # another units file, as a plan holds units
        read["units"] = " ".join(str(unit) for unit in units) if isinstance(units, (tuple, list)) else None
        return read

    def facts_from_form(self) -> tuple:
        """Each rule broken, under its field and as a fact; where a value put back came from; why the model shown cannot
        be applied, when it cannot; what applying does, and a frame of the experiment that is a coarse step for the model;
        and the units of the model's own file."""
        found = self.problems()
        for key, row in self.form.rows.items():
            if row.widget is None or key == "plan":
                continue
            row.set_line("err" if key in found else "", found[key][0] if key in found else "")
            row.set_origin(KEPT if row.kept else "")
        self._draw_the_plans_block()
        model = self.model_combo.currentText()
        (reason, blocks), said = self._unusable(model), []
        experiment = self._experiment_shown()
        if not reason and self._shown_trainable() and experiment is not None:
            said.append(Fact("info", APPLYING_TEXT.format(experiment)))
            read, _trouble = self._experiments.get(experiment, (None, ""))
            known = read is not None and self._longest
            coarse = frame_steps.coarse_step(read.frame_interval, self._longest) if known else ""
            if coarse:
                said.append(Fact("warn", coarse))
        words, _where, trouble = self._units_read.get(model, ("", "", ""))
        if not reason and self.units_choice.currentData() == "file" and words and not trouble:
            said.append(Fact("fine", UNITS_FINE_TEXT.format(_listed(words.split()))))
        if not self._listed():               # nothing else of the page is worth saying before there is one to choose
            return (Fact("lock", reason, blocks),)
        return model_facts(usable_reason=reason, usable_blocks=blocks,
                           field_facts=(*(Fact("err", line, SETTING_BLOCKS) for line, _said in found.values()
                                          if line != reason), *said),
                           plan_lines=self.plan_lines())

    def in_use_words(self) -> tuple:
        """What the step holds. The draft names its units only when they are not the model's own file."""
        draft = self._draft()
        if draft is None:
            return "", (NOTHING_YET if self._listed() else NO_MODEL_YET if not registry.user_model_names() else
                        NONE_TO_TRAIN_YET)
        override = getattr(draft, "units_override", None)
        units = "" if override is None else self._units_said(override, getattr(draft, "model", None))
        return model_in_use(draft, units)

    def main_pressed(self) -> None:
        self._rough_asked = False
        self._build_config()

    def refresh_local_gates(self) -> None:
        """What the step holds and what follows from it, and the way on to the next step once a model is applied. The
        units row offers a units file other than the model's while it is the row's choice, the step's own or one chosen
        since, which no reading puts out of its place; else the one the step holds, if it holds one."""
        if self.units_choice.currentData() != OWN_UNITS:
            held_units = held_value(self._draft(), "units_override")
            self._offer_own_units(str(held_units) if isinstance(held_units, (str, Path)) and str(held_units) in
                                  self._file_units else None)
        super().refresh_local_gates()
        held = self._draft() is not None
        self.set_next(GO_TO_PRIOR if held else "", "prior" if held else None)

    # ── the rough report ──
    def _rough_wanted(self) -> None:
        """"The rough report…": its page opens on the form as it is shown, once the form's rules hold; the first broken
        is refused on the form, which stays."""
        try:
            self._read()
        except Refusal as refused:
            self._refusal(refused)
            return
        self.show_rough(True)

    def show_rough(self, on: bool) -> None:
        """The rough report's page in the place of the form, read and the keyboard on its way back; or the form again,
        the keyboard on the button that opened it."""
        was, self.rough_open = self.rough_open, on
        if on and not controller().is_live():
            self._rough_moved = self._read_rough()
        self.form.setVisible(not on and bool(self._listed()))
        self.back.setVisible(on)
        self.rough_page.setVisible(on)
        if self._keys_ordered:
            self.order_the_keys()
        self.redraw()
        if self.isVisible() and on != was:
            target = self.back if on else self.rough_button
            if target.isVisible():
                target.setFocus(Qt.OtherFocusReason)

    def _read_rough(self) -> bool:
        """What the rough report's page offers and shows, read from files and records alone, for the form as it is shown:
        the model's bounds files, the variables of the experiment, the cells the box chosen takes, and the latest rough
        report of the two files as they are now. True when a choice on the page was put back, or could not be kept,
        which the page says. While a rule of the form is broken the page says it and shows nothing."""
        page, model = self.rough_page, self.model_combo.currentText()
        try:
            draft = self._draft_of(model, self._read())
        except Refusal as refused:
            page.view.clear()
            self._rough_shown = None
            page.say(refused.message)
            return False
        remembered_file = settings.settings()
        page.list_bounds(bounds_folder_of(model), settings.get_str(remembered_file, SETS_BOUNDS_KEY, "")
                         if settings.get_str(remembered_file, SETS_MODEL_KEY, "") == model else "")
        path, experiment = page.bounds_path(), self._experiments[draft.experiment][0]
        made, trouble = (None, "") if path is None else configuration_on(draft, bounds_path=path, hw=config.cpu_device())
        cells = {} if made is None else cells_read(made)
        moved = page.offer(RoughOffered(draft.experiment, tuple(channel.name for channel in experiment.channels),
                                        None if made is None else cells_holding(made, cells), trouble))
        self._show_latest_rough(made, experiment, path, cells)
        return moved

    def _show_latest_rough(self, made, experiment, path, cells) -> None:
        """On the page, the newest rough report of ``experiment`` on the bounds file at ``path`` whose files are as they
        were read, with the word of a newer one whose files have changed, and beside a point that the file of its cell
        has, ``cells`` what each holds now; nothing with no configuration ``made``."""
        view = self.rough_page.view
        if made is None:
            view.clear()
            self._rough_shown = None
            return
        told = check_lineage.told_rough(
            check_lineage.read_records(default_store(), ("diagnostic",)), model=made.model,
            experiment=(experiment.name, check_sets.digest(experiment)), bounds=(path, sha256_file(path)),
            units=tuple(made.units_dict) if isinstance(made.units_dict, (list, tuple)) else None)
        current = told.current
        stale = "" if told.stale is None else check_lineage.stale_text(told, ROUGH_CHANGED_TEXT)
        made_from = "" if current is None else ROUGH_FROM_TEXT.format(
            experiment.name, _may_wrap(Path(path).name), check_lineage.made_on(current))
        moved = check_lineage.cells_since(current, cells)
        shown = (None if current is None else current.folder, made_from, stale, moved)
        if shown != self._rough_shown:
            view.show_map(None if current is None else current.manifest["body"]["results"], made_from=made_from,
                          stale=stale, moved=moved)
            self._rough_shown = shown

    def _rough_bounds_changed(self) -> None:
        """Another bounds file chosen on the rough report's page: the report of the last one is not its own, and the new
        one is read once the choosing has stopped."""
        self.rough_page.view.clear()
        self._rough_shown = None
        self.read_soon()

    def _rough_pressed(self) -> None:
        """"Run the rough report": the files are read again first, and what that moved on the page, or another experiment
        shown, is said there and starts nothing; then the form's rules, and the page's, each refused where it stands;
        then the run, on the form as it is shown and the bounds file chosen here, with no prior."""
        self._rough_asked, page = True, self.rough_page
        stood = page.stands_on()
        self.read_facts()
        try:
            draft = self._draft_of(self.model_combo.currentText(), self._read())
            if self._rough_moved or page.stands_on() != stood:
                if not self._rough_moved:
                    page.say(ROUGH_NOW_TEXT.format(draft.experiment))
                return
            for field, sentence in page.problems().items():
                raise Refusal(sentence, field=field)
            made, trouble = configuration_on(draft, bounds_path=page.bounds_path())
            if made is None:
                raise Refusal(trouble, field="bounds")
            experiment = draft.read_experiment()
            from core.SBI import local_map       # here, not at the top: no window opens on the set path
            self.dispatch(local_map.rough_sets, made, experiment, device="cuda", **page.arguments())
        except Refusal as refused:
            self._refusal(refused)

    def run_spec(self, fn, *args, **kwargs) -> RunSpec:
        """The rough report's run, the one run of the step: a check, at this step, with the plan in use."""
        from core.SBI import local_map
        if fn is not local_map.rough_sets:
            return super().run_spec(fn, *args, **kwargs)
        return check_spec("rough", sizes={}, plan=self._screen.plan_entry() if self._screen is not None else None,
                          place=ROUGH_PLACE)

    def _marked_elsewhere(self, exc) -> bool:
        """A refusal of the rough report's run stands under its page's own row, the page opened again when it was left;
        one of a row of the form shows the form again, in whose place the page stands."""
        if self._rough_asked and self._listed() and exc.field in self.rough_page.form.rows:
            if not self.rough_open:
                self.show_rough(True)
            target = self.rough_page.mark(exc.field, exc.message)
            if target is not None:
                self._keyboard_to(target)
                return True
        if self.rough_open and self.ROW_OF.get(exc.field, exc.field) in self.form.rows:
            self.show_rough(False)
        return False

    def _say_changed(self) -> None:
        """As every step says it; but with the rough report's page in the form's place, which names the experiment it reads
        itself, or the two ways to a model, no choice stands below "In use"."""
        super()._say_changed()
        if self.rough_open or not self.none_block.isHidden():
            self.in_use.set_pending(0)

    def set_controls_enabled(self, enabled: bool) -> None:
        """A run locks the form, the foot's two buttons and what the rough report's page sets."""
        self.rough_page.lock(not enabled)
        super().set_controls_enabled(enabled)

    def region_stops(self) -> list:
        """With the rough report's page open, the way back and the page; with no model, the two ways to one."""
        return [self.back, *self.rough_page.stops()] if self.rough_open else [*self.ways_in.buttons,
                                                                              *super().region_stops()]

    def first_focus(self):
        """With the rough report's page open, its way back; with no model, the first of the two ways to one; else the form's
        first setting."""
        if self.rough_open:
            return self.back
        return super().first_focus() if self.none_block.isHidden() else self.ways_in.buttons[0]

    def to_the_form(self) -> None:
        """The form in sight: the rough report's page, which stands in its place, goes back first."""
        if self.rough_open:
            self.show_rough(False)
        super().to_the_form()

    # ── the choices ──
    def _model_chosen(self, _index: int) -> None:
        self._on_model_changed(self.model_combo.currentText())

    def _on_model_changed(self, model: str) -> None:
        """A model chosen, by a person or by the list read again: its experiments read and listed; the rows of the new
        design standing only for a model of the new design; its units file read again, so that a file written since
        says its units; its units line; and the box of typed units filled from it while the units come from that file,
        or while the box still holds what a file filled it with, so that typing them starts from the file in use.
        Units typed here are never written over. While the box is out of sight it is filled with its signals held: the
        units row hears that box, and a box filled out of sight is no edit of the row, so a refused units file's
        sentence stays under the row."""
        self.form.rows["model"].kept = False
        self._model_left()
        trainable = model in self._trainable
        self.form.rows["experiment"].set_shown(trainable or model in self._untrained)
        self.form.rows["sets"].set_shown(trainable)
        self._units_read.pop(model, None)
        words = self._units_of(model)[0] if model else ""
        self._read_experiments(model if model in self._listed() else "", tuple(words.split()))
        if not model:
            self._edited()
            return
        self._say_the_units_file()
        if not self._typed() or self.units_text.text() == self._seeded:
            hidden = not self._typed()
            self.units_text.blockSignals(hidden)
            try:
                self.units_text.setText(words)
            finally:
                self.units_text.blockSignals(False)
            self._seeded = words
        self._edited()

    def _units_chosen(self, _index: int = 0) -> None:
        """The line of the units file chosen, the model's or another; the box of typed units, and what typing them
        means, while they are typed."""
        typed = self._typed()
        self.units_line.setVisible(not typed)
        self.units_text.setVisible(typed)
        self.typed_note.setVisible(typed)
        self._say_the_units_file()

    def _say_the_units_file(self) -> None:
        """The line under the units row: the units of the file chosen and where they come from, or why there are none;
        blank while the model's file has not been looked at. Reads no file."""
        if self.units_choice.currentData() == OWN_UNITS and self._own_units is not None:
            words = units_words(self._file_units.get(str(self._own_units), ()))
            self.units_line.set_text(UNITS_FROM.format(words, f"the file {_may_wrap(Path(self._own_units).name)}"))
            return
        words, where, trouble = self._units_read.get(self.model_combo.currentText(), ("", "", ""))
        self.units_line.set_text(UNITS_FROM.format(words, where) if words
                                 else UNITS_UNREAD.format(trouble) if trouble else "")

    def _units_folder(self) -> str:
        """The folder the chooser of a units file opens at: the folder of the model shown, which holds its units file,
        else the folder of every model's."""
        shown = config.model_folder(self.model_combo.currentText())
        return str(shown if shown.is_dir() else config.MODELS_PATH)

    def _choose_units_file(self) -> None:
        """"Choose a units file…": a units file of any folder, chosen in the system's file chooser and read at once with
        the engine's own reader, becomes the units row's third choice, chosen, in place of the one it offered; nothing
        is applied. A file that cannot be read, or whose units cannot be used, changes nothing of the row: why is said
        under it, as a refusal of the row is, until the row is edited, and beside the main button that the units file
        chosen cannot be used, no start having been made. The press takes away what an earlier press of its own said
        there, so that cancelled the row stands as it stood before that file; a refused start's sentence stays. Nothing
        while a run is live, and nothing is remembered: neither the file nor the folder it was chosen in."""
        if controller().is_live():
            return
        row = self.form.rows["units"]
        if row.unmark(UNITS_FILE_BLOCKS):
            self.redraw()
        chosen = choose_file(self, CHOOSE_UNITS_TITLE, self._units_folder(), UNITS_FILTER, save=False)
        if not chosen:
            return
        path = str(Path(chosen))
        name = Path(path).name
        try:
            words = tuple(str(unit) for unit in file_manager.parse_units_file(path))
        except Exception as error:                   # noqa: BLE001 -- a file that cannot be read applies nothing
            row.mark(_unreadable_units(name, error), UNITS_FILE_BLOCKS)
            self.redraw()
            return
        why = _file_trouble(row.label_text(), name, words)
        if why:
            row.mark(why, UNITS_FILE_BLOCKS)
            self.redraw()
            return
        was = self.units_choice.currentIndex()
        self._file_units[path] = words
        self._offer_own_units(path)
        self.units_choice.setCurrentIndex(self.units_choice.findData(OWN_UNITS))
        self._units_heard(was)

    def _units_heard(self, was: int) -> None:
        """The units row's choice heard by the row and its list when it stands on the item it stood on (``was``):
        another file in the third choice's place, or the file it stands on put there again, is a choice as an item
        chosen is, its tip naming it and a sentence the row's last choice left under it gone."""
        if self.units_choice.currentIndex() == was:
            self.units_choice.currentIndexChanged.emit(was)

    # ── applying ──
    def _build_config(self) -> None:
        """Apply: read the fields through the rules, ask before letting go of what the session holds, and hold the new
        draft. A refusal and a kept session change nothing. The button greys as it applies: pressed by the keyboard,
        which the ring on it says before the question can take the keyboard, it hands the keyboard on to the next
        step."""
        follower = style.current_follower()
        by_keyboard = follower is not None and follower.target() is self.foot.main_button
        model = self.model_combo.currentText()
        if self._unusable(model)[0]:
            return                                   # the main button is greyed, with its reason, for this model
        try:
            values = self._read()
        except Refusal as refused:
            self._refusal(refused)
            return
        draft = self._draft_of(model, values)
        held = self._screen.session_contents()
        if held and not ask(self, QUESTION, QUESTION_TEXT.format("; ".join(held)), KEEP, APPLY_ANSWER):
            return
        self._screen.new_draft(draft)
        if by_keyboard and not self.next_button.isHidden():
            self.next_button.setFocus(Qt.TabFocusReason)

    @staticmethod
    def _draft_of(model: str, values: dict) -> ConfigDraft:
        """The draft of ``model``, of the new design, from what the rules read."""
        return ConfigDraft(model=model, experiment=values["experiment"], sets=tuple(values["sets"]),
                           learned=bool(values["learned"]), units_override=values["units"])

    def apply_quietly(self, model: str, options: dict, *, fill=None) -> bool:
        """Apply ``model`` with ``options`` as "Apply model and options" does, asking nothing, for a caller that asked
        its own question first or lets go of nothing held: the model on the form; then ``fill``, when handed, which
        fills the forms once the model stands, so that the plan it fills is listed among that model's plans; then each
        setting of ``options`` by its name in a draft: ``experiment``, the experiment by name, ``sets``, the statistic
        sets as a plan writes them or as a draft holds them, ``learned``, and ``units_override``, the units typed, None
        for the model's file, or the path of another units file, which the units row offers as a third choice, by its
        name, and the draft holds. Every other setting of the step, and one ``options`` gives as None, stands at its
        usual value; any other setting ``options`` names is no setting of the step's and changes nothing. Then the rules
        read the form as a press reads it, and a value one refuses is told as a press's refusal is and nothing is
        applied. True when the draft is held. Nothing while a run is live, or for a model the list does not hold
        (``cannot_take`` says why)."""
        if controller().is_live() or model not in self._trainable:
            return False
        self.model_combo.setCurrentText(model)
        if fill is not None:
            fill()
        rows = self.form.rows
        experiment = options.get("experiment")
        rows["experiment"].set_value(experiment if experiment else rows["experiment"].usual())
        sets = options.get("sets")
        self._fields["sets"].set_value(self._fields["sets"].usual() if sets is None else sets)
        learned = options.get("learned")
        self._fields["learned"].set_value(True if learned is None else learned)
        units = options.get("units_override")
        units_file = str(units) if isinstance(units, (str, Path)) and str(units) else None
        if units_file is not None:
            try:
                units = self._file_units[units_file] = tuple(str(unit) for unit in
                                                             file_manager.parse_units_file(units_file))
            except Exception as error:       # noqa: BLE001 -- a units file that cannot be read applies nothing
                self._refusal(Refusal(_unreadable_units(Path(units_file).name, error), field="units"))
                return False
        was = self.units_choice.currentIndex()
        if units_file is not None:
            self._offer_own_units(units_file)
            self.units_choice.setCurrentIndex(self.units_choice.findData(OWN_UNITS))
        else:
            self._units_field.set_value(None if units is None else " ".join(str(unit) for unit in units))
        self._units_heard(was)
        try:
            values = self._read()
        except Refusal as refused:
            self._refusal(refused)
            return False
        draft = self._draft_of(model, values)
        if units_file is not None:
            draft = replace(draft, units_override=units_file)
        self._screen.new_draft(draft)
        return True

    # ── plans ──
    def _build_the_plans_block(self) -> None:
        """The row of the plans, under "Experiment for training": the list, the hint of the plan last used beside it,
        and under it what the plan shown holds or why it cannot be used, what is in use, and the three presses. Nothing
        is read here: the list holds "No plan" until the page's first reading."""
        self.plan_choice = _PlanChoice()
        self.plan_choice.addItem(NO_PLAN_ITEM, None)
        self.plan_choice.before_opening = self._read_the_plans
        self.plan_choice.currentIndexChanged.connect(self._plan_chosen)
        row = self.form.add("plan", self.plan_choice, label=PLAN_LABEL)
        self.plan_about = self.form.add_sentence("", under="plan")
        self.plan_about.setVisible(False)
        block = QWidget()
        box = QVBoxLayout(block)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(design.scaled(design.GAP["field_message"]))
        self.plan_trouble = MessageRow("err", "")
        self.plan_problems = []
        for _ in range(PROBLEMS_SHOWN + 1):
            line = QLabel()
            line.setTextFormat(Qt.PlainText)
            line.setWordWrap(True)
            line.setContentsMargins(design.scaled(design.SIZE["marker"]) + design.scaled(design.GAP["message_marker"]),
                                    0, 0, 0)
            self.plan_problems.append(line)
        self.holds_button = style.set_class(QPushButton(SHOW_HOLDS), cls="fold")
        self.holds_button.setIcon(painted_icon("chev_right"))
        self.holds_button.setIconSize(QSize(*(design.scaled(n) for n in design.GAP["fold_icon"])))
        self.holds_button.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self.holds_button.clicked.connect(self._holds_pressed)
        self.holds_table = RuleTable([Column(HOLDS_COLUMNS[0], "fit", wrap=True), Column(HOLDS_COLUMNS[1]),
                                      Column(HOLDS_COLUMNS[2], "fit", wrap=True),
                                      Column(HOLDS_COLUMNS[3], "fit", wrap=True)], selectable=False)
        self.holds_table.setVisible(False)
        self.fill_button = QPushButton(FILL_WORDS)
        self.fill_button.clicked.connect(self._fill_pressed)
        self.fill_reason = style.set_class(QLabel(), cls="small")
        self.save_button = QPushButton(SAVE_WORDS)
        self.save_button.clicked.connect(self._save_pressed)
        self.save_reason = style.set_class(QLabel(), cls="small")
        self.open_button = QPushButton(OPEN_WORDS)
        self.open_button.clicked.connect(self._open_pressed)
        for part in (self.plan_trouble, *self.plan_problems):
            box.addWidget(part)
            part.setVisible(False)
        box.addWidget(self.holds_button, 0, Qt.AlignLeft)
        box.addWidget(self.holds_table)
        row.add_under(block)
        self.plan_in_use = self.form.add_sentence("", under="plan")
        buttons = QWidget()
        box = QVBoxLayout(buttons)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(design.scaled(design.GAP["field_message"]))
        for button, reason in ((self.fill_button, self.fill_reason), (self.save_button, self.save_reason),
                               (self.open_button, None)):
            line = QHBoxLayout()
            line.setContentsMargins(0, 0, 0, 0)
            line.setSpacing(design.scaled(design.SIZE["row_gap"]))
            line.addWidget(button)
            if reason is not None:
                reason.setTextFormat(Qt.PlainText)
                reason.setWordWrap(True)
                line.addWidget(reason, 1)
            line.addStretch(0 if reason is not None else 1)
            box.addLayout(line)
        row.add_under(buttons)

    def _plans_folder(self) -> "Path | None":
        """The folder of the plans of the model shown on the form; None on a page with no screen."""
        held = getattr(self._screen, "plans_folder", None)
        return None if held is None else plans.model_folder(held, self.model_combo.currentText())

    def _step_pages(self) -> tuple:
        """The steps a plan fills, as the screen holds them; none on a page with no screen."""
        pages = getattr(self._screen, "step_pages", None)
        return pages() if callable(pages) else ()

    def _model_left(self) -> None:
        """Another model shown on the form: its plans are not read yet, and the list shows "No plan" until they are,
        when it stands on the plan in use again if that plan is the model's. The plan in use, and a plan's bounds file
        waiting on step 2, stay: they are let go only when step 1 is applied with another model than the plan's. The
        values on the forms stay as they are."""
        if not hasattr(self, "plan_choice"):
            return
        self.plan_choice.blockSignals(True)
        try:
            while self.plan_choice.count() > 1:
                self.plan_choice.removeItem(1)
            self.plan_choice.setCurrentIndex(0)
        finally:
            self.plan_choice.blockSignals(False)
        self._shown_plan, self._listed_for, self._folder_there, self._hint, self._gone = None, None, False, "", None
        self._unlisted = True

    def _plan_of_the_model_shown(self, source) -> bool:
        """Whether ``source``, the source in use, is a plan of the model shown on the form: one the list can show."""
        if getattr(source, "kind", None) != "plan":
            return False
        return getattr(self._screen, "plan_model", None) == self.model_combo.currentText()

    def _read_the_plans(self, show: "str | None" = None) -> None:
        """The model's plans listed again, the plan shown kept while it stands there, under its own name or else under
        the name the folder lists it by in another case, else "No plan" until its file is back; whether the folder
        stands there; the plan last used with the model, found without regard to case, and whether its file is still
        there; and the plan shown read again. With ``show``, that plan is the one the list stands on. Nothing while a
        run is live."""
        folder = self._plans_folder()
        if controller().is_live() or folder is None:
            return
        model = self.model_combo.currentText()
        names = plans.list_plans(folder)
        choice, shown = self.plan_choice, show if show is not None else self.plan_choice.currentData()
        if shown is None and self._gone is not None:
            shown = self._gone                   # the plan whose file went is shown again once its file is back
        source = getattr(self._screen, "plan_source", None)
        if shown is None and self._unlisted and self._plan_of_the_model_shown(source):
            shown = source.name                  # the model shown again is the plan's: the list stands on it again
        self._unlisted = False
        found = _listed_as(names, shown)
        choice.blockSignals(True)
        try:
            while choice.count() > 1:
                choice.removeItem(1)
            for name in names:
                choice.addItem(name, name)
                choice.setItemData(choice.count() - 1, name, Qt.ToolTipRole)
            choice.setCurrentIndex(max(0, choice.findData(found)) if found is not None else 0)
        finally:
            choice.blockSignals(False)
        choice.say_whole()
        self._gone = shown if shown is not None and found is None else None
        self._listed_for, self._folder_there = model, folder.is_dir()
        last = settings.get_str(settings.settings(), LAST_USED_KEY.format(model.lower()), "").strip()
        when = settings.get_str(settings.settings(), LAST_USED_AT_KEY.format(model.lower()), "").strip()
        last_found = next((name for name in names if name.casefold() == last.casefold()), None)
        if not last:
            self._hint = ""
        elif last_found is None:
            self._hint = LAST_USED_GONE_TEXT.format(last)
        else:
            try:
                self._hint = LAST_USED_TEXT.format(last_found,
                                                   texts.date_text(datetime.fromisoformat(when).astimezone()))
            except (TypeError, ValueError, OverflowError, OSError):
                self._hint = LAST_USED_UNDATED_TEXT.format(last_found)
        self._read_the_plan_shown()
        self._draw_the_plans_block()

    def _read_the_plan_shown(self) -> None:
        """The plan the list shows, read and checked, or why it cannot be used; none for "No plan"."""
        name, folder = self.plan_choice.currentData(), self._plans_folder()
        if name is None or folder is None:
            self._shown_plan = None
            return
        try:
            model = self.model_combo.currentText()
            self._shown_plan = plans.read_checked(plans.plan_path(folder, name),
                                                  bounds_folder=config.bounds_folder(model),
                                                  experiments_folder=config.experiments_folder(model))
        except engine_plans.PlanRefusal as refused:
            self._shown_plan = refused

    def _plan_chosen(self, _index: int = 0) -> None:
        """Another plan chosen in the list: it is read, so that what it holds or why it cannot be used is said. The
        forms do not change."""
        self._gone, self._unlisted = None, False
        if not controller().is_live():
            self._read_the_plan_shown()
        self.redraw()

    def _holds_pressed(self) -> None:
        opening = self.holds_table.isHidden()
        self.holds_table.setVisible(opening)
        self.holds_button.setIcon(painted_icon("chev_down" if opening else "chev_right"))

    def _draw_the_plans_block(self) -> None:
        """What the row of the plans says, as the list, the plan shown, the source in use and the forms stand: reads
        nothing."""
        if not hasattr(self, "plan_choice"):
            return
        row, shown, screen = self.form.rows["plan"], self._shown_plan, self._screen
        source = getattr(screen, "plan_source", None)
        listed = self.plan_choice.currentData()
        row.set_origin(self._hint if listed is None else "")
        in_use = source.name if source is not None and source.kind == "plan" else None
        gone = in_use is not None and listed is None and _one_plan(self._gone, in_use)
        in_the_list = _listed_as([self.plan_choice.itemData(at) for at in range(1, self.plan_choice.count())], in_use)
        # Nothing is said of a plan in use of another model than the one shown, which the list cannot show; nor of the
        # plan in use while its model, shown again, waits for its plans to be read, when the list stands on it again.
        other = in_use is not None and not self._plan_of_the_model_shown(source)
        coming = self._unlisted and self._plan_of_the_model_shown(source)
        held = self._in_use_words(source)
        changed = listed != (in_the_list or in_use) and not gone and not other and not coming
        row.set_line("warn" if changed else "", NOT_FILLED_TEXT.format(held) if changed else "")
        self.plan_in_use.set_text(IN_USE_TEXT.format(held))
        refused = isinstance(shown, engine_plans.PlanRefusal)
        held = shown if isinstance(shown, engine_plans.Plan) else None
        self.plan_about.set_text(self._about_words(held) if held is not None else "")
        self.plan_about.setVisible(held is not None)
        self.plan_trouble.set_sentence(shown.message if refused else "")
        self.plan_trouble.setVisible(refused)
        problems = list(shown.problems) if refused else []
        whole = len(problems) if len(problems) <= PROBLEMS_SHOWN + 1 else PROBLEMS_SHOWN
        for at, line in enumerate(self.plan_problems):
            if at < whole:
                said = problems[at].message
                line.setText(_may_wrap(said if len(said) <= PROBLEM_MOST else said[:PROBLEM_MOST - 1] + "…"))
                line.setVisible(True)
            elif at == PROBLEMS_SHOWN and len(problems) > whole:
                line.setText(MORE_TEXT.format(len(problems) - whole))
                line.setVisible(True)
            else:
                line.setVisible(False)
        self.holds_button.setVisible(held is not None)
        if held is not None:
            self.holds_table.set_rows(self._holds_rows(held))
        else:
            self.holds_table.setVisible(False)
            self.holds_button.setIcon(painted_icon("chev_right"))
        self.fill_button.setText(USUAL_WORDS if listed is None else FILL_WORDS)
        self.fill_button.setEnabled(not refused)
        self.fill_reason.setText(FILL_BLOCKED_TEXT if refused else FILL_GONE_TEXT if gone else "")
        values, _remarks, wrong = self._to_save()
        nothing = not values and not wrong
        self.save_button.setEnabled(not nothing)
        self.save_reason.setText(NOTHING_TO_SAVE_TEXT if nothing else "")
        self.open_button.setEnabled(self._folder_there)

    @staticmethod
    def _in_use_words(source) -> str:
        """The source in use as "In use: …" names it: "no plan", "plan retrain, filled 6 Oct 2026, 12:04", with no
        moment for a source that keeps none."""
        if source is None:
            return NO_PLAN_WORDS
        if source.at is None:
            return PLAN_WORDS.format(source.name) if source.kind == "plan" else SOURCE_WORDS.format(source.kind,
                                                                                                    source.name)
        when = texts.date_text(source.at)
        if source.kind == "plan":
            return PLAN_FILLED_WORDS.format(source.name, when)
        return SOURCE_FILLED_WORDS.format(source.kind, source.name, when)

    @staticmethod
    def _about_words(plan) -> str:
        """What the plan shown says of itself, and how many settings it holds in how many steps."""
        steps = {heading for heading, _name in plan.values}
        counted = HOLDS_TEXT.format(_counted(len(plan.values), ONE_SETTING, SETTINGS),
                                    _counted(len(steps), ONE_STEP, STEPS))
        return f"{plan.about} {counted}.".strip() if plan.about else f"{counted}."

    def _holds_rows(self, plan) -> list:
        """What the plan shown holds, a row a setting in the file's order: the step, the setting by its label with its
        name in the file beside it, the plan's value, and the usual one, a bounds file's none."""
        rows_of = {plans.HEADING_OF[page.step]: page.plan_fields() for page in self._step_pages()}
        rows = []
        for (heading, name), value in plan.values.items():
            row = rows_of.get(heading, {}).get(name)
            beside = {one: held for (at, one), held in plan.values.items() if at == heading}
            label = row.label_text() if row is not None else self._label_of(name)
            plan_words = plans.value_words(row, value) if row is not None else plans.value_words(None, value)
            usual = "" if row is None else (plans.NONE_WORDS if name in plans.LEFT_ALONE
                                            else plans.value_words(row, plans.usual_beside(row, beside)))
            rows.append([TextCell(heading, wrap=True), TextCell(f"{label} ({name})", wrap=True),
                         TextCell(plan_words, wrap=True), TextCell(usual, wrap=True)])
        return rows

    @staticmethod
    def _label_of(name: str) -> str:
        try:
            return fields.label(name)
        except KeyError:
            return name

    def _to_save(self) -> tuple:
        """What a save would write, keyed as a plan's values are: every setting of every step whose form differs from
        its usual value, and the bounds file when one is selected in the folder of the model shown, or waits. With each
        setting's remark: its label, and the words on the form where the file's differ. And what is wrong with the
        settings that hold no value: blank, or the row's own sentence for a text that does not read."""
        values, remarks, wrong = {}, {}, []
        for page in self._step_pages():
            heading = plans.HEADING_OF.get(page.step)
            for name, row in page.plan_fields().items():
                if name in plans.LEFT_ALONE and self._bounds_of_another_model():
                    continue
                value = row.value()
                if value is plans.TYPED or (name in plans.LEFT_ALONE and value is None):
                    continue
                if name not in plans.LEFT_ALONE and plans.same(value, row.usual()):
                    continue
                if value is None or value == "":
                    wrong.append(self._unread_words(row))
                    continue
                values[(heading, name)] = value
                shown = plans.shown_words(row, value)
                remarks[(heading, name)] = row.label_text() if shown is None else f"{row.label_text()}: {shown}"
        return values, remarks, wrong

    @staticmethod
    def _unread_words(row) -> str:
        """Why a row holds no value a plan can write: blank, or the row's own sentence for a text that does not read,
        named by the row's label where the sentence names none; read from the field itself, so that a row a view hides
        says it too."""
        label, widget = row.label_text(), getattr(row, "widget", None)
        field = widget.field if isinstance(widget, TickedField) else widget
        typed = plans.typed_words(row)
        said = labeled_inputs.reading(field, label) if typed and isinstance(field, (FloatField, IntField)) else None
        if not said:
            return BLANK_TEXT.format(label)
        return said if said.startswith(label) else f"{label}: {said}"

    def _bounds_of_another_model(self) -> bool:
        """Whether step 2's list selects a file in another folder than the model shown's own: the list holds the files
        of the model applied's folder, or of the model step 1 opens on while nothing is applied. A plan's file that
        waits is the file of the model it was filled for, which another model may stand on the form beside."""
        prior = getattr(self._screen, "prior_panel", None)
        if prior is None:
            return False
        if prior.waiting_file() is not None:
            return prior.waiting_model() != self.model_combo.currentText()
        shown = config.bounds_folder(self.model_combo.currentText())
        return bool(prior.bounds_picker.key()) and Path(prior.bounds_picker.base_path) != Path(shown)

    def _fill_pressed(self) -> None:
        """Fill the forms of every step from the plan shown, read and checked again now, or return them to their usual
        values with "No plan" shown: asked first when a value a person typed or that was put back would be replaced,
        "Keep what is there" preselected. Nothing while a run is live."""
        screen, name = self._screen, self.plan_choice.currentData()
        if controller().is_live() or screen is None:
            return
        self.in_use.say(None)
        if name is None:
            values, source = {}, plans.PlanSource("usual", "", None, "", self.now(), {})
            title, sentence, answer = USUAL_TITLE, USUAL_TEXT, USUAL_ANSWER
        else:
            self._read_the_plan_shown()
            if not isinstance(self._shown_plan, engine_plans.Plan):
                self.redraw()
                return
            plan = self._shown_plan
            source = plans.source_of(plan, self.now())
            values = source.values
            title = FILL_TITLE.format(plan.name)
            sentence = (FILL_ONE_TEXT.format(plan.name) if len(values) == 1
                        else FILL_TEXT.format(plan.name, len(values)))
            answer = FILL_ANSWER
        replaced = plans.would_replace(screen, values)
        if replaced and not ask(self, title, sentence, KEEP_WHAT_IS_THERE, answer, items=replaced):
            return
        self._gone = None                        # the plan whose file went is no longer looked for
        if source.kind == "plan":
            self.fill_with(source)
        else:
            plans.fill_forms(screen, values, source)

    def fill_with(self, source, *, keep_remembered: bool = False) -> bool:
        """Fill every step with ``source``, a plan's (``plans.source_of``), as "Fill the forms from this plan" does
        and as Home's "Continue with these" does: the forms filled, then the list of plans read again and standing on
        the plan, which it holds as the plan shown, and the row drawn again, so that it says the plan shown is the plan
        in use. ``keep_remembered`` leaves a value put back from last time as it is. False, and nothing changed, while
        a run is live."""
        if not plans.fill_forms(self._screen, source.values, source, keep_remembered=keep_remembered):
            return False
        self._gone = None
        self._read_the_plans(show=source.name)
        self.redraw()
        return True

    def _save_pressed(self) -> None:
        """Save the settings that differ from their usual values as a plan of the model shown, under a name typed and
        judged as it is typed, never over a plan of that name without asking, and never a plan the window's own checks
        would refuse. The plan saved is then the plan in use, and nothing on the forms changes; a write that fails is
        said, and changes nothing. Nothing while a run is live."""
        screen = self._screen
        if controller().is_live() or screen is None:
            return
        self.in_use.say(None)
        values, remarks, wrong = self._to_save()
        try:
            if wrong:
                raise engine_plans.PlanRefusal("", tuple(engine_plans.PlanProblem(None, None, None, said)
                                                         for said in wrong))
            text = engine_plans.plan_text(values, "", remarks)
            model = self.model_combo.currentText()
            checked = plans.window_problems(values, bounds_folder=config.bounds_folder(model),
                                            experiments_folder=config.experiments_folder(model))
            if checked:
                raise engine_plans.PlanRefusal("", tuple(checked))
        except engine_plans.PlanRefusal as refused:
            count = f"{len(refused.problems)} problem{'' if len(refused.problems) == 1 else 's'}"
            ask(self, SAVE_TITLE, CANNOT_SAVE_TEXT.format(count), OK_TEXT, marker="err",
                items=[problem.message for problem in refused.problems])
            return
        fields_of = {plans.HEADING_OF[page.step]: page.plan_fields() for page in screen.step_pages()}
        items = [WRITTEN_ITEM.format(fields_of[heading][name].label_text(), name,
                                     plans.value_words(fields_of[heading][name], value))
                 for (heading, name), value in values.items()]
        beneath = []
        if screen.prior_panel.plan_fields()["bounds"].value() is plans.TYPED:
            beneath.append(TYPED_BOUNDS_TEXT)
        elif self._bounds_of_another_model():
            beneath.append(OTHER_BOUNDS_TEXT)
        pending = [page.plan_fields()[selection.key].label_text() for page in screen.step_pages()
                   for selection in page.selection_rows()
                   if selection.key in page.plan_fields() and selection.changed()]
        if pending:
            beneath.append(NOT_APPLIED_SAVED_TEXT.format(", ".join(pending)))
        name = ask_text(self, SAVE_TITLE, SAVE_TEXT, SAVE_LABEL, SAVE_ANSWER,
                        check=lambda typed: None if plans.NAME_RULE.fullmatch(typed) else plans.NAME_TEXT,
                        items=items, beneath=" ".join(beneath) or None, room=(plans.NAME_TEXT,))
        if not name:
            return
        folder = self._plans_folder()
        there = plans.taken(folder, name)
        if there is not None:
            try:
                changed = texts.date_text(datetime.fromtimestamp(there.stat().st_mtime).astimezone())
            except OSError:
                changed = ""
            if not ask(self, REPLACE_TITLE.format(there.stem), REPLACE_TEXT.format(there.name, changed), KEEP_PLAN,
                       REPLACE_ANSWER, loses_work=True):
                return
        try:
            path = plans.save_plan(folder, name, text)
        except OSError as error:
            reason = error.strerror or error
            ask(self, SAVE_TITLE, NOT_WRITTEN_TEXT.format(f"{name}.txt", reason), OK_TEXT, marker="err")
            return
        source = plans.PlanSource("plan", name, path, plans.file_sha(path, {}) or "", self.now(), dict(values))
        screen.take_plan(source)
        self._read_the_plans()
        self.plan_choice.setCurrentIndex(max(0, self.plan_choice.findData(name)))
        self.own_line(SAVED_TEXT.format(name))

    def _open_pressed(self) -> None:
        plans.open_folder(self._plans_folder())

    def read_disk(self) -> None:
        """The models the new design trains, listed again; the units and the experiments of the model shown, read again; the
        model's plans, listed again, and the plan the list shows, read again; and what the rough report's page offers and
        shows, while it is open."""
        self.list_models()
        model = self.model_combo.currentText()
        self._read_the_units(model)
        self._read_experiments(model if model in self._listed() else "")
        self._read_the_plans()
        if self.rough_open:
            self.rough_page.form.ease()
            self._rough_moved = self._read_rough()

    @reported(QWidget.showEvent)
    def showEvent(self, event):
        """Shown again with nothing owed, the page is drawn again: a page of another step may have changed what a save
        would write."""
        reads = self.stale
        super().showEvent(event)
        if not reads:
            self.redraw()

    # ── what is remembered ──
    def restore_settings(self, qs) -> None:
        """The model and the experiment last applied, put back as choices and marked kept from last time until they are
        touched: the model while a training can be made of it, the experiment while the model's folder holds it at its top.
        Nothing else is read, an older build's keys among it, and nothing is applied: what cannot be put back leaves
        its row as it opens."""
        rows = self.form.rows
        model = settings.get_str(qs, SETS_MODEL_KEY, "")
        known = bool(model) and model in self._trainable
        if known:
            self.model_combo.setCurrentText(model)
        self._on_model_changed(self.model_combo.currentText())
        experiment = settings.get_str(qs, EXPERIMENT_KEY, "")
        listed = known and bool(experiment) and self.experiment_choice.findData(experiment) >= 0
        if listed:
            self.experiment_choice.setCurrentIndex(self.experiment_choice.findData(experiment))
        rows["model"].kept, rows["experiment"].kept = known, listed
