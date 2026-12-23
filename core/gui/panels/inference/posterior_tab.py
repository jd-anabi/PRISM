"""Step 3, Training: an averaged training on sets of recordings set up, named and started; a kept training resumed or an
average begun and not finished continued; or a posterior saved before loaded, or saved trainings averaged.

The step holds a posterior, and holds it only when a run returns one: the press hands the run the configuration and the
prior the session holds and the experiment step 1 holds, and the posterior held before stays in use through the run. A
run refused, failed, stopped or withdrawn changes nothing that is held, and the name and the note stand as typed.

Two views, each with its one main button: the training, and "Use a saved posterior", which lists the saved posteriors
of the model in use with their kind and what the pass rule said of each, says of the one selected what its record holds
and compares the prior it was trained with to the prior in use, and loads it; a posterior from a narrowing round asks
first, "Cancel" preselected, and the consent holds for that load alone. Under the list, "Average saved trainings" offers
the finished single trainings of the experiment step 1 holds, of which as many as the averaging takes
(``core.refusals.FEWEST_AVERAGED`` to ``MOST_TRAININGS``) ticked are averaged into a posterior of their own. A record
the view cannot read, a saved posterior's or a check's, is said in "Before you start" by its folder, and every record
that can be read stays listed. A model step 1 holds that is not among the models listed (one deleted since it was
applied): the step says so, and trains and loads nothing for it.

The form holds what the averaged training reads, each as an argument of its call: the trainings averaged and the time
for each, and, folded, the rows of a pass and of the validation, the most passes and the seed (blank: drawn and
recorded). "Before you start" says the prior and the experiment it trains for with its family, how long its trainings
may take on the card, the memory limit, and, as a warning that never blocks, each file under the model's folder git
does not hold as committed, since the run's records are then stamped as made from a changed tree. No check of the
prior is asked about before a start: the two checks the earlier design made before its training read the frequency
response, which no training on sets of recordings reads.

The kept trainings are listed under what the step holds: each kept training on sets of recordings, with which training
of how many of its average it is, with Resume and Delete; and each average begun and not finished whose next training is
not kept, with Continue.

Nothing is read while a run is live: the kept trainings, the saved posteriors' records, the pass rule's records and the
experiment are read by the page's reading alone, and the list of saved posteriors is read again and moved to a posterior
that came into use once its run has ended, whichever page's run brought it. The trainings and the time for each are
remembered once a training has started with them; the seed, the name and the note never are. The posterior that comes
into use is remembered as it comes, and is put back as the list's choice at the next launch.
"""
import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

from core import config, rng
from core.artifacts import Accept, ManifestError, default_store
from core.artifacts.manifest import from_json_text
from core.artifacts.store import MANIFEST, NO_MANIFEST_REASON
from core.refusals import Refusal
from core.SBI import frame_steps, set_models

from ... import continuing, design, fonts, plans, record_words, set_readings, settings, style, texts
from ...chain import model_label
from ...memory_limit import limit_words, memory_limit_in_force
from ...remembered import SETS_POSTERIOR_KEY, TRAININGS_KEY, WALL_S_KEY, put_many
from ...reported import reported
from ...run import questions
from ...run.controller import controller
from ...run.model import RunSpec
from ...run.view import WrappedWords
from ...step_facts import (CANCEL, EXPERIMENT_UNREAD_TEXT, LOAD_POSTERIOR_WORDS, NO_POSTERIOR_SETS_TEXT,
                           SET_EXPERIMENT_TEXT, SET_PRIOR_TEXT, START_WORDS, Fact, SelectionRow, family_words,
                           held_value, load_facts, narrowed_question, set_posterior_in_use, set_row_problem,
                           set_total_words, set_training_facts)
from ...widgets.artifact_picker import StorePicker
from ...widgets.ask import ask
from ...widgets.form import HoursAndMinutes, NameAndNote
from ...widgets.labeled_inputs import IntField
from ...widgets.rule_table import Column, RuleTable, TextCell
from .base import set_training_spec
from .resume import continue_an_average, set_continue_call, set_resume_call
from .step_page import StepPage

TITLE = "Training"
TO_LOAD = "Use a saved posterior instead…"
TO_TRAINING = "Set up a training instead…"
CHOOSE_POSTERIOR = "Choose a saved posterior"
SENTENCE = ("Trains the posterior on recordings simulated afresh at every pass; several trainings, each from its own "
            "seed, are averaged into one.")
TRAININGS_TEXT = "Each training draws from its own seed; the posterior in use is their average."
PATIENCE_TEXT = "A training also stops when {} passes bring no improvement."
SEED_TEXT = "Blank: drawn and recorded."
PRIOR_IN_USE_TEXT = "Prior in use: {}"
NEW_POSTERIOR = "The new posterior"
GO_TO_CHECKS = "Go to Checks"
STOP_WORDS = "Stop training…"
KEPT = "kept from last time"
SAVED_WITHOUT_NAME = "It was saved without its name: '{}' was taken while the run was going."
#: The words beside the main button while a field breaks a rule of the page.
SETTING_BLOCKS = "a setting cannot be used"
#: The name a kept training with none is asked for at Resume, and one whose name another posterior has taken since.
NAME_TITLE = "Name this training"
NAME_TEXT = "This kept training has no name yet. A posterior needs one."
NAME_TAKEN_TEXT = "The name '{}' is now taken by another posterior. This training needs another one."
#: The list of kept trainings: its heading, its buttons, and what a row says of a training a run of this window trains.
#: Delete's question is the run's table's, which the past view of a run that kept a training asks too.
KEPT_HEAD = continuing.KEPT_HEADS["training"]
RESUME_WORDS = "Resume"
DELETE_WORDS = "Delete"
RUNNING_TEXT = "Running: a run of this window is training it."
#: The saved view's list of posteriors, and its block that averages saved trainings.
SAVED_HEAD = "Saved posteriors"
SAVED_COUNT_TEXT = "Made with the model in use: {:,}"
SAVED_COLUMNS = ("Name", "Created", "Kind", "Experiment", "Passed the pass rule")
AVERAGE_HEAD = "Average saved trainings"
AVERAGE_TEXT = (f"Tick {set_readings.FEWEST_AVERAGED} to {set_readings.MOST_TRAININGS} finished single trainings of "
                "one experiment. Their average is saved as a new posterior; "
                "the trainings stay as they are.")
AVERAGE_NONE_TEXT = "No finished single training of the experiment {} is saved yet."
AVERAGE_ROW = "{}: made {}, for {}, {} passes"
AVERAGE_NAME = "Name of the average"
AVERAGE_TICKED = "{} ticked."
AVERAGE_WORDS = "Average these"
STOP_AVERAGING = "Stop averaging"
#: What the load view says of the posterior selected, beside the prior it was trained with.
FOR_EXPERIMENT_TEXT = "It was trained for the experiment {}, the one step 1 holds."
OTHER_EXPERIMENT_TEXT = "It was trained for the experiment {}; step 1 holds {}."
RULE_PASSED_TEXT = "It passed the pass rule at all {} designs, read last on {}."
RULE_SOME_TEXT = "It passed the pass rule at {} of {} designs, read last on {}."
RULE_ROUND_TEXT = "It {} the pass rule at its round's design, read on {}."
RULE_NONE_TEXT = "The pass rule has not been read of it at its full size."
#: The same where it was read of it, but at no recordings that any of its designs holds now, or at ones not told.
RULE_ELSEWHERE_TEXT = ("The pass rule was read of it at other recordings than its designs' now, so none of them counts "
                       "as passed.")
RULE_UNKNOWN_TEXT = ("The pass rule was read of it at recordings its records do not tell, so none of its designs "
                     "counts as passed.")
#: The same of a posterior whose own experiment, which says what its designs hold, cannot be read.
RULE_NO_EXPERIMENT_TEXT = ("The experiment it was trained for could not be read, so what the pass rule read of it "
                           "cannot be compared with its designs, and none of them counts as passed.")
#: The sentence of a posterior read at no design, by the words of its row in the list.
RULE_NOWHERE = {set_readings.NOT_CHECKED: RULE_NONE_TEXT, set_readings.READ_ELSEWHERE: RULE_ELSEWHERE_TEXT,
                set_readings.READ_UNKNOWN: RULE_UNKNOWN_TEXT, set_readings.EXPERIMENT_UNREAD: RULE_NO_EXPERIMENT_TEXT}
SAVED_LINE = "Made {}: {}, for the experiment {}."
#: The same of a record whose moment cannot be read.
SAVED_LINE_UNDATED = "{}, for the experiment {}."
#: What the load view says of what its reading could not read: a record, by its folder, with why; and a kind it could
#: not list.
POSTERIOR_UNREAD_TEXT = "A saved posterior cannot be read, so it is not listed: {} ({})."
RULE_UNREAD_TEXT = "A check's record cannot be read, so what it says is left out: {} ({})."
POSTERIORS_UNLISTED_TEXT = "The saved posteriors cannot be listed: {}."
RULES_UNLISTED_TEXT = "The checks' records cannot be listed, so what the pass rule said is left out: {}."

# THE SETTINGS A TRAINING READS, in the order the stage checks them.
_SIZES = ("trainings", "wall_s", "pass_rows", "validation_rows", "max_passes")
#: The rows only a training reads.
_TRAINING_ROWS = (*_SIZES, "seed")
# Where the window shows this step's runs: Parameter inference, its step Training.
_PLACE = ("inference", "training")


def saved_manifest(row):
    """The manifest of the record the store's listing found at ``row`` (its ``Summary``), read once from the folder the
    listing names and checked as the store checks it; raises what the reading raises, for a record torn or removed
    since it was listed."""
    held = from_json_text((Path(row.path) / MANIFEST).read_text(encoding="utf-8"))
    if held.kind != row.kind:
        raise ManifestError(f"manifest declares kind {held.kind!r}")
    return held


def _why(error) -> str:
    """An error as the load view says why: its kind and its message."""
    return f"{type(error).__name__}: {error}"


def _made(created) -> str:
    """When a record was made, as the window writes a moment: in local time; "" when its record says no moment."""
    try:
        return texts.date_text(datetime.fromisoformat(created).astimezone())
    except (TypeError, ValueError, OverflowError, OSError):
        return ""


def _time_words(seconds) -> str:
    """A time for each training, held in seconds as a plan holds it, as its boxes show it to the nearest minute ("6 h 0
    min"); "blank" for none."""
    try:
        whole = int(round(float(seconds) / 60))
    except (TypeError, ValueError, OverflowError):
        return plans.BLANK if seconds is None else str(seconds)
    hours, minutes = divmod(whole, 60)
    return f"{hours:,} {HoursAndMinutes.HOURS} {minutes} {HoursAndMinutes.MINUTES}"


def _plain(value):
    """``value`` as a run's history holds it: a name, a number, a truth value or nothing as it is; a list of them as a
    list; anything else by its words."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(one) for one in value]
    return str(value)


def _label_of(kind: str, manifest) -> str:
    """A record's label as Records gives it, from its manifest: its name, or its kind and when it was made."""
    try:
        made = datetime.fromisoformat(manifest.created).astimezone()
    except (TypeError, ValueError, OverflowError, OSError):
        made = None
    return record_words.record_label(kind, getattr(manifest, "name", "") or "", made)


def _engine(name: str):
    """The module ``name`` of the set path when this process has loaded it, else None: a run's call is recognised by
    its function without the page loading the set path to compare it."""
    return sys.modules.get(f"core.SBI.{name}")


class PosteriorPanel(StepPage):
    """Step 3. The form's rows are read by their field keys; the line of the prior in use stands in the block for the
    run. ``post_picker`` lists the saved posteriors, ``saved_table`` the same with their kind and the pass rule, and
    ``average_boxes`` the finished single trainings that can be averaged; ``view`` is "training" or "load". The page
    reads what the checks need at its own readings, so the screen does not read them again while the page is in
    sight."""

    #: Whether the page's reading reads what the checks need, which the screen then leaves to it while it is in sight.
    reads_the_checks = True

    def __init__(self, screen, parent=None):
        super().__init__(screen, TITLE, SENTENCE, step="training", parent=parent)
        self.view = "training"
        self._record: dict = {}              # the saved posterior selected, as the last reading read its record
        self._saved: list = []               # the saved set posteriors of the model in use, as last read, newest first
        self._saved_ids = None               # their ids, which the list offers; None before the first reading: every
                                             # set posterior
        self._rules: list = []               # the pass rule's records, as last read
        self._readings: dict = {}            # what the pass rule said of each saved posterior, by its id, as last read
        self._labels: dict = {}              # the labels of the records a saved posterior names, by kind and id, read
                                             # once each since the list was last read
        self._list_read = False              # the load view's list read since the view was last shown
        self._unread: list = []              # what the last reading of them could not read, each as a sentence
        self._experiment = None              # the experiment step 1 holds, as the last reading read it
        self._experiment_error = ""          # why it could not be read
        self._uncommitted: tuple = ()        # the files under the model's folder git does not hold as committed
        self._made = None                    # the posterior a run of this page returned, until the run has ended
        self._handed = None                  # the name and the note this page's last training was handed
        self._moved_to = ""                  # the posterior the list was last moved to at a run's end, by its id
        self._lists_wait = False             # the reading after the typing stops reads no kept training
        self._resuming = None                # the kept training a Resume is starting, until its run is dispatched
        self._last_resumed = None            # the id of the kept training or the average this page last took up
        self._averaging = False              # the run in hand averages saved trainings
        self._kept_rows: list = []           # the list's rows as drawn: (offer, its widgets)
        self._said_on_row: dict = {}         # a refusal said on a kept training's row, by its id, until the next
                                             # reading
        self._table_moves = False            # the list is moving to the table's selection, or the table to the list's
        self.switch_button = QPushButton()
        self.switch_button.clicked.connect(self._switch)
        self.head.add_action(self.switch_button)
        self.post_picker = StorePicker("posterior", parent=self, keeps_selection=True, hint=CHOOSE_POSTERIOR,
                                       row_filter=self._listed)
        self.post_picker.combo.currentIndexChanged.connect(self._picker_moved)
        form = self.form
        form.add("posterior", self.post_picker.combo)
        self.posterior_line = form.add_sentence("", under="posterior")
        self.posterior_line.setVisible(False)
        form.add("trainings", IntField(3, grouped=True), usual=3)
        form.add_sentence(TRAININGS_TEXT, under="trainings")
        form.add("wall_s", HoursAndMinutes(6, 0), usual=set_readings.WALL_S)
        # a plan's question and its facts say the time as the boxes show it, never in the seconds the file holds
        form.rows["wall_s"].words_of = _time_words
        form.add_sentence(PATIENCE_TEXT.format(set_readings.STOP_AFTER), under="wall_s")
        form.add("pass_rows", IntField(set_readings.PASS_ROWS, grouped=True), usual=set_readings.PASS_ROWS,
                 folded=True)
        form.add("validation_rows", IntField(set_readings.VALIDATION_ROWS, grouped=True),
                 usual=set_readings.VALIDATION_ROWS, folded=True)
        form.add("max_passes", IntField(set_readings.MAX_PASSES, grouped=True), usual=set_readings.MAX_PASSES,
                 folded=True)
        form.add("seed", IntField(None), usual=None, folded=True)
        form.add_sentence(SEED_TEXT, under="seed")
        form.set_side_heading(NEW_POSTERIOR)
        self._names = NameAndNote("posterior", required=True)
        self.use_names(self._names)
        self.prior_row = form.add_text("prior", "", "", side=True)
        self.kept_block = QWidget()
        self._kept_lines = QVBoxLayout(self.kept_block)
        self._kept_lines.setContentsMargins(0, 0, 0, 0)
        self._kept_lines.setSpacing(design.scaled(design.GAP["head_table"]))
        self.kept_head = style.set_class(QLabel(KEPT_HEAD), cls="head")
        self.kept_head.setFont(fonts.inter("head"))
        self._kept_lines.addWidget(self.kept_head)
        self.kept_block.setVisible(False)
        self._body.insertWidget(self._body.indexOf(self.in_use) + 1, self.kept_block)
        self._build_the_saved()
        self.restore_settings(settings.settings())
        self._apply_view("training")
        self.refresh_local_gates()

    def _build_the_saved(self) -> None:
        """The saved view's list of set posteriors and its block that averages saved trainings, after the form."""
        self.saved_block = QWidget()
        lines = QVBoxLayout(self.saved_block)
        lines.setContentsMargins(0, 0, 0, 0)
        lines.setSpacing(design.scaled(design.GAP["head_table"]))
        head = style.set_class(QLabel(SAVED_HEAD), cls="head")
        head.setFont(fonts.inter("head"))
        self.saved_count = style.set_class(QLabel(""), cls="quiet")
        lines.addWidget(head)
        lines.addWidget(self.saved_count)
        self.saved_table = RuleTable([Column(SAVED_COLUMNS[0], "fit", wrap=True), Column(SAVED_COLUMNS[1], "fit"),
                                      Column(SAVED_COLUMNS[2], "fit"), Column(SAVED_COLUMNS[3], "fit", wrap=True),
                                      Column(SAVED_COLUMNS[4])])
        self.saved_table.view.selectionModel().selectionChanged.connect(self._table_selected)
        lines.addWidget(self.saved_table)
        self.average_block = QWidget()
        rows = QVBoxLayout(self.average_block)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(design.scaled(design.GAP["field_message"]))
        head = style.set_class(QLabel(AVERAGE_HEAD), cls="head")
        head.setFont(fonts.inter("head"))
        rows.addWidget(head)
        self._average_lines = QVBoxLayout()
        self._average_lines.setContentsMargins(0, 0, 0, 0)
        rows.addLayout(self._average_lines)
        self.average_boxes: list = []        # (its posterior's id, its box), newest first
        self.average_none = style.set_class(WrappedWords(), cls="quiet")
        rows.addWidget(self.average_none)
        self.average_text = style.set_class(WrappedWords(), cls="quiet")
        self.average_text.setText(AVERAGE_TEXT)
        rows.addWidget(self.average_text)
        name_row = QHBoxLayout()
        name_row.setContentsMargins(0, 0, 0, 0)
        name_row.addWidget(QLabel(AVERAGE_NAME))
        self.average_name = QLineEdit()
        name_row.addWidget(self.average_name, 1)
        rows.addLayout(name_row)
        press_row = QHBoxLayout()
        press_row.setContentsMargins(0, 0, 0, 0)
        self.average_ticked = QLabel(AVERAGE_TICKED.format(0))
        self.average_button = QPushButton(AVERAGE_WORDS)
        self.average_button.clicked.connect(self.average_pressed)
        press_row.addWidget(self.average_ticked)
        press_row.addWidget(self.average_button)
        press_row.addStretch(1)
        rows.addLayout(press_row)
        self.average_said = style.set_class(WrappedWords(), cls="quiet")
        self.average_said.setVisible(False)
        rows.addWidget(self.average_said)
        at = self._body.indexOf(self.form) + 1
        self._body.insertWidget(at, self.saved_block)
        self._body.insertWidget(at + 1, self.average_block)

    # ── what the step holds ──
    def _held(self) -> tuple:
        """The configuration and the prior a training is made with, or ``(None, None)``: the one is held only with the
        other, and a session that holds one alone holds nothing a training can be made with."""
        session = getattr(self._screen, "session", None)
        cfg, prior = getattr(session, "cfg", None), getattr(session, "inf_prior", None)
        return (cfg, prior) if cfg is not None and prior is not None else (None, None)

    def _draft(self):
        return getattr(getattr(self._screen, "session", None), "draft", None)

    def _typed(self) -> bool:
        """Whether step 1 holds a typed model (``set_models.is_typed``), which a training on sets of recordings trains;
        False for a model the registry does not hold, and with nothing held."""
        from core.SBI import set_models
        return set_models.is_typed(getattr(self._draft(), "model", None))

    def _trains(self) -> bool:
        """Whether step 1 holds a draft the step trains: a typed model, for an experiment."""
        experiment = getattr(self._draft(), "experiment", "")
        return self._typed() and isinstance(experiment, str) and bool(experiment)

    def _unlisted_model(self) -> str:
        """The model step 1 holds, as a sentence names it, when it is not a typed model the registry holds, so that the
        step trains and loads nothing for it; "" for a typed model and with nothing held."""
        draft = self._draft()
        return "" if draft is None or self._typed() else model_label(getattr(draft, "model", ""))

    def _listed(self, summary) -> bool:
        """Whether the list of saved posteriors offers ``summary``: a set posterior of the model in use (every set
        posterior before the first reading, so that the one remembered is put back)."""
        return summary.mode == "sets" and (self._saved_ids is None or summary.id in self._saved_ids)

    # ── what a page answers ──
    def main_words(self) -> str:
        return LOAD_POSTERIOR_WORDS if self.view == "load" else START_WORDS

    def nothing_to_apply(self) -> bool:
        """The load view holds the posterior selected: a load would change nothing."""
        return (self.view == "load" and getattr(self.session, "posterior", None) is not None
                and not any(row.changed() for row in self.selection_rows()))

    def selection_rows(self) -> tuple:
        """In the load view, the saved posterior selected, against the posterior held."""
        if self.view != "load":
            return ()
        posterior = getattr(self.session, "posterior", None)
        return (SelectionRow("posterior", lambda: held_value(posterior, "id"), self.post_picker.key,
                             self._posterior_words),)

    def _posterior_words(self, value) -> str:
        found = self.post_picker.combo.findData(value)
        if found >= 0:
            return self.post_picker.combo.itemText(found)
        return record_words.label_of(getattr(self.session, "posterior", None)) or str(value)

    def plan_fields(self) -> dict:
        return {key: self.form.rows[key] for key in _SIZES}

    def plan_read(self, applied: bool) -> dict:
        """What a training reads of this step's form: its sizes. A load reads none of them."""
        if applied or self.view == "load":
            return {}
        return {key: self.form.rows[key].value() for key in _SIZES}

    def in_use_words(self) -> tuple:
        posterior = getattr(self.session, "posterior", None)
        if posterior is None:
            return "", NO_POSTERIOR_SETS_TEXT
        manifest = getattr(posterior, "manifest", None)
        parents = getattr(manifest, "parents", None)
        prior = self._held()[1]
        trained_with = parents.get("prior") if isinstance(parents, dict) else None
        named = ""
        if prior is not None and trained_with is not None and trained_with == getattr(prior, "id", None):
            named = getattr(prior, "name", None) or record_words.label_of(prior)
        return set_posterior_in_use(record_words.label_of(posterior), set_readings.posterior_kind(manifest),
                                    set_readings.experiment_of(manifest), named)

    def problems(self) -> dict:
        """Every rule the form breaks now, by field key in the order a press reads them: the line under the field, built
        from its row's label, and what the press says, the same with the value it found. A blank seed is a choice. The
        load view says none of them: its facts are its own."""
        found = {}
        for key in _TRAINING_ROWS:
            problem = self._row_problem(key)
            if problem is not None:
                found[key] = problem
        return found

    def _row_problem(self, key: str) -> "tuple[str, str] | None":
        """The rule the row ``key`` breaks now, as ``problems`` gives it; None for none."""
        row = self.form.rows[key]
        if key == "wall_s":
            reading = row.reading()
            return None if reading is None else (reading, reading)
        if key == "seed":
            if not row.widget.text().strip():
                return None
            reading = row.reading()
            if reading is not None:
                return reading, reading
            try:
                rng.require_seed(row.value())
            except Refusal:
                line = f"{row.label_text()} must be a whole number from 0 to {rng.SEED_MAX:,}."
                return line, f"{line[:-1]}; got {row.widget.text().strip()}."
            return None
        return set_row_problem(key, row.value(), label=row.label_text(), reading=row.reading())

    def facts_from_form(self) -> tuple:
        """The facts of the step as the form, the session and the last reading stand: the rules under their fields and
        what stands under them; the prior and the experiment the training uses, and what the experiment's frames do with
        that prior; how long its trainings may take; the
        memory limit; the files under the model's folder not committed; the other steps' changes not applied; the name
        and the note. In the load view, the saved posterior selected as the last
        reading read it, against the prior and the experiment in use."""
        if self.view == "load":
            return self._load_facts()
        found = self.problems()
        for key, row in self.form.rows.items():
            if row.widget is None or key in ("name", "note", "posterior"):
                continue
            if key in found:
                row.set_line("err", found[key][0])
            else:
                row.set_line("", "")
            row.set_origin(KEPT if row.kept else "")
        cfg, prior = self._held()
        rows = self.form.rows
        prior_words = experiment_words = ""
        if prior is not None:
            count = len(getattr(cfg, "params_dict", None) or {}) + len(getattr(cfg, "rescale_params", None) or {})
            prior_words = SET_PRIOR_TEXT.format(getattr(prior, "name", None) or record_words.label_of(prior),
                                                format(count, ","))
        read = self._experiment
        if read is not None:
            experiment_words = SET_EXPERIMENT_TEXT.format(read.name, family_words(
                read.family, read.frame_interval, several=set_models.has_several_drives(getattr(cfg, "model", None))))
        total = "" if found.keys() & {"trainings", "wall_s"} else set_total_words(rows["trainings"].value(),
                                                                                  rows["wall_s"].value())
        field_facts = [Fact("err", line, SETTING_BLOCKS) for line, _said in found.values()]
        names = [fact for fact in (self._names.name_fact(), self._names.note_fact()) if fact]
        unlisted = self._unlisted_model()
        too_slow, screened = self._at_its_frames(cfg, prior)
        return set_training_facts(needs_prior=prior is None, unlisted=unlisted, too_slow=too_slow, screened=screened,
                                  needs_experiment=not unlisted and not self._trains(),
                                  experiment_error=self._experiment_error, prior=prior_words,
                                  experiment=experiment_words, total=total,
                                  memory=limit_words(memory_limit_in_force()), uncommitted=self._uncommitted,
                                  others_pending=self._others_pending(), name_facts=names,
                                  field_facts=field_facts, plan_lines=self.plan_lines())

    def _at_its_frames(self, cfg, prior) -> tuple:
        """What the frame interval of the experiment the training uses does with the prior in use: that the model, over the
        ranges in use, is too slow to simulate at it, and that the prior was screened at another, each "" where it is not
        so. The configuration in use may be at other frames, those of the experiment as it was when the prior was loaded:
        its longest time scale is taken in seconds."""
        if self._experiment is None or prior is None:
            return "", ""
        interval = self._experiment.frame_interval
        try:
            longest = cfg.frame_interval * cfg.t_scale_bounds[1] / cfg.dt_exp
            return (frame_steps.too_slow(longest, interval),
                    frame_steps.other_interval(frame_steps.screened_at(prior.manifest), interval, "The prior in use"))
        except Exception:                    # noqa: BLE001 -- what a session holds may be anything
            return "", ""

    def _load_facts(self) -> tuple:
        """The facts of the load view: what blocks a load, the prior the posterior selected was trained with against the
        prior in use, the experiment it was trained for against step 1's, and what the pass rule said of it, as the
        last reading read its record; then, as Attention, each record that reading could not read."""
        for key, row in self.form.rows.items():
            if row.widget is not None and key not in ("name", "note"):
                row.set_origin(KEPT if row.kept else "")
        prior = self._held()[1]
        record = self._record if self._record.get("key") == self.post_picker.key() else {}
        facts = load_facts(unlisted=self._unlisted_model(), needs_prior=prior is None,
                           chosen=bool(self.post_picker.key()),
                           saved=self.post_picker.has_entries(), error=record.get("error", ""),
                           record_model=record.get("model"), model=getattr(self._held()[0], "model", None),
                           trained_with=record.get("trained_with"), trained_with_label=record.get("prior_label", ""),
                           in_use=getattr(prior, "id", None),
                           in_use_label=getattr(prior, "name", None) or record_words.label_of(prior),
                           others_pending=self._others_pending(), plan_lines=self.plan_lines())
        if record.get("sets") and not record.get("error"):
            more = []
            held = getattr(self._draft(), "experiment", "")
            trained_for = record.get("experiment", "")
            if trained_for and held:
                more.append(Fact("info", FOR_EXPERIMENT_TEXT.format(trained_for)) if trained_for == held
                            else Fact("warn", OTHER_EXPERIMENT_TEXT.format(trained_for, held)))
            more.append(Fact("info", self._rule_words(record.get("rule"))))
            facts = (*facts, *more)
        return (*facts, *(Fact("warn", said) for said in self._unread))

    def _rule_words(self, reading) -> str:
        """What the pass rule said of a posterior, in a sentence of the load view, with when its newest deciding record
        was made."""
        if reading is None or reading.of == 0:
            return RULE_NONE_TEXT if reading is None else RULE_NOWHERE[reading.words]
        created = {m.id: str(m.created) for m in self._rules}
        moments = [created[one.record] for one in reading.designs if one.deciding and one.record in created]
        made = _made(max(moments)) if moments else ""
        if reading.narrowed:
            return RULE_ROUND_TEXT.format("passed" if reading.passed else "failed", made)
        designs = len([one for one in reading.designs if one.deciding])
        if reading.passed == designs:
            return RULE_PASSED_TEXT.format(designs, made)
        return RULE_SOME_TEXT.format(reading.passed, designs, made)

    # ── the reading of the disk ──
    def read_disk(self) -> None:
        """What the run history and the kept trainings offer, and what the checks need, each read by the screen; in the
        load view the saved posteriors and what the pass rule said of each; else the experiment step 1 holds and the
        files under the model's folder git does not hold as committed. The reading after the typing stops reads neither
        what is offered nor what the checks need, nor git, and in the load view, once it is listed, no list: typing makes
        no record and no file, and the record chosen is said from what the listing read."""
        if not self._lists_wait and self._screen is not None and hasattr(self._screen, "read_offers"):
            self._said_on_row = {}
            self._screen.read_offers()
        if not self._lists_wait and self._screen is not None and hasattr(self._screen, "read_checks"):
            self._screen.read_checks()
        if self.view == "load":
            if self._lists_wait and self._list_read:
                self._read_the_record()
            else:
                self._read_the_saved()
            return
        self._read_the_experiment()
        if not self._lists_wait:
            draft = self._draft()
            self._uncommitted = self.uncommitted_files(config.model_folder(draft.model)) if self._trains() else ()

    def _read_the_experiment(self) -> None:
        """The experiment step 1 holds, read from its file, or why it cannot be read."""
        self._experiment, self._experiment_error = None, ""
        if not self._trains():
            return
        draft = self._draft()
        try:
            self._experiment = draft.read_experiment()
        except Exception as error:           # noqa: BLE001 -- said in "Before you start", never raised
            self._experiment_error = EXPERIMENT_UNREAD_TEXT.format(
                draft.experiment, str(getattr(error, "message", None) or error))

    def _timer_fired(self) -> None:
        """The reading after the typing stops reads no kept training: typing makes none."""
        self._lists_wait = True
        try:
            super()._timer_fired()
        finally:
            self._lists_wait = False

    def _read_the_saved(self) -> None:
        """The saved set posteriors of the model in use, newest first, with their kind, their experiment and what the
        pass rule said of each; the finished single trainings of step 1's experiment that can be averaged; the list of
        saved posteriors read again, keeping the one selected; and its record, as the line under the list says it and
        the load's facts read it. Each kind is listed once, and each record of it read once, from the folder its
        listing names: the posteriors of the model in use, then the pass rule's records of those alone; what the pass
        rule said of each posterior is worked out once, for its row and its facts, a verdict counted only at the
        recordings its designs hold now: those of the sets made from the experiment it was trained for, which its folder
        keeps, or the first training's of an average. What a verdict was read at its own record says, or, for a record of
        an earlier build, an experiment of the model's folder. What cannot be read is said, never raised, record by
        record: a kind that cannot be listed, and each record whose manifest cannot be read, torn when it was listed or
        since; every record that can be read stays listed."""
        store = default_store()
        draft = self._draft()
        self._saved, self._rules, self._unread, self._labels = [], [], [], {}
        if self._trains():
            model = str(getattr(draft, "model", "")).upper()
            listed = self._listing(store, "posterior", POSTERIORS_UNLISTED_TEXT, POSTERIOR_UNREAD_TEXT)
            own = [row for row in listed
                   if row.finished and row.mode == "sets" and str(row.model or "").upper() == model]
            self._saved = sorted((m for m in self._each_read(own, POSTERIOR_UNREAD_TEXT)
                                  if str((m.config or {}).get("model", "")).upper() == model),
                                 key=lambda m: str(m.created), reverse=True)
            ids = {m.id for m in self._saved}
            if ids:
                checks = self._listing(store, "diagnostic", RULES_UNLISTED_TEXT, RULE_UNREAD_TEXT)
                self._rules = self._each_read([row for row in checks if row.complete
                                               and row.variant == set_readings.VARIANT
                                               and (row.parents or {}).get("posterior") in ids], RULE_UNREAD_TEXT)
        self._saved_ids = frozenset(m.id for m in self._saved)
        checked = {(m.parents or {}).get("posterior") for m in self._rules}
        folders = {row.id: row.path for row in own} if checked else {}
        files = set_readings.files_of(config.experiments_folder(model)) if checked else {}
        self._readings = {}
        for m in self._saved:
            narrowed = set_readings.is_narrowed(m)
            sets = set_readings.saved_sets(m, folders) if m.id in checked and not narrowed else ()
            self._readings[m.id] = set_readings.pass_rule_of(self._rules, m.id, narrowed=narrowed, sets=sets,
                                                             files=files)
        self._list_read = True
        self._fill_the_table()
        self._fill_the_average()
        self.post_picker.refresh()
        self._select_in_table(self.post_picker.key())
        self._read_the_record()

    def _listing(self, store, kind: str, unlisted: str, torn: str) -> list:
        """The store's listing of ``kind``; empty when it cannot be listed, which is said (``unlisted``), and each
        folder it lists whose manifest cannot be read said too (``torn``): one that holds none is a record being
        written or left unfinished by a run, not one that cannot be read."""
        try:
            rows = store.list(kind)
        except Exception as error:           # noqa: BLE001 -- a kind that cannot be listed is said, never raised
            self._unread.append(unlisted.format(_why(error)))
            return []
        self._unread.extend(torn.format(row.dir_name, row.reason) for row in rows
                            if not row.complete and row.reason != NO_MANIFEST_REASON)
        return rows

    def _each_read(self, rows, torn: str) -> list:
        """The manifest of each record of ``rows``, read once from its folder; one that cannot be read is left out and
        said (``torn``), and the others are kept."""
        found = []
        for row in rows:
            try:
                found.append(saved_manifest(row))
            except Exception as error:       # noqa: BLE001 -- a record that cannot be read is said, never raised
                self._unread.append(torn.format(row.dir_name, _why(error)))
        return found

    def _fill_the_table(self) -> None:
        rows = []
        for m in self._saved:
            reading = self._readings[m.id]
            rows.append([TextCell(_label_of("posterior", m), elide="middle"), TextCell(_made(m.created)),
                         TextCell(set_readings.posterior_kind(m)), TextCell(set_readings.experiment_of(m)),
                         TextCell(reading.words)])
        self._table_moves = True
        try:
            self.saved_table.set_rows(rows)
        finally:
            self._table_moves = False
        self.saved_count.setText(SAVED_COUNT_TEXT.format(len(rows)))

    def averageable(self) -> list:
        """The saved trainings the saved view offers to average, newest first: finished single trainings, neither
        averages nor narrowed, of the experiment step 1 holds."""
        held = getattr(self._draft(), "experiment", "")
        return [m for m in self._saved if set_readings.posterior_kind(m) == set_readings.ONE_TRAINING
                and set_readings.experiment_of(m) == held]

    def _fill_the_average(self) -> None:
        """One box for each training that can be averaged, ticked as it was when it stays offered."""
        ticked = {ident for ident, box in self.average_boxes if box.isChecked()}
        for _ident, box in self.average_boxes:
            box.hide()
            self._average_lines.removeWidget(box)
            box.deleteLater()
        self.average_boxes = []
        for m in self.averageable():
            passes = ((m.body or {}).get("training") or {}).get("passes")
            box = QCheckBox(AVERAGE_ROW.format(_label_of("posterior", m), _made(m.created),
                                               set_readings.experiment_of(m),
                                               texts.number_text(passes) if type(passes) is int else "?"))
            box.setChecked(m.id in ticked)
            box.toggled.connect(self._average_ticked)
            self._average_lines.addWidget(box)
            self.average_boxes.append((m.id, box))
        held = getattr(self._draft(), "experiment", "")
        self.average_none.setText(AVERAGE_NONE_TEXT.format(held))
        self.average_none.setVisible(not self.average_boxes)
        self._average_ticked()
        self._a_stop_joined()

    def ticked(self) -> list:
        """The ids of the trainings ticked to average, in the list's order."""
        return [ident for ident, box in self.average_boxes if box.isChecked()]

    def _average_ticked(self, *_args) -> None:
        count = len(self.ticked())
        self.average_ticked.setText(AVERAGE_TICKED.format(count))
        self.average_button.setEnabled(set_readings.FEWEST_AVERAGED <= count <= set_readings.MOST_TRAININGS
                                       and not controller().is_live() and self._held()[0] is not None)

    def _select_in_table(self, ident: str) -> None:
        at = next((index for index, m in enumerate(self._saved) if m.id == ident), None)
        self._table_moves = True
        try:
            self.saved_table.select_row(at)
        finally:
            self._table_moves = False

    def _table_selected(self, *_args) -> None:
        """A row of the table selected: the list of saved posteriors moves to it."""
        if self._table_moves:
            return
        at = self.saved_table.selected_row()
        if at is None or not 0 <= at < len(self._saved):
            return
        self._table_moves = True
        try:
            self.post_picker.restore_key(self._saved[at].id)
        finally:
            self._table_moves = False
        self._edited()

    def _picker_moved(self, *_args) -> None:
        """The list of saved posteriors moved: the table selects the same posterior."""
        if not self._table_moves:
            self._select_in_table(self.post_picker.key())

    def _read_the_record(self) -> None:
        """The record of the saved posterior selected, as the line under the list says it and the load's facts read it:
        when it was made and for which model, its kind and the experiment it was trained for, the prior it was trained
        with by its label, from a narrowing round the observation it was narrowed around, and what the pass rule said
        of it: a record listed is taken as the listing read it, and the prior and the observation are each read once
        since the list was. What cannot be read is said, never raised."""
        key = self.post_picker.key()
        self._record = {"key": key}
        self.posterior_line.set_text("")
        self.posterior_line.setVisible(False)
        if not key:
            return
        store = default_store()
        try:
            manifest = next((m for m in self._saved if m.id == key), None) or store.get("posterior", key)
            dict(manifest.body)                  # a record whose body is no mapping cannot be read
        except Exception as error:           # noqa: BLE001 -- a record that cannot be read is said, not raised
            self._record["error"] = f"The posterior cannot be read: {type(error).__name__}: {error}"
            return
        parents, made_for = dict(manifest.parents or {}), dict(manifest.config or {})
        record = self._record
        record.update(model=made_for.get("model"), trained_with=parents.get("prior"),
                      label=_label_of("posterior", manifest), prior_label="", observation="",
                      sets=set_readings.is_sets(manifest), narrowed=set_readings.is_narrowed(manifest))
        for kind, ref, slot in (("prior", parents.get("prior"), "prior_label"),
                                ("observation", parents.get("observation") if record["narrowed"] else None,
                                 "observation")):
            if ref:
                if (kind, ref) not in self._labels:
                    try:
                        self._labels[(kind, ref)] = _label_of(kind, store.get(kind, ref))
                    except Exception:        # noqa: BLE001 -- a record no longer in Records is said so
                        pass
                record[slot] = self._labels.get((kind, ref), "")
        record["experiment"] = set_readings.experiment_of(manifest)
        record["rule"] = (self._readings.get(key)
                          or set_readings.pass_rule_of(self._rules, key, narrowed=record["narrowed"]))
        made, kind = _made(manifest.created), set_readings.posterior_kind(manifest)
        trained_for = record["experiment"] or "unknown"
        self.posterior_line.set_text(SAVED_LINE.format(made, kind, trained_for) if made
                                     else SAVED_LINE_UNDATED.format(kind, trained_for))
        self.posterior_line.setVisible(True)

    def kept_offers(self) -> tuple:
        """The kept trainings and the averages to continue the list shows, as the screen last read them, newest first:
        a narrowing round's, kept or an average to continue, standing on its own page."""
        return tuple(offer for offer in (getattr(self._screen, "offers", tuple)() or ())
                     if offer.kind in ("resume", "average") and offer.step == "training")

    def redraw(self) -> None:
        """What every page draws, then the list of kept trainings as last read."""
        super().redraw()
        self._draw_the_kept()

    def _draw_the_kept(self) -> None:
        """One row for each kept training or average to continue: its headline, what it says, why it cannot be taken up,
        then its button ("Resume" or "Continue") and "Delete" for a kept training; one a live run of this window trains
        reads "running" and offers nothing. Reads nothing; rows made again only when the list's offers change, and the
        Tab key's order then with them."""
        offers, live = self.kept_offers(), controller().is_live()
        kwargs = (getattr(getattr(controller().model, "spec", None), "kwargs", None) or {}) if live else {}
        training = {kwargs.get("resume_fit"), kwargs.get("continue_after")} - {None}
        if [offer for offer, _parts in self._kept_rows] != list(offers):
            for _offer, parts in self._kept_rows:
                # Hidden and taken out of the list, never set loose: a row set loose stands in no window, and the
                # keyboard could be handed on to its buttons until it is deleted.
                parts["row"].hide()
                self._kept_lines.removeWidget(parts["row"])
                parts["row"].deleteLater()
            self._kept_rows = [(offer, self._kept_row(offer)) for offer in offers]
            for _offer, parts in self._kept_rows:
                self._kept_lines.addWidget(parts["row"])
            self._a_stop_joined()
        for offer, parts in self._kept_rows:
            running = offer.kept in training
            said = self._said_on_row.get(offer.kept, "")
            parts["why"].setText(RUNNING_TEXT if running else said or offer.why_not)
            parts["why"].setVisible(running or bool(said or offer.why_not))
            parts["resume"].setVisible(bool(offer.button) and not running and not said)
            parts["resume"].setEnabled(not live)
            parts["delete"].setVisible(offer.kind == "resume" and not running)
            parts["delete"].setEnabled(not live)
        self.kept_block.setVisible(bool(self._kept_rows))

    def _kept_row(self, offer) -> dict:
        """The widgets of one row of the list."""
        row = QWidget()
        lines = QVBoxLayout(row)
        lines.setContentsMargins(0, 0, 0, 0)
        lines.setSpacing(design.scaled(design.GAP["field_message"]))
        # Every line wraps within the column, inside a long name or path where it must, so that no row widens the page.
        label, sentence = WrappedWords(), WrappedWords()
        why = style.set_class(WrappedWords(), cls="quiet")
        label.setText(offer.headline)
        sentence.setText(offer.sentence)
        parts = {"row": row, "label": label, "sentence": sentence, "why": why}
        for part in (label, sentence, why):
            lines.addWidget(part)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        parts["resume"] = QPushButton(offer.button or RESUME_WORDS)
        press = self.continue_pressed if offer.kind == "average" else self.resume_pressed
        parts["resume"].clicked.connect(lambda _checked=False, ident=offer.kept: press(ident))
        parts["delete"] = QPushButton(DELETE_WORDS)
        parts["delete"].clicked.connect(lambda _checked=False, ident=offer.kept: self.delete_pressed(ident))
        buttons.addWidget(parts["resume"])
        buttons.addWidget(parts["delete"])
        buttons.addStretch(1)
        lines.addLayout(buttons)
        return parts

    def region_stops(self) -> list:
        """The page's own stops, in their order: in the load view the table, each box to average, the average's name
        and its button; then each kept row's two buttons."""
        stops = []
        if self.view == "load":
            stops += [self.saved_table.view, *(box for _ident, box in self.average_boxes), self.average_name,
                      self.average_button]
        for _offer, parts in self._kept_rows:
            stops += [parts["resume"], parts["delete"]]
        return stops

    def delete_pressed(self, ident: str) -> None:
        """"Delete" on a kept training's row: asked first, "Keep it" preselected; deleted from Records, the list read
        again, and the keyboard where the row stood: on the first button of the row now in its place, its "Resume", or
        its "Delete" for a row that offers no Resume, else the row before's, else the step's heading; whatever the row
        said before. A Delete the store refuses is said on the row, and the keyboard stays. Nothing while a run is
        live."""
        if controller().is_live():
            return
        offer = next((offer for offer in self.kept_offers() if offer.kept == ident), None)
        question = questions.delete_kept_question(getattr(offer, "epoch", None))
        if not ask(self, question.title, question.sentence, question.safe, question.other,
                   loses_work=question.loses_work):
            return
        at = next((index for index, (row, _parts) in enumerate(self._kept_rows) if row.kept == ident), 0)
        self._said_on_row.pop(ident, None)      # what the row said before, a refused Resume's, is no refusal of this
        try:
            default_store().delete("fit", ident)
        except Exception as error:           # noqa: BLE001 -- said on the row, as any refusal of the store is
            self._said_on_row[ident] = str(getattr(error, "message", None) or error)
        self._screen.read_offers()
        if ident not in self._said_on_row:
            # A turn later: the rows the reading made again come into sight first.
            QTimer.singleShot(0, self, lambda: self._keyboard_after_delete(at))

    def _keyboard_after_delete(self, at: int) -> None:
        """The keyboard after a row's training was deleted, the row at ``at`` gone: where it stood in the list, on the
        first button of the row now in its place (its "Resume", or its "Delete" for a row that offers no Resume), else
        on the first button of the row before, else on the step's heading."""
        for index in (at, at - 1):
            if 0 <= index < len(self._kept_rows):
                parts = self._kept_rows[index][1]
                for button in (parts["resume"], parts["delete"]):
                    if not button.isHidden() and button.isEnabled():
                        button.setFocus(Qt.OtherFocusReason)
                        return
        self.help_button.setFocus(Qt.OtherFocusReason)

    def resume_pressed(self, ident: str) -> None:
        """"Resume" on a kept training's row: the screen's Resume, the same as Home's and a past view's."""
        self._screen.resume_kept(ident)

    def say_on_row(self, ident: str, sentence: str) -> None:
        """Say ``sentence`` on the kept training's row, in place of its button, until the list is next read."""
        self._said_on_row[ident] = sentence
        self.redraw()

    def _experiment_for_a_run(self):
        """The experiment step 1 holds, read from its file now, for a run's call: a refusal under the experiment when
        step 1 holds none or it cannot be read."""
        draft = self._draft()
        if not self._trains():
            raise Refusal("Apply a model and an experiment for training in step 1 first.", field="experiment")
        return draft.read_experiment()

    def resume_set(self, kept, name: str = "") -> bool:
        """Resume the kept set training ``kept`` with what steps 1 and 2 hold: the averaged training handed every setting
        its record holds, its place in an average among them, and the name asked for when its record holds none. True
        when its run was started; a refusal of the experiment said on its row."""
        cfg, prior = self._held()
        if prior is None or controller().is_live():
            return False
        try:
            experiment = self._experiment_for_a_run()
        except Refusal as refused:
            self.say_on_row(kept.id, str(refused))
            return False
        from core.SBI import set_average
        call = set_resume_call(kept)
        if name:
            call["name"] = name
        self._resuming, self._last_resumed = kept, kept.id
        try:
            return self.dispatch(set_average.train_averaged_sets, cfg, prior, experiment, device="cuda",
                                 if_name_taken="unnamed", on_result=self._on_posterior, **call)
        finally:
            self._resuming = None

    def continue_pressed(self, ident: str) -> bool:
        """"Continue" on an averaged training's average begun and not finished: its last finished training's record read
        again; what stops it (step 1's model or experiment, step 2's prior) said on its row; then the averaged training
        continued after it (``continue_an_average``, the Narrowing round step's Continue too). A narrowing round's is
        continued on the Narrowing round step, whose list holds it: handed one, this page starts nothing and says so on
        its row. True when its run was started."""
        cfg, prior = self._held()
        return continue_an_average(self, ident, cfg=cfg, prior=prior, otherwise=self._continue_the_average)

    def _continue_the_average(self, manifest) -> bool:
        """An averaged training continued after its last finished training, ``manifest``, with the experiment step 1
        holds, read from its file now; a file that cannot be read said on its row. True when its run was started."""
        from core.SBI import set_average
        cfg, prior = self._held()
        try:
            experiment = self._experiment_for_a_run()
        except Exception as error:           # noqa: BLE001 -- a file that cannot be read is said on the row
            self.say_on_row(manifest.id, str(getattr(error, "message", None) or error))
            return False
        return self.dispatch(set_average.train_averaged_sets, cfg, prior, experiment, device="cuda",
                             if_name_taken="unnamed", on_result=self._on_posterior, **set_continue_call(manifest))

    # ── the views ──
    def show_view(self, view: str) -> None:
        """Show "training", a training to set up and start, or "load", a saved posterior to load: each its rows and its
        main button, its facts read once the choice has settled."""
        self._apply_view(view)
        self._edited()

    def _apply_view(self, view: str) -> None:
        if view not in ("training", "load"):
            raise ValueError(f"no such view of the Training step: {view!r}")
        self.view = view
        self._list_read = False
        load = view == "load"
        self.switch_button.setText(style.access_key(TO_TRAINING if load else TO_LOAD))
        rows = self.form.rows
        rows["posterior"].set_shown(load)
        for key in _TRAINING_ROWS:
            rows[key].set_shown(not load)
        for row in self._names.rows.values():
            row.set_shown(not load)
        self.form.side.setVisible(not load)
        self.names = None if load else self._names
        sets = self._trains() or self._draft() is None
        self.saved_block.setVisible(load and sets)
        self.average_block.setVisible(load and sets)
        # The kept trainings under what the step holds while a training is set up, beside the choice to start one; in
        # the load view after the saved posteriors, which that view is for.
        self._body.removeWidget(self.kept_block)
        after = self.average_block if load else self.in_use
        self._body.insertWidget(self._body.indexOf(after) + 1, self.kept_block)
        self._a_stop_joined()

    def region_after_the_form(self) -> bool:
        """The saved posteriors and the kept trainings stand after the form in the load view."""
        return self.view == "load"

    def _switch(self) -> None:
        self.show_view("training" if self.view == "load" else "load")

    def set_controls_enabled(self, enabled: bool) -> None:
        """A run locks the form, the foot's two buttons, the way between the two views and the average's press."""
        self.switch_button.setEnabled(enabled)
        super().set_controls_enabled(enabled)
        self._average_ticked()

    # ── the press ──
    def _read_knobs(self) -> dict:
        """The settings the averaged training is handed, read through the rules: the first broken is refused, and
        nothing changes. The seed only when one is typed."""
        for key, (_line, said) in self.problems().items():
            raise Refusal(said, field=key)
        rows = self.form.rows
        knobs = {key: rows[key].value() for key in _SIZES}
        seed = rows["seed"].value()
        if seed is not None:
            knobs["seed"] = seed
        return knobs

    def main_pressed(self) -> None:
        """Start the averaged training on the configuration and the prior held, for the experiment step 1 holds, or load
        the posterior selected: nothing is held anew until the run returns its posterior. The trainings and the time for
        each are remembered once a training has started."""
        if self.view == "load":
            self._load()
            return
        cfg, prior = self._held()
        if prior is None or not self._trains():
            return                               # the facts say why, and the button is greyed with them
        try:
            knobs = self._read_knobs()
            experiment = self._experiment_for_a_run()
        except Refusal as refused:
            self._refusal(refused)
            return
        self._start(knobs, experiment)

    def _start(self, knobs: dict, experiment) -> bool:
        """Start the averaged training on the configuration and the prior held, for ``experiment``, with ``knobs`` and
        the statistic sets and the learned part step 1 holds; once it has started, the name and the note it was handed
        are kept, and the trainings and the time for each remembered."""
        from core.SBI import set_average
        cfg, prior = self._held()
        draft = self._draft()
        handed = (self._names.name_value(), self._names.note_value())
        started = self.dispatch(set_average.train_averaged_sets, cfg, prior, experiment, sets=draft.sets,
                                learned=draft.learned, device="cuda", name=handed[0], note=handed[1],
                                if_name_taken="unnamed", on_result=self._on_posterior, **knobs)
        if started:
            self._handed = handed
            put_many([(TRAININGS_KEY, str(knobs["trainings"])), (WALL_S_KEY, repr(float(knobs["wall_s"])))]
                     + self._screen.last_used(getattr(draft, "model", None)))
        return started

    def _load(self) -> bool:
        """Load the saved posterior selected with the configuration held, as the set path reads it, asked first when it
        comes from a narrowing round, the consent then handed for this load alone. True when its run was started."""
        cfg, prior = self._held()
        key = self.post_picker.key()
        if prior is None or not key or not self._typed():
            return False
        accept = Accept()
        record = self._record if self._record.get("key") == key else {}
        if record.get("narrowed"):
            title, sentence, beneath, other = narrowed_question(record.get("label", key), record.get("observation", ""))
            if not ask(self, title, sentence, CANCEL, other, beneath=beneath):
                return False
            accept = Accept(truncated=True)
        from core.SBI import set_records
        return self.dispatch(set_records.load_set_posterior, default_store(), cfg, key, accept=accept,
                             on_result=self._on_posterior)

    def load_record(self, ref: str) -> bool:
        """Load the saved posterior ``ref`` as "Load this posterior" does, for a caller of the window's own: the load
        view shown and read, so that the list holds a record saved since by another program, ``ref`` selected, the
        facts read, and the load started unless they block it, asking first when it comes from a narrowing round. True
        when its run was started. While a run is live it changes nothing: neither the view, nor the list, nor what is
        held."""
        if controller().is_live():
            return False
        self._by_keyboard = False                # no key pressed this load
        self.show_view("load")
        self.read_facts()
        self.post_picker.restore_key(ref)
        self.read_facts()
        if self.post_picker.key() != ref or not self.foot.main_button.isEnabled():
            return False
        return self._load()

    def average_pressed(self) -> bool:
        """"Average these": the trainings ticked averaged into a posterior of their own, under the name typed, with the
        configuration held. True when its run was started."""
        cfg = self._held()[0]
        ids = self.ticked()
        if cfg is None or controller().is_live() or not (
                set_readings.FEWEST_AVERAGED <= len(ids) <= set_readings.MOST_TRAININGS):
            return False
        from core.SBI import set_average
        self.average_said.setVisible(False)
        self._averaging = True
        started = self.dispatch(set_average.average_sets, cfg, ids, name=self.average_name.text().strip(), note="",
                                on_result=self._on_posterior)
        if not started:
            self._averaging = False
        return started

    def _refusal(self, exc) -> None:
        """A refusal, as every page tells one; but one of a Resume or a Continue is said on its row, and one of the
        average of saved trainings under its press."""
        field = getattr(exc, "field", None)
        said = str(getattr(exc, "message", None) or exc)
        if self._averaging:
            self._averaging = False
            self.average_said.setText(said)
            self.average_said.setVisible(True)
            return
        if field in ("resume_fit", "continue_after") and self._last_resumed:
            self._screen.read_offers()
            self.say_on_row(self._last_resumed, said)
            return
        super()._refusal(exc)

    def expected(self) -> None:
        """The epochs a training started now is expected to run: none, since a training on sets of recordings is bound
        by its time and its passes, and the timing check gives its estimate. Reads nothing."""
        return None

    def run_spec(self, fn, *args, **kwargs) -> RunSpec:
        """An averaged training (started, resumed or continued), tried again by the window after the graphics card ran
        out of memory, writing its posterior and keeping its fit after every pass, with the plan in use and the
        settings it was started with; the average of saved trainings, which writes a posterior; or a posterior's load,
        which writes nothing, keeps no file and stops without a question. A narrowing round, a round of an average
        continued among them, is the Narrowing round step's run, never this page's."""
        averaging, records = _engine("set_average"), _engine("set_records")
        if averaging is not None and fn is getattr(averaging, "train_averaged_sets", None):
            kept = self._resuming
            record = (getattr(kept, "config", None) or {}) if kept is not None else {}
            fresh = kept is None and "continue_after" not in kwargs
            return set_training_spec("Training", _PLACE,
                                     kwargs.get("name") or getattr(kept, "posterior_name", "") or "", STOP_WORDS,
                                     trainings=kwargs.get("trainings") or 1,
                                     wall_s=kwargs.get("wall_s") or record.get("wall_s") or set_readings.WALL_S,
                                     max_passes=kwargs.get("max_passes") or record.get("max_passes")
                                     or set_readings.MAX_PASSES,
                                     plan=(self._screen.plan_entry() if self._screen else None) if fresh else None,
                                     settings=self.settings_entry(kwargs) if fresh else self._kept_settings(kwargs))
        if averaging is not None and fn is getattr(averaging, "average_sets", None):
            return RunSpec("Average", _PLACE, name=kwargs.get("name", ""), stop_button=STOP_AVERAGING,
                           kinds=("posterior",))
        if records is not None and fn is getattr(records, "load_set_posterior", None):
            return RunSpec("Posterior load", _PLACE, stop_button="Stop loading", loads_only=True, keeps_files=False,
                           stop_asks=False)
        return super().run_spec(fn, *args, **kwargs)

    def _kept_settings(self, kwargs: dict) -> dict:
        """What a Resume or a Continue is started with, as its run's history keeps it: what its call names, never the
        forms: the model and the experiment step 1 holds, the prior in use, the kept training or the training it
        continues after, and the sizes its record holds."""
        draft = self._draft()
        prior = self._held()[1]
        return {"model": _plain(getattr(draft, "model", None)), "experiment": _plain(getattr(draft, "experiment", None)),
                "prior": _plain(getattr(prior, "id", None)), "name": _plain(kwargs.get("name", "")),
                "resume_fit": _plain(kwargs.get("resume_fit")), "continue_after": _plain(kwargs.get("continue_after")),
                "rows": [{"step": "training", "name": key, "value": _plain(kwargs[key]), "origin": "kept training"}
                         for key in _SIZES if key in kwargs]}

    def settings_entry(self, kwargs: "dict | None" = None) -> dict:
        """What this training is started with, as its run's history keeps it: names and numbers only. The model, the
        experiment, the statistic sets and the learned part as step 1 holds them, and its units file when it is not the
        model's own, by its path, or the units typed; the prior in use, the name and the note, and one row for each size
        the training reads, with its label, its value, where the value came from, the value the source in use holds for
        it and its usual one."""
        draft = self._draft()
        prior = self._held()[1]
        source = getattr(self._screen, "plan_source", None)
        rows = [{"step": "training", "name": key, "label": row.label_text(), "value": _plain(row.value()),
                 "origin": plans.origin(row, source, kept=row.kept, heading=plans.HEADING_OF[self.step]),
                 "plan": _plain(plans.plan_value(source, plans.HEADING_OF[self.step], key)),
                 "usual": _plain(row.usual())}
                for key, row in ((key, self.form.rows[key]) for key in _SIZES)]
        return {"model": _plain(getattr(draft, "model", None)), "experiment": _plain(getattr(draft, "experiment", None)),
                "sets": _plain(getattr(draft, "sets", None)), "learned": _plain(getattr(draft, "learned", None)),
                "options": {"units_override": _plain(getattr(draft, "units_override", None))},
                "prior": _plain(getattr(prior, "id", None)), "name": self._names.name_value(),
                "note": self._names.note_value(), "seed": _plain((kwargs or {}).get("seed")), "rows": rows}

    def _on_posterior(self, payload) -> None:
        """The run returned its posterior, trained, averaged or loaded, while it is still live: it comes into use, and
        nothing is read until the run has ended."""
        self._made = payload
        self._screen.take_posterior(payload)

    def _run_ended(self, status) -> None:
        """A run has ended. One of this page's that returned its posterior, or any that ended with another posterior
        held than the one the list was last moved to, as a narrowing round's brings one: the list of saved posteriors
        read again and moved to the posterior held, when it is listed, so that the list says what the step holds. After
        a training of this page's, a word when the record came back under another name than the one its call asked for,
        and the name and the note each emptied while it still holds what the call was handed, so that one typed since
        stands; after an average, its name emptied. Then the reading."""
        made, self._made = self._made, None
        averaged, self._averaging = self._averaging, False
        held = getattr(made if made is not None else getattr(self.session, "posterior", None), "id", "") or ""
        if made is not None or (held and held != self._moved_to):
            self.post_picker.refresh()
            if self.post_picker.combo.findData(held) >= 0:
                self.post_picker.restore_key(held)
            self._moved_to = held
        if made is not None and averaged:
            self.average_name.clear()
        elif made is not None and not getattr(status, "loading", False):
            asked = getattr(status, "name", "") or ""
            if asked and getattr(made, "name", "") != asked:
                self.in_use.say(Fact("warn", SAVED_WITHOUT_NAME.format(asked)))
            name, note = self._handed or ("", "")
            if self._names.name_value() == name:
                self._names.name.clear()
                self._names.set_hint("")
            if self._names.note.text().strip() == note:
                self._names.note.clear()
        super()._run_ended(status)

    def refresh_local_gates(self) -> None:
        """What the step holds and what follows from it, the prior a training would use, and the way on to Checks once a
        posterior is in use."""
        prior = self._held()[1]
        self.prior_row.set_value(PRIOR_IN_USE_TEXT.format(getattr(prior, "name", None)
                                                          or record_words.label_of(prior)) if prior is not None else "")
        self.prior_row.set_shown(prior is not None)
        super().refresh_local_gates()
        held = getattr(self.session, "posterior", None) is not None
        self.set_next(GO_TO_CHECKS if held else "", "checks" if held else None)
        self._average_ticked()

    @reported(QWidget.showEvent)
    def showEvent(self, event):
        """Shown again with nothing owed, the page is drawn again, since what the other steps hold may have changed;
        the load view lists the saved posteriors again first, unless a run is live, so that one saved meanwhile by
        another program comes in. Nothing else is read."""
        reads = self.stale
        super().showEvent(event)
        if not reads:
            if self.view == "load" and not controller().is_live():
                self.post_picker.refresh()
            self.redraw()

    # ── what is remembered ──
    def restore_settings(self, qs) -> None:
        """The trainings and the time for each the last training started with, put back in their boxes, never read
        anywhere else, and the set posterior last in use or last checked, which Home's "Continue with these" loads too,
        put back as the list's choice, never loaded; each marked kept from last time until it is touched. A count that is
        no whole number from 1 to the most an average holds, a time that is no positive number of seconds, and a
        posterior no longer listed, are passed over."""
        posterior = settings.get_str(qs, SETS_POSTERIOR_KEY, "")
        self.post_picker.restore_key(posterior)
        self.form.rows["posterior"].kept = bool(posterior) and self.post_picker.key() == posterior
        raw = settings.get_str(qs, TRAININGS_KEY, "").strip()
        try:
            count = int(raw)
        except ValueError:
            count = None
        if count is not None and 1 <= count <= set_readings.MOST_TRAININGS:
            row = self.form.rows["trainings"]
            row.set_value(count)
            row.kept = True
        raw = settings.get_str(qs, WALL_S_KEY, "").strip()
        try:
            seconds = float(raw)
        except ValueError:
            seconds = None
        if seconds is not None and 60 <= seconds < float("inf"):
            row = self.form.rows["wall_s"]
            row.set_value(seconds)
            row.kept = True
