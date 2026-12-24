"""Step 5, Inference: the posterior in use, trained on sets of recordings, run on recordings of one's own or on a cell
simulated now, and each parameter's range said once the run is over.

"Run on" chooses: "Your recordings", a table of recordings grouped by drive (``widgets/recording_groups.py``), the
spontaneous recordings first and a group a drive of one tone or two, each file with its frame interval; or "A simulated
cell", a cell file of the model in use simulated at one of the pass rule's three designs. The drives of the table are
those the posterior in use was trained on, each in its own unit, and until one is in use those of the model step 1 holds.
The lists of saved bench experiments and of cell files stand in the model in use's own folders, and in those of the model
step 1 opens on until a model is in use. Rarely changed: the posterior draws, and the drive's phase at the first frame.
The observation is named, and its name is required: the drives are saved under it as a bench experiment, in the model's
folder of bench experiments, when the inference starts.

With a posterior of several variables in use, "Variables recorded" asks which of them the recordings record, in both
modes: a tick box each, in the experiment's order, all ticked until one is taken off, and a file then holds a column
for each ticked. The engine's own rule refuses, under the row, a set of them the training never drew, and, for a
narrowed posterior, any but those its round's recordings record, which are its usual ones there. The choice belongs
to the variables it was made among, so it outlives a look at another posterior; the ticks are read at the press, and
the run is handed them. With a posterior of one variable the row stands off the page and the run is handed none. The
bench experiment holds every variable of the posterior's experiment whichever are ticked: the observation's record says
which its recordings record.

The box "Frame interval of every recording" is blank at every launch, takes the interval of the experiment the
posterior in use was trained for as it comes into use, the one an inference reads, and fills every file's box. It
follows the posterior only while the table holds no file, and again as soon as a row taken away leaves none, since a
frame interval is a fact of the recording, which its file does not hold: with a file in the table no posterior moves an
interval, and a recording of other frames than the training's is refused. What a person typed there, or in a file's own
box, cleared, or filled from a saved experiment stands whatever posterior follows. The amplitudes open blank. Nothing is
remembered as it is typed: the mode, the table's drives (their kinds and frequencies) and its files, the cell file with
its model, the design, and the variables
recorded with those they were ticked among are remembered once an inference has started with them, and put back at the
next launch; never an amplitude, a frame interval, a name, a note or a consent.

Before it promises an inference, the page's reading builds the table as the run would: each file's frames read, for the
variables ticked, the bench experiment made for the experiment the posterior was trained for and checked as its writer
checks it; a refusal is said under the recording's row, by its place, and stops the start. A refusal of the run itself
marks the row of the recording it names, or the row of the box it names.

A narrowed posterior asks before every inference, "Cancel" preselected; its answer is handed to that run alone.

Once the run is over the page says its result: each parameter's 5 %, median and 95 %, with its true value for a
simulated cell; each recording read against what the training saw, inside or outside, a warning never a stop; and the
predictive check of the observation, a button beneath, which informs. From there the next steps narrow around that
observation or run another inference.

Every run is a stage of the set path, imported as its press starts it, never as the window opens.
"""
import json
import os
from functools import partial

from PySide6.QtCore import QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QPushButton, QRadioButton, QWidget

from core import config, experiments
from core.artifacts import Accept, default_store
from core.Helpers import file_manager, labels
from core.refusals import Refusal
from core.SBI import check_sets

from ... import design, record_words, set_readings, settings, style
from ...chain import variables_of
from ...check_catalogue import DESIGN_KEY, DESIGNS, set_entry
from ...remembered import (SETS_POSTERIOR_KEY, SET_CELL_KEY, SET_CELL_MODEL_KEY, SET_DESIGN_KEY, SET_INFER_MODE_KEY,
                           SET_RECORDINGS_KEY, SET_VARIABLES_KEY, put_many)
from ...run.model import RunSpec
from ...step_facts import (AMPLITUDE_BLANK_TEXT, AMPLITUDES_BLANK_TEXT, ANOTHER_WORDS, BENCH_SAVED_TEXT,
                           BENCH_UNNAMED_TEXT, CANCEL, CELL_BLANK_BLOCKS, CELL_BLOCKS, CELL_DESIGN_TEXT, CELL_FINE_TEXT,
                           CELL_PROBLEM_TEXT, CELL_READS_TEXT, CHECK_OBSERVATION_BENEATH, CHECK_OBSERVATION_NAME,
                           CHECK_OBSERVATION_WORDS, CHOOSE_A_CELL_TEXT, COLUMN_TEXT, COLUMNS_TEXT,
                           check_observation_fact, DESIGN_UNREAD_BLOCKS,
                           design_unread_words, drive_outside, EMPTY_DRIVE_TEXT, FILE_BLANK_TEXT, FREQUENCY_BLANK_TEXT,
                           INTERVAL_BLANK_TEXT, NARROW_WORDS, NO_DRIVE_READ_TEXT,
                           NO_OBSERVATION_WORDS, NO_RECORDING_TEXT, NO_VARIABLE_TEXT, OBSERVATION_KEPT_TEXT,
                           SAVED_AS_RECORDING_TEXT, SAVED_AS_TEXT, SET_INFER_USES_TEXT, TABLE_BLOCKS, TABLE_REFUSED_BLOCKS,
                           UNNAMED_OBSERVATION_TEXT, VARIABLES_BLOCKS, WHICH_DRIVE_TEXT, Fact, left_out_words,
                           length_outside, narrowed_question_words, observation_in_use, parameter_units, recording_kind,
                           recorded_words, recording_readings, set_inference_facts, set_outside, set_result_table,
                           variables_words)
from ...widgets.artifact_picker import ArtifactPicker
from ...widgets.ask import ask
from ...widgets.form import NameAndNote, OtherName, name_trouble
from ...widgets.labeled_inputs import FloatField, IntField
from ...widgets.recording_groups import FramesPending, RecordingGroups, drive_words
from ...widgets.result_region import NextStep
from ...widgets.tick_list import TickList
from .help_text import HELP
from .step_page import StepPage, opening_model

TITLE = "Inference"
SENTENCE = "Runs the posterior in use on recordings and gives the range of each parameter."
#: The row that chooses the mode, and its two answers by the mode each names.
RUN_ON = "Run on"
MODES = (("recordings", "Your recordings"), ("cell", "A simulated cell"))
#: What stands under the box of every recording's frame interval, and under the table.
EVERY_HINT = ("Opens at the interval the posterior in use was trained for, until a file is chosen; fills every file's "
              "box below.")
NUMBERED_TEXT = "Numbered in the order they were made."
#: The saved bench experiments a table can be filled from: the row's label, its list's hint and the button.
BENCH_LABEL = "Fill the drives from a saved experiment"
CHOOSE_BENCH = "Choose a saved bench experiment"
FILL_WORDS = "Fill the table"
#: The cell's row: its list's hint, the link that opens the file, and what stands under it.
CHOOSE_CELL = "Choose a cell file"
TYPED_LABEL = "Edit the values by hand"
CELL_HINT = "The model's own cells, from its cells folder."
CELL_VALUES_TEXT = "The cell's values: {}."
#: Under the design: what it is, and the others offered.
ALSO_TEXT = "Also offered: {}."
RUN_WORDS = "Run inference"
STOP_WORDS = "Stop the inference…"
STOP_CHECK_WORDS = "Stop the check…"
#: What a stop of an inference keeps, said in its question: the observation a stop between its two records leaves, and
#: the bench experiment written before it started.
STOP_KEEPS_TEXT = ("The inference is not kept. An observation it has already written stays in Records, and the "
                   "experiment its drives were saved as stays in the model's folder of bench experiments.")
#: The labels of the two names, the inference's and its observation's.
INFERENCE_NAME = "Name of the inference"
OBSERVATION_NAME = "Name of the observation"
MS, RAD = "ms", "rad"
#: The posterior draws an inference makes unless told otherwise: the set path's own number (a test pins the two).
DRAWS = 1000
# Where the window shows this step's runs: Parameter inference, its step Inference.
_PLACE = ("inference", "infer")
#: The rows each mode shows.
_RECORDING_ROWS = ("frame_interval", "recordings", "bench", "drive_phase")
#: The one of them that is of a drive alone: off the page for a posterior that reads no driven recording.
_DRIVE_ROWS = ("drive_phase",)
_CELL_ROWS = ("cell", "design")
#: The engine's sentence of a refusal that names a recording opens with its place.
_PLACE_OPENS = "Recording "
#: The fields of a refusal of the table of recordings, which names a recording by its place.
_TABLE_FIELDS = ("recording", "recordings", "recording_condition", "recording_length", "recording_interval",
                 "recording_columns", "frame_interval", "experiment")


def recording_place(sentence: str) -> "int | None":
    """The place, from 1, of the recording a refusal's ``sentence`` names, when the sentence opens with it as the
    engine's and the bench experiment's do ("Recording 3 ('a.npy') is …"); None for a sentence that opens otherwise."""
    if not sentence.startswith(_PLACE_OPENS):
        return None
    digits = ""
    for character in sentence[len(_PLACE_OPENS):]:
        if not character.isdigit():
            break
        digits += character
    rest = sentence[len(_PLACE_OPENS) + len(digits):]
    return int(digits) if digits and rest[:1] in (" ", ":", ",", ".") else None


#: How often the page looks for the frames of the table's files while they are read, in milliseconds.
FRAMES_LOOK_MS = 50


def _read_json(qs, key: str):
    """What the settings file holds under ``key`` as JSON; None for nothing, or for a text that is none."""
    try:
        return json.loads(settings.get_str(qs, key, "") or "null")
    except ValueError:
        return None


def _listed(value):
    """``value`` as a run's history keeps it: several values as a list, any other as it is."""
    return list(value) if isinstance(value, tuple) else value


def _is_bench_file(relative: str) -> bool:
    """Whether a file of the folder of bench experiments is one: a JSON file at its top."""
    return relative.lower().endswith(".json") and "/" not in relative and os.sep not in relative


def _read_back_observation(cfg, into: dict, inference) -> None:
    """The observation the inference ``inference`` was made from, read back by the id its record names as the set path
    reads one for ``cfg``, on the inference's run's own thread, into ``into``; nothing when its record names none or
    the reading refuses it."""
    parents = getattr(getattr(inference, "manifest", None), "parents", None)
    ref = parents.get("observation") if isinstance(parents, dict) else None
    if not ref:
        return
    from core.SBI import set_inference
    try:
        into["observation"] = set_inference.load_set_observation(default_store(), cfg, ref)
    except Refusal:
        return


class _Modes(QWidget):
    """The two modes as two buttons side by side, both names in sight: ``value_or_none`` is the mode chosen, by its key,
    and ``changed`` says another was chosen."""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(design.scaled(design.SIZE["row_gap"]))
        self.buttons = {}
        for key, words in MODES:
            button = QRadioButton(words)
            button.toggled.connect(self._toggled)
            row.addWidget(button)
            self.buttons[key] = button
        row.addStretch(1)
        self.buttons[MODES[0][0]].setChecked(True)

    def _toggled(self, on: bool) -> None:
        if on:
            self.changed.emit()

    def value_or_none(self) -> str:
        return next(key for key, button in self.buttons.items() if button.isChecked())

    def set_value(self, key) -> None:
        if key in self.buttons:
            self.buttons[key].setChecked(True)

    setText = set_value

    def text(self) -> str:
        return self.buttons[self.value_or_none()].text()

    def stops(self) -> list:
        return [self.buttons[MODES[0][0]]]


class _Variables(TickList):
    """The variables the recordings record: a tick box for each variable offered (``offer``), by its name. A choice is
    kept by the variables it was made among and by the round's of a narrowed posterior, apart from any other posterior's:
    whenever both are offered again they are ticked as they were left, and offered for the first time the round's are
    ticked, or every one with no round."""

    def __init__(self) -> None:
        super().__init__()
        self._ticked: dict = {}              # by the variables offered and the round's, those ticked
        self._offered = ((), None)           # the variables offered, and the round's among them, None with no round

    def offer(self, names, rounds=None) -> bool:
        """Offer the variables ``names``, for a posterior narrowed by a round of the variables ``rounds`` (None for one
        that is not), each ticked as it was left when both were offered last, the round's, or every one, the first time;
        True when the boxes are others."""
        names = tuple(names)
        offered = (names, None if rounds is None else tuple(rounds))
        if offered == self._offered:
            return False
        others, self._offered = names != self._offered[0], offered
        super().offer([(name, name) for name in names], fresh=self._ticked.get(offered, offered[1] or names), again=True)
        return others

    def _toggled(self, on: bool) -> None:
        self._ticked[self._offered] = self.value_or_none()
        super()._toggled(on)

    def remembered(self) -> dict:
        """What the row is remembered by: the variables offered and those ticked of them for a posterior no round narrowed.
        A narrowed one's are its round's, whatever a person ticks, and say nothing of the next posterior's."""
        names = self._offered[0]
        return {"of": list(names), "recorded": list(self._ticked.get((names, None), names))}

    def restore(self, held) -> None:
        """The choice ``remembered`` gave, held for when its variables are offered; one that cannot be read, or that no
        run can have started with (none ticked, or one that is not among them), is passed over."""
        names, ticked = (held.get("of"), held.get("recorded")) if isinstance(held, dict) else (None, None)
        for one in (names, ticked):
            if not isinstance(one, list) or not one or not all(isinstance(name, str) for name in one) or (
                    len(set(one)) != len(one)):
                return
        if set(ticked) <= set(names):
            self._ticked[(tuple(names), None)] = tuple(name for name in names if name in ticked)


class InferPanel(StepPage):
    """Step 5. The form's rows are read by their field keys: ``infer_mode`` chooses the mode; ``variables``, shown with a
    posterior of several, holds a tick box for each variable the recordings can record; ``frame_interval`` fills every
    file's frame interval; ``recordings`` is the table of recordings grouped by drive (``groups``); ``bench``
    lists the saved bench experiments a table is filled from (``bench_picker``); ``cell`` lists the cell files of the
    model in use (``cell_picker``) and ``design`` the designs a cell is simulated at (``design_list``); ``n_samples``
    and ``drive_phase`` are rarely changed. ``names`` holds the inference's name, the observation's and the note."""

    #: The row a refusal stands under, by its field, where the field names no row of its own.
    ROW_OF = {"recording": "recordings", "recording_condition": "recordings", "recording_length": "recordings",
              "recording_interval": "recordings", "recording_columns": "recordings", "frame_interval": "recordings",
              "experiment": "recordings", "variables_drawn": "variables"}

    def __init__(self, screen, parent=None):
        super().__init__(screen, TITLE, SENTENCE, step="infer", parent=parent)
        self._held_for = None                # what was in use as the page last read: the configuration, the posterior
        self._cell_problems: list = []       # why the cell chosen does not fit the configuration, as the reading found
        self._cell_read = None               # the cell file and the configuration that reading was made for
        self._cell_values = ""               # the cell's values, as the reading read them from its file
        self._design_read: dict = {}         # each design's experiment, or the sentence of why it cannot be read
        self._observation_label = ""         # the observation a narrowed posterior was narrowed around, by its label
        self._table = None                   # what the reading made of the table: (what it read, the refusal or None)
        self._said_for = None                # the variables a press's refusals under the recordings' rows were said of
        self._frames_key = None              # the table, as typed, whose files' frames are being read
        self._frames_look = None             # the timer that looks for them, made at the first reading of a file
        self._remembered: dict = {}          # what the last inference started with, as the settings file gave it back
        self._interval_typed = False         # whether a person set the box of every recording's interval, or cleared it
        self._giving = False                 # whether the page is filling it now, not a person typing in it
        self._cell_looked = False            # whether a reading has listed the cell files of the model in use yet
        self._made = None                    # the inference a run of this page returned, until the run has ended
        self._read_back: dict = {}           # the observation that run made, read back on the run's own thread
        self._handed = None                  # the names and the note this page's last inference was handed
        self._result_of = None               # the posterior and the observation the result on the page stands on
        self._checked = None                 # the predictive check of that observation a run returned, until it ended
        form = self.form
        self.modes = _Modes()
        form.add("infer_mode", self.modes, usual=MODES[0][0], label=RUN_ON)
        self.variables = _Variables()
        form.add("variables", self.variables)
        self.variables_said = form.add_sentence("", under="variables")
        self.every = FloatField(None)
        form.add("frame_interval", self.every, MS)
        form.add_sentence(EVERY_HINT, under="frame_interval")
        self.groups = RecordingGroups()
        form.add_wide("recordings", self.groups)
        form.add_sentence(NUMBERED_TEXT, under="recordings")
        opening = self._opening = opening_model()          # its folders until step 1 applies a model
        self.bench_picker = ArtifactPicker(config.bench_experiments_folder(opening), keep=_is_bench_file,
                                           parent=self, keeps_selection=True, hint=CHOOSE_BENCH)
        bench = form.add("bench", self.bench_picker.combo, label=BENCH_LABEL)
        self.fill_button = QPushButton(FILL_WORDS)
        self.fill_button.clicked.connect(self._fill_pressed)
        bench.add_under(self._beside(self.fill_button))
        # what was said of a saved experiment that could not be read goes once another is chosen
        self.bench_picker.combo.currentIndexChanged.connect(lambda _at: bench.set_line("", ""))
        self.cell_picker = ArtifactPicker(config.cells_folder(opening), parent=self, keeps_selection=True,
                                          hint=CHOOSE_CELL)
        cell = form.add("cell", self.cell_picker.combo, help_text=HELP["cell"])
        self.typed_link = style.set_class(QPushButton(TYPED_LABEL), cls="link")
        self.typed_link.clicked.connect(self._typed_pressed)
        cell.add_under(self._beside(self.typed_link))
        form.add_sentence(CELL_HINT, under="cell")
        self.cell_values = form.add_sentence("", under="cell")
        self.cell_values.setVisible(False)
        self.design_list = QComboBox()
        for name in DESIGNS:
            self.design_list.addItem(set_entry(DESIGN_KEY.format(name)).name, name)
        self.design_list.setCurrentIndex(self.design_list.findData("bench"))
        form.add("design", self.design_list, usual="bench")
        self.design_said = form.add_sentence("", under="design")
        form.add("n_samples", IntField(DRAWS, grouped=True), usual=DRAWS, folded=True, help_text=HELP["n_samples"])
        form.add("drive_phase", FloatField(0.0), RAD, usual=0.0, folded=True)
        self._names = NameAndNote("inference", required=False, label=INFERENCE_NAME,
                                  other=OtherName("observation_name", "observation", OBSERVATION_NAME, True))
        self.use_names(self._names)
        self.check_button = QPushButton(CHECK_OBSERVATION_WORDS)
        self.check_button.clicked.connect(self._check_pressed)
        self.result.add_action(self.check_button, CHECK_OBSERVATION_BENEATH)
        self.check_button.setVisible(False)
        self.restore_settings(settings.settings())
        self.modes.changed.connect(self._mode_changed)
        self.every.textChanged.connect(self._every_changed)
        self.design_list.currentIndexChanged.connect(self.redraw)
        self.cell_picker.combo.currentIndexChanged.connect(self._a_stop_joined)
        # the cell chosen is checked, and the table built as the run would build it, by the page's reading: once the
        # choosing or the typing has stopped, never as it goes
        self.cell_picker.combo.currentIndexChanged.connect(self.read_soon)
        self.groups.changed.connect(self.read_soon)
        self.groups.joined.connect(self._give_the_interval)
        self._show_the_mode()
        self.refresh_local_gates()

    @staticmethod
    def _beside(button: QPushButton) -> QWidget:
        holder = QWidget()
        line = QHBoxLayout(holder)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(button)
        line.addStretch(1)
        return holder

    # ── what is in use ──
    def mode(self) -> str:
        """The mode chosen: "recordings" or "cell"."""
        return self.modes.value_or_none()

    def _held(self) -> tuple:
        """The configuration and the posterior in use, each None when none is held."""
        session = getattr(self._screen, "session", None)
        return getattr(session, "cfg", None), getattr(session, "posterior", None)

    def _set_posterior(self):
        """The posterior in use when it was trained on sets of recordings, else None."""
        posterior = self._held()[1]
        return posterior if posterior is not None and set_readings.is_sets(getattr(posterior, "manifest", None)) else None

    @staticmethod
    def _narrowed_digest(posterior) -> "str | None":
        """The digest of the observation a narrowed posterior was narrowed around; None for one that is not."""
        return getattr(getattr(posterior, "region", None), "observation_digest", None)

    def _narrowed(self, posterior) -> bool:
        return posterior is not None and set_readings.is_narrowed(getattr(posterior, "manifest", None))

    def _model(self) -> "str | None":
        session = getattr(self._screen, "session", None)
        model = (getattr(getattr(session, "draft", None), "model", None)
                 or getattr(getattr(session, "cfg", None), "model", None))
        return model if isinstance(model, str) and model else None

    def _show_the_mode(self) -> None:
        """The rows of the mode chosen on the page, those of the other mode off it."""
        recordings = self.mode() == "recordings"
        for key in _RECORDING_ROWS:
            self.form.rows[key].set_shown(recordings and (key not in _DRIVE_ROWS or self.groups.takes_drives()))
        for key in _CELL_ROWS:
            self.form.rows[key].set_shown(not recordings)

    def _mode_changed(self) -> None:
        self._show_the_mode()
        self._a_stop_joined()
        self.redraw()

    # ── the variables the recordings record ──
    def _show_the_variables(self) -> None:
        """The row of the variables recorded as the posterior in use stands: its experiment's variables, when it was
        trained on several, every one usual, or, for a narrowed posterior, its round's, which the row opens on; off the
        page with any other, or none, what was ticked kept for when they are offered again."""
        posterior = self._set_posterior()
        names = variables_of(posterior)
        row = self.form.rows["variables"]
        row.set_shown(len(names) > 1)
        if row.is_shown():
            rounds = tuple(getattr(getattr(posterior, "region", None), "variables", None) or ()) or None
            row.set_usual(rounds or names)
            if self.variables.offer(names, rounds):
                self._a_stop_joined()

    def _show_the_drives(self) -> None:
        """The drives the table offers, each in its own unit: those the posterior in use was trained on, and with none in
        use those of the model step 1 holds, or, as last read, opens on while it holds none. Reads nothing."""
        from core.SBI import set_models
        experiment = getattr(self._set_posterior(), "experiment", None)
        model = getattr(experiment, "model", None) or self._model() or self._opening or None
        self.groups.set_drives(set_models.drives_of(model, experiment), model=model or "",
                               several=set_models.has_several_drives(model), trained=experiment is not None)

    def _give_the_interval(self) -> None:
        """The box of every recording's frame interval filled with that of the experiment the posterior in use was trained
        for, while no person has set it and the table holds no file: a recording's interval is its own, and no choice
        of a posterior changes it."""
        interval = getattr(getattr(self._set_posterior(), "experiment", None), "frame_interval", None)
        if not isinstance(interval, float) or self._interval_typed or self.groups.holds_a_file():
            return
        self._giving = True
        try:
            self.every.setText(f"{interval * 1000.0:g}")
        finally:
            self._giving = False

    def _every_changed(self, text: str) -> None:
        """The box of every recording's frame interval changed: set by a person, it fills every file's box, and the page
        fills it no more; filled by the page, those no person set."""
        if self._giving:
            self.groups.open_intervals(text)
        else:
            self._interval_typed = True
            self.groups.fill_intervals(text)

    def _ticked(self) -> "tuple | None":
        """The variables ticked now, whether or not an inference could read them; None while the row is off the page."""
        return self.variables.value_or_none() if self.form.rows["variables"].is_shown() else None

    def _recorded(self, posterior) -> "tuple | None":
        """The variables the recordings record, as the row stands ticked now, for the posterior in use, ``posterior``;
        None for one of a single variable, whose row is off the page and whose run is handed none. Refused, under the
        row, with none ticked, and by the engine's own rules and in their words for a set of them an inference would
        refuse: one its training never drew (``set_inference.refuse_subset``), and, for a narrowed posterior, any but
        its round's (``set_inference.refuse_other_variables``). Reads nothing."""
        ticked = self._ticked()
        if posterior is None or ticked is None:
            return None
        if not ticked:
            raise Refusal(NO_VARIABLE_TEXT, field="variables")
        from core.SBI import set_inference
        recorded = set_inference.refuse_subset(posterior, posterior.experiment, ticked)
        set_inference.refuse_other_variables(posterior, recorded, field="variables")
        return recorded

    def _variables_refused(self) -> str:
        """Why the variables ticked cannot be used with the posterior in use, "" when they can or when the row is off
        the page."""
        try:
            self._recorded(self._set_posterior())
        except Refusal as refused:
            return str(refused)
        return ""

    def _read_as(self) -> tuple:
        """The variables a file's columns are read as now, in the columns' order: those ticked, or the posterior's own
        for one of a single variable; none with no posterior in use, and while those ticked cannot be used, when no
        file is read."""
        posterior = self._set_posterior()
        try:
            recorded = self._recorded(posterior)
        except Refusal:
            return ()
        return variables_of(posterior) if recorded is None else recorded

    def _say_the_variables(self) -> str:
        """Under the row of variables: what each file holds for those ticked, or what is read of a simulated cell, and
        why they cannot be used, which is answered too ("" for nothing). A refusal a press left under a recording's row
        goes once the variables are others than it was said of: each file is read for others now."""
        ticked = self._ticked()
        if ticked != self._said_for:
            self._said_for = ticked
            self.groups.unmark()
        if not ticked:
            said = ""
        elif self.mode() == "cell":
            said = CELL_READS_TEXT.format(variables_words(ticked))
        else:
            said = (COLUMNS_TEXT if len(ticked) > 1 else COLUMN_TEXT).format(", ".join(ticked))
        self.variables_said.set_text(said)
        refused = self._variables_refused()
        self.form.rows["variables"].set_line("err" if refused else "", refused)
        return refused

    # ── what a plan fills ──
    def plan_fields(self) -> dict:
        """The one row a plan fills: the posterior draws. The recordings and their drives belong to one observation,
        and no plan holds them."""
        return {"n_samples": self.form.rows["n_samples"]}

    def plan_read(self, applied: bool) -> dict:
        """What an inference reads of this step: the draws as the form holds them; the step holds nothing a later
        step's run reads."""
        return {} if applied else {"n_samples": self.form.rows["n_samples"].value()}

    # ── what a page answers ──
    def main_words(self) -> str:
        return RUN_WORDS

    def in_use_words(self) -> tuple:
        """The observation in use: its label, and where it came from."""
        observation = getattr(getattr(self._screen, "session", None), "observation", None)
        body = getattr(getattr(observation, "manifest", None), "body", None)
        return observation_in_use(record_words.label_of(observation) if observation is not None else "", body)

    def _phase(self) -> float:
        value = self.form.rows["drive_phase"].value()
        return 0.0 if value is None else float(value)

    def _table_troubles(self) -> list:
        """What stops the table of recordings, as the form holds it, each ``(sentence, number, group, blocks)`` (None where
        it names no file row or no drive; the words beside the button last): no recording, a file or a frame interval left
        blank, a drive the posterior in use does not read, or that does not say which it is, a frequency or an amplitude left
        blank or outside what the posterior was trained on, a drive that holds no file; and, once nothing else does, how
        many of each there are where no set it was trained on has as many."""
        troubles, family = [], self._family()
        entries = self.groups.entries()

        def stop(sentence, number=None, group=None, blocks=TABLE_BLOCKS):
            troubles.append((sentence, number, group, blocks))

        if not entries:
            stop(NO_RECORDING_TEXT)
        for place, group in enumerate(self.groups.drives(), start=1):
            tones = group.tone_values()
            named = drive_words(tones, place, group.named())
            if not self.groups.takes_drives():
                stop(NO_DRIVE_READ_TEXT.format(named), group=group)
            elif group.asks_which():
                stop(WHICH_DRIVE_TEXT.format(named), group=group)
            elif any(frequency is None for frequency, _amplitude in tones):
                stop(FREQUENCY_BLANK_TEXT.format(named), group=group)
            elif any(amplitude is None for _frequency, amplitude in tones):
                stop((AMPLITUDES_BLANK_TEXT if len(tones) > 1 else AMPLITUDE_BLANK_TEXT).format(named), group=group)
            elif outside := "" if family is None else drive_outside(named, tones, self._phase(), family, group.unit()):
                stop(outside, group=group, blocks=TABLE_REFUSED_BLOCKS)
            elif not group.table.rows():
                stop(EMPTY_DRIVE_TEXT.format(named), group=group)
        for entry in entries:
            if not entry.path:
                stop(FILE_BLANK_TEXT.format(entry.number), entry.number)
            elif entry.interval is None:
                stop(INTERVAL_BLANK_TEXT.format(entry.number), entry.number)
        if not troubles and family is not None:
            for sentence, group in self._counts_outside(entries, family):
                stop(sentence, group=group, blocks=TABLE_REFUSED_BLOCKS)
        return troubles

    def _family(self):
        """The designs the posterior in use was trained on; None with none in use."""
        return getattr(getattr(self._set_posterior(), "experiment", None), "family", None)

    def _counts_outside(self, entries, family) -> list:
        """What of the table's counts no set of ``family`` has (``set_outside``), each sentence with the group it is of,
        None for the table's own. Groups of the same tones on one drive are one drive, as the experiment written of them
        has it."""
        found: dict = {}                     # by the drive: the first group of it and how many recordings it has
        for entry in entries:
            if entry.drive:
                held = found.setdefault((entry.entry_point, tuple(sorted(entry.tones))), [entry.drive, 0])
                held[1] += 1
        groups = self.groups.drives()
        named = [(drive_words(groups[place - 1].tone_values(), place, groups[place - 1].named()), count)
                 for place, count in found.values()]
        said = set_outside(sum(not entry.drive for entry in entries), named, family)
        places = [place for place, _count in found.values()]
        return [(sentence, None if at is None else groups[places[at] - 1]) for sentence, at in said]

    def _table_key(self) -> tuple:
        """What a reading of the table is made of: the table as typed, the phase, the posterior in use and, for one of
        several variables, those ticked."""
        return (tuple(self.groups.entries()), self._phase(), getattr(self._set_posterior(), "id", None), self._ticked())

    def facts_from_form(self) -> tuple:
        """The facts of the step as the form, the session and the last reading stand: what it runs on, what stops the
        table or the cell, what it writes, and the names. Reads nothing."""
        cfg, posterior = self._held()
        sets = self._set_posterior()
        uses = ""
        if sets is not None:
            uses = SET_INFER_USES_TEXT.format(record_words.label_of(sets),
                                              set_readings.experiment_of(sets.manifest) or "")
        troubles, writes = [], ""
        self.groups.clear_readings()
        refused = self._say_the_variables()
        self.groups.say_what_is_read(self._read_as(), variables_of(sets))
        if refused and self.form.rows["variables"].refused() != refused:     # a press's own refusal is said already
            troubles.append((refused, VARIABLES_BLOCKS))
        if self.mode() == "recordings":
            found = self._table_troubles()
            for sentence, number, group, blocks in found:
                troubles.append((sentence, blocks))
                if number is not None:
                    self.groups.say_under(number, "err", sentence)
                elif group is not None:
                    group.say("err", sentence)
            if not found and self._table is not None and self._table[0] == self._table_key() and self._table[1]:
                sentence, number = self._table[1]
                troubles.append((sentence, TABLE_REFUSED_BLOCKS))
                if number is not None:
                    self.groups.say_under(number, "err", sentence)
            troubles += [(sentence, TABLE_REFUSED_BLOCKS) for _number, sentence in self.groups.marked()
                         if (sentence, TABLE_REFUSED_BLOCKS) not in troubles]
            name = self._names.other_value()
            writes = BENCH_SAVED_TEXT.format(name) if name else BENCH_UNNAMED_TEXT
        else:
            path = self.cell_picker.selected_path()
            if not path:
                troubles.append((CHOOSE_A_CELL_TEXT, CELL_BLANK_BLOCKS))
            elif self._cell_read == (path, cfg) and self._cell_problems:
                troubles.append((CELL_PROBLEM_TEXT.format("; ".join(self._cell_problems)), CELL_BLOCKS))
            chosen = self.design_list.currentData()
            read, shown = self._design_read.get(chosen), self.design_list.currentText()
            if isinstance(read, str):
                troubles.append((design_unread_words(chosen, shown, read), DESIGN_UNREAD_BLOCKS))
            elif read is not None:
                lengths = [recording.length for recording in read.recordings]
                count = len(lengths)
                said = f"{count} recording{'' if count == 1 else 's'} of " + (
                    f"{lengths[0]:g} s" if len(set(lengths)) == 1 else ", ".join(f"{one:g}" for one in lengths) + " s")
                draws = self.form.rows["n_samples"].value()
                writes = CELL_DESIGN_TEXT.format(shown[:1].lower() + shown[1:], said,
                                                 f"{draws:,}" if isinstance(draws, int) else "")
            self._say_the_design(read)
        self.cell_values.set_text(self._cell_values)
        self.cell_values.setVisible(bool(self._cell_values))
        names = [fact for fact in (self._names.name_fact(), self._names.other_fact(), self._names.note_fact()) if fact]
        field_facts = []
        for key in ("n_samples", "drive_phase", "frame_interval"):
            row = self.form.rows[key]
            if key == "frame_interval" and not self.every.text().strip():
                continue                     # a blank box fills nothing: each recording's own box is read
            said = row.reading() if row.is_shown() else None
            if said:
                field_facts.append(Fact("err", said, "a setting cannot be used"))
        narrowed = self._narrowed(sets)
        facts = list(set_inference_facts(
            uses=uses, earlier=posterior is not None and sets is None,
            narrowed_words=(self._observation_label or NO_OBSERVATION_WORDS) if narrowed else "",
            troubles=troubles, writes=writes, others_pending=self._others_pending(), name_facts=names,
            field_facts=field_facts, plan_lines=self.plan_lines()))
        if self.mode() == "cell" and self.cell_picker.selected_path() and not self._cell_problems and sets is not None:
            facts.insert(1, Fact("fine", CELL_FINE_TEXT.format(self.cell_picker.key(), self._model() or "")))
        return tuple(facts)

    def _say_the_design(self, read) -> None:
        """Under the set: what it is, and the others offered."""
        others = [self.design_list.itemText(at) for at in range(self.design_list.count())
                  if at != self.design_list.currentIndex()]
        about = check_sets.described(read) if read is not None and not isinstance(read, str) else ""
        self.design_said.set_text(" ".join(part for part in (about, ALSO_TEXT.format(" and ".join(others))) if part))

    # ── the reading of the disk ──
    def read_disk(self) -> None:
        """The cell files and the saved bench experiments of the model in use listed again, the choices kept while the
        folders hold them; the cell chosen checked against the configuration in use and its values read; each design
        read; the table built as the run would build it; and the label of the observation a narrowed
        posterior was narrowed around."""
        cfg, posterior = self._held()
        self._held_for = (cfg, posterior)
        model = self._model()
        if model is None:
            self._opening = opening_model()
            self._show_the_drives()
            self._show_the_mode()
        else:
            folder = config.cells_folder(model)
            if folder != self.cell_picker.base_path or not self._cell_looked:
                mine = self._remembered.get(SET_CELL_MODEL_KEY) == model
                here = self.cell_picker.key() if folder == self.cell_picker.base_path else ""
                self.cell_picker.repoint(folder, here or (self._remembered.get(SET_CELL_KEY, "") if mine else ""))
                self._cell_looked = True
            else:
                self.cell_picker.refresh()
            bench = config.bench_experiments_folder(model)
            if bench != self.bench_picker.base_path:
                self.bench_picker.repoint(bench, "")
            else:
                self.bench_picker.refresh()
            self._design_read = self._read_designs(cfg)
        path = self.cell_picker.selected_path()
        self._cell_problems, self._cell_values = [], ""
        if cfg is not None and path:
            from core import cli
            try:
                self._cell_problems = list(cli.validate_gt_file(cfg, path))
            except Exception:                # noqa: BLE001 -- a check that cannot be made stops nothing: the stage
                self._cell_problems = []         # checks the cell again before it simulates
            self._cell_values = self._values_of(path)
        self._cell_read = (path, cfg)
        self._table = self._read_table()
        self._observation_label = ""
        sets = self._set_posterior()
        if self._narrowed(sets):
            parents = getattr(getattr(sets, "manifest", None), "parents", None)
            ref = parents.get("observation") if isinstance(parents, dict) else None
            try:
                self._observation_label = (record_words.label_of(default_store().get("observation", ref)) if ref
                                           else NO_OBSERVATION_WORDS)
            except Exception:                # noqa: BLE001 -- a record no longer in Records is said so
                self._observation_label = NO_OBSERVATION_WORDS

    def _read_designs(self, cfg) -> dict:
        """Each design's experiment: with a set posterior in use, as its checks read it on the configuration ``cfg``
        (``set_pass_rule.read_design``: the set of that name of the experiment it was trained for); with none, the set
        of the experiment step 1 holds (``set_readings.sets_to_check``). For one that cannot be read, the refusal's
        sentence."""
        posterior, found = self._set_posterior(), {}
        if posterior is None:
            return set_readings.sets_to_check(getattr(getattr(self._screen, "session", None), "draft", None))
        from core.SBI import set_pass_rule       # here, not at the top: no window opens on the set path
        for name in DESIGNS:
            try:
                found[name] = set_pass_rule.read_design(cfg, posterior, name, say=False)
            except Refusal as refused:
                found[name] = str(refused)
        return found

    @staticmethod
    def _values_of(path: str) -> str:
        """The cell's values, as its file holds them: each parameter's name and value; "" for a file that cannot be
        read."""
        try:
            parts = file_manager.parse_values_file(path)
        except Exception:                    # noqa: BLE001 -- the file's trouble is said by the check of the cell
            return ""
        said = []
        for part in parts[1:3]:
            if isinstance(part, dict):
                said += [f"{name} {value:g}" if isinstance(value, (int, float)) else f"{name} {value}"
                         for name, value in part.items()]
        return CELL_VALUES_TEXT.format(", ".join(said)) if said else ""

    def _read_table(self):
        """The table built as the run would build it, while nothing in it is blank and the variables ticked can be used:
        each file's frames read for those variables, off the window's thread, the bench experiment made for the
        experiment the posterior in use was trained for, and its text made as its writer makes it. What it read, and
        the first refusal met with the place of the recording it names (None for none), or None for the refusal when
        none was met; None while the table cannot be built yet, a file among them still being read included, whose
        frames the page looks for and builds the table from once they have come (``_frames_looked``)."""
        posterior = self._set_posterior()
        if (self.mode() != "recordings" or posterior is None or self._table_troubles()
                or self._variables_refused()):
            return None
        key = self._table_key()
        try:
            self._built(posterior, self._recorded(posterior))
        except FramesPending:
            self._look_for_frames(key)
            return None
        except Refusal as refused:
            return key, self._placed(refused)
        return key, None

    def _look_for_frames(self, key) -> None:
        """The frames of the table ``key`` looked for on the page's timer while its files are read."""
        self._frames_key = key
        if self._frames_look is None:
            self._frames_look = QTimer(self)
            self._frames_look.setInterval(FRAMES_LOOK_MS)
            self._frames_look.timeout.connect(self._frames_looked)
        self._frames_look.start()

    def _frames_looked(self) -> None:
        """The frames of the table's files looked for, reading nothing: once none is being read, the table is built
        from them and the page drawn again, unless the table was edited meanwhile, which makes that answer stale: it
        is never drawn, and the edit's own reading follows."""
        if self.groups.being_read():
            return
        self._frames_look.stop()
        key, self._frames_key = self._frames_key, None
        if key is None or key != self._table_key():
            return
        self._table = self._read_table()
        self.redraw()

    def _built(self, posterior, recorded, *, wait: bool = False):
        """The table of recordings, each file read for the variables ``recorded`` (None for a posterior of one), and the
        bench experiment of it, as the run is handed them; refused as the writer would refuse them, the name aside, and in
        the page's words for a recording of a length the training had none of. With ``wait``, a file still being read is
        waited for, as the press does."""
        rows = self.groups.value(phase=self._phase(), variables=1 if recorded is None else len(recorded), wait=wait)
        named = self._names.other_value() or "observation"
        made = experiments.bench_experiment(named, trained_for=posterior.experiment, recordings=rows)
        for number, recording in enumerate(made.recordings, start=1):
            outside = length_outside(number, recording.length, posterior.experiment.family, made.frame_interval)
            if outside:
                raise Refusal(outside, field="recordings")
        experiments.experiment_text(made)
        return rows, made

    def _placed(self, refused: Refusal) -> tuple:
        """A refusal of the table as the page says it: its sentence, and the place of the recording it names, from its
        opening words or from the place in the file the experiment's reader names (``recordings[2]`` is recording 3);
        None for one that names none."""
        sentence = str(refused)
        number = recording_place(sentence)
        for problem in getattr(refused, "problems", ()):
            where = getattr(problem, "where", None) or ""
            if number is None and where.startswith("recordings["):
                try:
                    number = int(where[len("recordings["):].split("]", 1)[0]) + 1
                except ValueError:
                    number = None
                sentence = f"Recording {number}: {problem.message}" if number is not None else sentence
        return sentence, number

    def refresh_local_gates(self) -> None:
        """What the step holds and what follows from it, the variables its recordings can record and the drives they can
        have among them; and a change of what is in use since the last reading marks the page to read again: at once
        while it is shown, else at its next showing."""
        self._show_the_drives()
        self._show_the_mode()
        self._show_the_variables()
        self._give_the_interval()
        read = self._held_for
        if read is not None and any(now is not then for now, then in zip(self._held(), read)):
            self._held_for = None
            if self.isVisible():
                self.read_soon()
            else:
                self.stale = True
        super().refresh_local_gates()

    # ── the controls under the rows ──
    def _typed_pressed(self) -> None:
        """"Edit the values by hand": the cell file chosen opened in the computer's own editor; the page reads its
        values again at its next reading."""
        path = self.cell_picker.selected_path()
        if path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))
            self.stale = True

    def _fill_pressed(self) -> None:
        """"Fill the table": the drives of the saved bench experiment chosen, each with its tones' frequencies and
        amplitudes, and a blank file row a recording under its drive; its frame interval in the box of every
        recording's; and the phase of the drives that filled it (the table takes one phase for every tone). One
        that cannot be read is said under the list it was chosen from, until another is chosen, and so is each of its
        drives the table does not hold, one at another phase among them, left out with its recordings."""
        path = self.bench_picker.selected_path()
        if not path:
            return
        try:
            saved = experiments.read_experiment(path)
        except experiments.ExperimentRefusal as refused:
            self.form.rows["bench"].set_line("err", str(refused))
            return
        left, phase = self.groups.fill_from(saved)
        left = left_out_words(saved.name, left)
        self.form.rows["bench"].set_line("warn" if left else "", left)
        interval = f"{saved.frame_interval * 1000.0:g}"
        self.every.setText(interval)
        self._every_changed(interval)        # its recordings' own, though the box held that number already
        if phase is not None:
            self.form.rows["drive_phase"].set_value(phase)
        self.redraw()

    # ── the press ──
    def _consent(self, *, simulated: bool):
        """A narrowed posterior's question, at every run, "Cancel" preselected: the consent to run on another
        observation, None for a posterior that is not narrowed, False when the answer is Cancel."""
        if not self._narrowed(self._set_posterior()):
            return None
        title, sentence, beneath, other = narrowed_question_words(
            observation_words=self._observation_label or NO_OBSERVATION_WORDS, simulated=simulated)
        if not ask(self, title, sentence, CANCEL, other, beneath=beneath):
            return False
        return Accept(other_observation=True)

    def main_pressed(self) -> None:
        """Run the inference on the configuration and the posterior in use, with what the form holds: the variables
        ticked, read once here for all the press does; the table built and checked first, and its bench experiment
        written once the consent of a narrowed posterior is given; or the cell at the design chosen. What it started
        with is remembered once it has started."""
        posterior = self._set_posterior()
        if posterior is None:
            return
        try:
            recorded = self._recorded(posterior)
        except Refusal as refused:
            self._refusal(refused)
            return
        if self.mode() == "recordings":
            started = self._start_recordings(posterior, recorded)
        else:
            started = self._start_cell(posterior, recorded)
        if started:
            self._handed = (self._names.name_value(), self._names.other_value(), self._names.note_value())
            put_many(self._what_is_remembered(posterior))

    def _common(self, accept, recorded) -> dict:
        """What both runs are handed by keyword: the draws, the names and the note, the consent, where the result goes
        and, for a posterior of several variables alone, those ``recorded``."""
        names = self._names
        self._read_back = {}
        return dict(n_samples=self.form.rows["n_samples"].value(), observation_name=names.other_value(),
                    name=names.name_value(), note=names.note_value(), accept=accept, if_name_taken="unnamed",
                    on_result=self._on_inference,
                    then=partial(_read_back_observation, self._held()[0], self._read_back),
                    **({} if recorded is None else {"variables": recorded}))

    def _start_recordings(self, posterior, recorded) -> bool:
        troubles = self._table_troubles()
        if troubles:
            sentence, number, *_where = troubles[0]
            self._refusal(Refusal(sentence, field="recordings" if number is None else "recording"))
            return False
        try:
            rows, made = self._built(posterior, recorded, wait=True)
        except Refusal as refused:
            self._table = (self._table_key(), self._placed(refused))
            self._refusal(refused)
            return False
        accept = self._consent(simulated=False)
        if accept is False:
            return False
        model = self._model() or posterior.experiment.model
        try:
            # read back, so that the run knows its file and its records keep a copy of it
            made = experiments.read_experiment(
                experiments.write_bench_experiment(made, config.bench_experiments_folder(model)))
        except Refusal as refused:
            self._refusal(refused, as_said=True)   # the writer's sentence says why the file cannot take the name
            return False
        from core.SBI import set_inference
        given = [set_inference.GivenRecording(row.path, recording.condition, row.frame_interval)
                 for row, recording in zip(rows, made.recordings)]
        return self.dispatch(set_inference.infer_sets, self._held()[0], posterior, made, given,
                             **self._common(accept, recorded))

    def _start_cell(self, posterior, recorded) -> bool:
        path = self.cell_picker.selected_path()
        if not path:
            self._refusal(Refusal(CHOOSE_A_CELL_TEXT, field="cell"))
            return False
        from core.SBI import set_inference, set_pass_rule
        cfg = self._held()[0]
        try:
            made_at = set_pass_rule.read_design(cfg, posterior, self.design_list.currentData())
        except Refusal as refused:
            self._refusal(refused)
            return False
        accept = self._consent(simulated=True)
        if accept is False:
            return False
        return self.dispatch(set_inference.infer_cell_sets, cfg, posterior, made_at, path,
                             **self._common(accept, recorded))

    def _marked_elsewhere(self, exc) -> bool:
        """A refusal that names a recording by its place, the engine's or the experiment reader's, is marked under that
        recording's row of the table, until the row is edited, and stops the start while it stands; any other stands
        under its field's row."""
        if exc.field not in _TABLE_FIELDS:
            return False
        sentence, number = self._placed(exc)
        return number is not None and self.groups.mark(number, sentence)

    def run_spec(self, fn, *args, **kwargs) -> RunSpec:
        """An inference on sets of recordings, of recordings or of a cell: it writes an observation and the inference
        made on it; and the predictive check of an observation, a check that informs."""
        from core.SBI import set_inference, set_predictive
        plan = self._screen.plan_entry() if hasattr(self._screen, "plan_entry") else None
        if fn in (set_inference.infer_sets, set_inference.infer_cell_sets):
            return RunSpec("Inference", _PLACE, name=kwargs.get("name", ""), stop_button=STOP_WORDS,
                           kinds=("observation", "inference"), plan=plan, settings=self.settings_entry(),
                           facts={"stop_keeps": STOP_KEEPS_TEXT} if fn is set_inference.infer_sets else {})
        if fn is set_predictive.predictive_check_sets:
            return RunSpec("Check", _PLACE, name=CHECK_OBSERVATION_NAME, stop_button=STOP_CHECK_WORDS,
                           kinds=("calibration",), plan=plan)
        return super().run_spec(fn, *args, **kwargs)

    def settings_entry(self) -> dict:
        """What this inference is started with, as its run's history keeps it: names and numbers only. The model, the
        mode, the posterior and the prior in use by their ids, the names and the note, and one row for each setting on
        the page the run reads, with its label, its value and its usual one; the table of recordings by its files and
        drives."""
        session = getattr(self._screen, "session", None)
        posterior, prior = getattr(session, "posterior", None), getattr(session, "inf_prior", None)
        keys = [key for key in ("n_samples", "drive_phase", "design", "variables")
                if self.form.rows[key].is_shown() or key == "n_samples"]
        rows = [{"step": self.step, "name": key, "label": self.form.rows[key].label_text(),
                 "value": _listed(self.form.rows[key].value()), "usual": _listed(self.form.rows[key].usual())}
                for key in keys]
        held = {"model": self._model(), "mode": self.mode(), "posterior": getattr(posterior, "id", None),
                "prior": getattr(prior, "id", None), "name": self._names.name_value(),
                "observation_name": self._names.other_value(), "note": self._names.note_value(), "rows": rows}
        if self.mode() == "recordings":
            held["recordings"] = [{"number": entry.number, "file": entry.path, "frame_interval_ms": entry.interval,
                                   "tones": [list(tone) for tone in entry.tones],
                                   **({"drive": entry.entry_point}
                                      if entry.entry_point and self.groups.names_drives() else {})}
                                  for entry in self.groups.entries()]
        else:
            held["cell"] = self.cell_picker.key()
        return held

    # ── what is remembered ──
    def _what_is_remembered(self, posterior) -> list:
        """What an inference started now is remembered by: the mode; for recordings the table's drives and files; for a
        cell its file with the model it is a cell of, and the design; for a posterior of several variables those
        recorded, with those they were ticked among; the posterior it ran with; and the plan last used with the
        model."""
        pairs = [(SET_INFER_MODE_KEY, self.mode())]
        if self.mode() == "recordings":
            pairs.append((SET_RECORDINGS_KEY, json.dumps(self.groups.remembered())))
        else:
            if self.cell_picker.key() and self._model():
                pairs += [(SET_CELL_KEY, self.cell_picker.key()), (SET_CELL_MODEL_KEY, self._model())]
            pairs.append((SET_DESIGN_KEY, self.design_list.currentData()))
        if self.form.rows["variables"].is_shown():
            pairs.append((SET_VARIABLES_KEY, json.dumps(self.variables.remembered())))
        ident = getattr(posterior, "id", None)
        if isinstance(ident, str) and ident:
            pairs.append((SETS_POSTERIOR_KEY, ident))
        return pairs + self._screen.last_used(self._model())

    def restore_settings(self, qs) -> None:
        """What the last inference started with, put back as choices, never run: the mode, the table's drives and files
        (every amplitude and frame interval blank), the design, the variables recorded, ticked so once a posterior of
        the same variables is in use, and, once the page knows the model, the cell file for the model it was chosen
        for."""
        self.modes.set_value(settings.get_str(qs, SET_INFER_MODE_KEY, ""))
        self._remembered = {key: settings.get_str(qs, key, "") for key in (SET_CELL_KEY, SET_CELL_MODEL_KEY)}
        self.groups.restore(_read_json(qs, SET_RECORDINGS_KEY))
        self.variables.restore(_read_json(qs, SET_VARIABLES_KEY))
        chosen = self.design_list.findData(settings.get_str(qs, SET_DESIGN_KEY, ""))
        if chosen >= 0:
            self.design_list.setCurrentIndex(chosen)

    # ── the run's end ──
    def _on_inference(self, inference) -> None:
        """The run returned its inference, while it is still live: its observation, which the run read back on its own
        thread, comes into use, and nothing is read here."""
        self._made = inference
        observation = self._read_back.pop("observation", None)
        if observation is not None:
            self._screen.take_observation(observation)

    def _run_ended(self, status) -> None:
        """A run has ended. One of this page's that returned its inference: its result said, read from its records, and
        the names and the note it was handed each emptied while it still holds what the run was handed. One of this
        page's that failed once its observation was saved under the name asked for, its inference refused the name
        another took meanwhile: the observation's name emptied, and the page says why. Then the reading."""
        made, self._made = self._made, None
        handed, self._handed = self._handed, None
        checked, self._checked = self._checked, None
        if checked is not None and self._result_of is not None:
            body = getattr(getattr(checked, "manifest", None), "body", None)
            said = check_observation_fact(body.get("results") if isinstance(body, dict) else None)
            if said is not None:
                self.result.set_sentences((*self.result.sentences(), said))
        if made is not None and handed is not None:
            self._say_the_result(made, asked=handed[1])
            name, other, note = handed
            names = self._names
            if names.name_value() == name:
                names.name.clear()
                names.set_hint("")
            if names.other_value() == other:
                names.other_name.clear()
            if names.note.text().strip() == note:
                names.note.clear()
        elif handed is not None and getattr(status, "place", None) == _PLACE:
            name, other, _note = handed
            failed = getattr(status, "outcome", None) == "failed"
            if failed and name and other and name_trouble("observation", other) and name_trouble("inference", name):
                self._names.other_name.clear()
                self.own_line(OBSERVATION_KEPT_TEXT.format(other), "warning")
            elif other and self._names.other_value() == other and name_trouble("observation", other):
                self._names.other_name.clear()
        super()._run_ended(status)

    def _units(self) -> dict:
        cfg = self._held()[0]
        if cfg is None:
            return {}
        try:
            kinds = {name: labels.RESCALE_KIND.get(name) for name in cfg.rescale_idx}
            units = {"length": cfg.length_unit, "time": cfg.time_unit, "force": cfg.force_unit}
            return parameter_units(kinds, units, cfg.assumed_params, cfg.drive_scale_units)
        except Exception:                    # noqa: BLE001 -- a configuration that cannot say its units shows none
            return {}

    def _say_the_result(self, inference, *, asked: str) -> None:
        """The result of the run that has ended, read from its records: each parameter's range, each recording against
        what the training saw, what was saved and, for an experiment of several variables, which of them the observation
        records, the predictive check of the observation beneath, and the next steps: "Narrow around this observation"
        where the round can be run around it, and "Run another inference"."""
        results = getattr(inference, "results", None)
        results = results if isinstance(results, dict) else {}
        observation = getattr(getattr(self._screen, "session", None), "observation", None)
        posterior = self._set_posterior()
        from core.SBI import set_models
        several = set_models.has_several_drives(getattr(getattr(posterior, "experiment", None), "model", None))
        kinds = {number: recording_kind(recording, several=several)
                 for number, recording in enumerate(getattr(observation, "recordings", ()) or (), start=1)}
        region = self.result
        region.set_table(set_result_table(results.get("posterior_summary"), units=self._units()))
        saved = (record_words.label_of(inference),
                 record_words.label_of(observation) if observation is not None else NO_OBSERVATION_WORDS)
        recorded = recorded_words(getattr(getattr(observation, "manifest", None), "body", None))
        facts = [*recording_readings(results.get("recordings"), kinds),
                 Fact("info", SAVED_AS_RECORDING_TEXT.format(*saved, recorded) if recorded
                      else SAVED_AS_TEXT.format(*saved))]
        saved_as = getattr(observation, "name", "") or ""
        if asked and saved_as != asked:
            facts.append(Fact("warn", UNNAMED_OBSERVATION_TEXT.format(asked)))
        region.set_sentences(tuple(facts))
        self._result_of = (posterior, observation) if observation is not None else None
        self.check_button.setVisible(self._result_of is not None)
        narrowed = self._narrowed_digest(posterior)
        narrow = observation is not None and (narrowed is None or getattr(observation, "digest", None) == narrowed)
        region.set_next_steps(((NextStep(NARROW_WORDS, "narrowing", {"observation": observation.id}),)
                               if narrow else ()) + (NextStep(ANOTHER_WORDS, self.step),))

    def _check_pressed(self) -> None:
        """"Check this observation against the posterior's draws": the predictive check of the observation the result
        stands on, with the posterior it was read by, on the card; a narrowed posterior's question first when the
        observation is not the one it was narrowed around."""
        if self._result_of is None:
            return
        posterior, observation = self._result_of
        accept = None
        narrowed = self._narrowed_digest(posterior)
        if narrowed is not None and getattr(observation, "digest", None) != narrowed:
            accept = self._consent(simulated=False)
            if accept is False:
                return
        from core.SBI import set_predictive
        self.dispatch(set_predictive.predictive_check_sets, self._held()[0], posterior, observation=observation,
                      device="cuda", on_result=self._on_check, **({} if accept is None else {"accept": accept}))

    def _on_check(self, checked) -> None:
        """The predictive check returned its record, while it is still live: it is read once the run has ended."""
        self._checked = checked

    def _next_step_pressed(self, step) -> None:
        """A next step of the result: "Run another inference" empties the result, the names and the note, on this page;
        any other opens its step with what it carries."""
        if step.step == self.step:
            self.result.clear()
            self._result_of = None
            self.check_button.setVisible(False)
            self._names.clear()
            self.redraw()
            return
        super()._next_step_pressed(step)

    def _fit_figures(self) -> None:
        """The figures a run draws stand on its run's page alone."""
        if self._body.indexOf(self.figure_stack) >= 0:
            self.figure_stack.setVisible(False)
