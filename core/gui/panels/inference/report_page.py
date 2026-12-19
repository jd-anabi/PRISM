"""The page of the identifiability report and of the local map, in the place of the Checks step's list and form: what the
posterior in use narrows each parameter to, at each design and each set of variables, which variable a parameter needs
once a threshold is given, and what a design's recordings tell of each parameter near a few points.

It has two small forms, each with its own button: the report's designs, its threshold and the posteriors that confirm its
claims; and the map's points, its draws from the prior and its design. A posterior to confirm is asked for only of a
variable the training left out of some designs, against which alone a report can judge whether it is needed; of one kept
in every design the page says that none can. Under the forms stands the latest report of the posterior and then the
latest map. Each choice opens at its usual value at every launch and is remembered nowhere.

A choice a person made is never put back without a word: when another posterior comes into use, what had been chosen for
the last one is put back as it opens and the page names the rows; and a design, a point or a posterior that was ticked or
picked and is no longer there is named.

The page reads nothing and starts nothing. The Checks step hands it what it offers (``Offered``) at its own readings, and
hears its two presses. What a person's choices break of the rules is said under their rows as they are made, and refused
at the press. The points' rows, their rules and what they hand a stage are step 1's rough report's as well
(``add_points``, ``points_problems``, ``points_arguments``).
"""
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGridLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from core import config, experiments
from core.Helpers import file_manager
from core.refusals import FIELDS, Refusal, require_at_least, require_between

from ... import design, fonts, style
from ...check_catalogue import RUN_MAP_WORDS, RUN_REPORT_WORDS
from ...step_facts import variables_words
from ...widgets.artifact_picker import LIST_MOST, NARROWED_WORDS
from ...widgets.choice import Choice
from ...widgets.form import Form
from ...widgets.identifiability_view import IdentifiabilityView
from ...widgets.labeled_inputs import FloatField, IntField, number_or_blank
from ...widgets.message_row import MessageRow
from ...widgets.page import Sentence
from ...widgets.tick_list import TickList

TITLE = "The identifiability report"
TITLE_OF = "The identifiability report of '{}'"
LEAD = "What each parameter's posterior narrows to, at each design and each set of variables its training drew."
NARROWED_LEAD = ("A narrowed posterior is read at its round's design alone, with every variable its recordings hold, so its "
                 "report says what each parameter narrows to and not which variable it needs.")
NO_POSTERIOR_LEAD = ("The report and the map read a posterior trained on sets of recordings: train one in step 3, or load "
                     "a saved one.")
WAITS_LEAD = "What this page offers is read once the run in hand is over."
REPORT_HEADING, MAP_HEADING = "The report", "The map"
#: The rows that stand under a key the window's table of controls names on another step.
DESIGNS_LABEL, POINTS_LABEL, MAP_AT_LABEL = "Designs", "Points of the map", "Map at"
THRESHOLD_HINT = "Blank makes no claim of which variable is needed. A claim is made of a parameter narrowed to it or below."
ONE_VARIABLE_HINT = ("The posterior reads one variable, so nothing can be read without it: at a threshold its need cannot "
                     "be judged.")
#: What follows the threshold's sentence of the variables the training kept in every design, and what stands in its place
#: where it kept every one.
KEPT_ONE_TEXT = " The training kept {} in every design, so no report can judge whether it is needed."
KEPT_SEVERAL_TEXT = " The training kept {} in every design, so no report can judge whether they are needed."
ALL_KEPT_HINT = ("The training kept {} in every design, so nothing can be read without them: at a threshold their need "
                 "cannot be judged.")
CONFIRMING_HINT = ("A posterior trained without a variable, on the same experiment and from the same prior, confirms or "
                   "refutes that the variable is needed.")
POINTS_HINT = "The model's cells that give every parameter, then the draws."
NO_CELL_HINT = "No cell of the model gives every parameter, so the map reads the draws alone."
NONE_WORDS = "None"
#: The map's draws from the prior, the engine's own usual number.
PRIOR_DRAWS = int(FIELDS["prior_draws"].default)
#: The design the map is read at until another is chosen, as its file is named.
MAP_AT = "bench"
#: What a press is refused with that no stage says.
NO_DESIGN_TEXT = "Tick at least one design."
NO_POINT_TEXT = "There is no point to read: tick a point, or draw at least one from the prior."
NOT_WITHOUT_TEXT = "'{}' was trained on {}, so it cannot confirm that {} is needed: pick one trained on {}."
NARROWED_CONFIRMS_TEXT = "'{}' is from a narrowing round, so it confirms nothing: pick one trained without a round."
#: What the page says of a choice it put back, or could not keep.
PUT_BACK_TEXT = "The posterior in use is now '{}', so what was chosen for the last one is put back as it opens: {}."
GONE_TEXT = "No longer there, so no longer chosen: {}."
#: What a press says when another posterior has come into use since the page was drawn, in place of starting.
NOW_TEXT = "The posterior in use is now '{}'. Look at what its page offers, then press again."


# ── what is read of the disk, for the page that asks ──
def cells_read(cfg) -> dict:
    """What each cell file of the model of ``cfg`` holds now, each read once: by the file's name, its values by their
    parameters, or None for one that does not parse."""
    folder, found = config.cells_folder(cfg.model), {}
    for path in sorted(folder.glob("*.txt"), key=lambda path: path.name) if folder.is_dir() else ():
        try:
            _inits, params, rescale, _forcing = file_manager.parse_values_file(str(path))
        except Exception:                        # noqa: BLE001 -- a file of the folder that does not parse is no cell
            found[path.stem] = None
        else:
            found[path.stem] = {**params, **rescale}
    return found


def cells_holding(cfg, read: Mapping) -> tuple:
    """The cells among those ``read`` (``cells_read``) a map can be read at, by their names: those that give every
    parameter of the box of ``cfg``, as the engine takes them with none named. A file that does not parse is no cell."""
    names = {*cfg.params_dict, *cfg.rescale_params}
    return tuple(name for name, values in read.items() if values is not None and names <= set(values))


def digest_of(experiment) -> "str | None":
    """The sha256 a record names ``experiment`` by: of its file's text as the software writes it; None for one that
    cannot be written so."""
    try:
        return hashlib.sha256(experiments.experiment_text(experiment).encode("utf-8")).hexdigest()
    except (Refusal, ValueError):                # a text UTF-8 cannot hold, half of a pair of codes in it, is the second
        return None


# ── the points' rows, which the map and the rough report share ──
def add_points(form: Form, *, label: str, draws_label: "str | None" = None) -> Sentence:
    """The two rows of the points a map is read at, added to ``form``: the cells, every one ticked, and the draws, at
    their usual number. Returns the sentence under the cells, for the page to change."""
    form.add("cell", TickList(), usual=(), label=label)
    said = form.add_sentence(POINTS_HINT, under="cell")
    form.add("prior_draws", IntField(PRIOR_DRAWS), usual=PRIOR_DRAWS, label=draws_label)
    return said


def offer_points(form: Form, cells, *, again: bool) -> tuple:
    """Offer ``cells`` in the row of points: while a person left none unticked, among those offered before or now, or
    with ``again``, every one is ticked; else those ticked stay so and a new one is left for the person. Returns those a
    person chose among the others that are gone."""
    ticks = form.rows["cell"].widget
    every = again or ticks.none_unticked()
    gone = ticks.offer([(name, name) for name in cells], fresh=None if every else (), again=every)
    form.rows["cell"].set_usual(tuple(cells))
    return gone


def points_problems(form: Form) -> dict:
    """What the points' rows break, by their keys: the draws blank or under 0, or no point at all."""
    draws = form.rows["prior_draws"]
    said = draws.reading()
    if said is not None:
        return {"prior_draws": said}
    try:
        count = require_at_least("prior_draws", draws.value(), 0)
    except Refusal as refused:
        return {"prior_draws": refused.message}
    return {} if count or form.rows["cell"].value() else {"cell": NO_POINT_TEXT}


def points_arguments(form: Form) -> dict:
    """What the points' rows hand a stage: the draws, and the cells by name once one was unticked or where there is none;
    with every one ticked the stage takes every cell itself."""
    given = {"prior_draws": int(form.rows["prior_draws"].value())}
    if not form.rows["cell"].widget.every_ticked():
        given["cells"] = form.rows["cell"].value()
    return given


def say_problems(form: Form, found: Mapping, remarks: Mapping = {}) -> None:
    """Under each row what it breaks, else a remark of the page's on it, else nothing."""
    for key, row in form.rows.items():
        row.set_line("err" if key in found else "warn" if key in remarks else "", found.get(key, remarks.get(key, "")))


# ── the page ──
@dataclass(frozen=True)
class Confirming:
    """A saved posterior that could confirm a claim: its ``id``, its ``label``, the ``variables`` it was trained on and
    whether a round ``narrowed`` it."""
    id: str
    label: str
    variables: tuple
    narrowed: bool


@dataclass(frozen=True)
class Offered:
    """What the page stands on, as the Checks step read it: the ``posterior`` in use by its id, its ``label``, the
    ``variables`` it reads, those of them its training ``left_out`` of some designs, and whether a round ``narrowed``
    it; the ``designs`` it can be read at, each its name and its words, those of ``usual`` ticked as the page opens, and
    why one of them cannot be read (``troubles``); the ``cells`` a map is read at; and the posteriors that could confirm
    a claim."""
    posterior: str
    label: str
    variables: tuple
    left_out: tuple = ()
    narrowed: bool = False
    designs: tuple = ()
    usual: tuple = ()
    troubles: Mapping = field(default_factory=dict)
    cells: tuple = ()
    confirming: tuple = ()


def threshold_words(offered: Offered) -> str:
    """What stands under the threshold of the report of ``offered``: what a claim is made of, and of which of its
    variables none can be, since the training kept them in every design."""
    if len(offered.variables) < 2:
        return ONE_VARIABLE_HINT
    if not offered.left_out:
        return ALL_KEPT_HINT.format(variables_words(offered.variables))
    kept = [name for name in offered.variables if name not in offered.left_out]
    said = KEPT_ONE_TEXT if len(kept) == 1 else KEPT_SEVERAL_TEXT
    return THRESHOLD_HINT + (said.format(variables_words(kept)) if kept else "")


class _Confirming(QWidget):
    """A list for each variable the training of the posterior in use left out of some designs, of the posteriors that
    could confirm it is needed. The value is those picked, by their variables."""

    changed = Signal()
    joined = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(design.scaled(design.SIZE["row_gap"]))
        self._grid.setVerticalSpacing(design.scaled(design.GAP["field_message"]))
        self._names: dict = {}
        self.lists: dict = {}

    def offer(self, variables, posteriors, *, again: bool) -> tuple:
        """Offer ``posteriors`` for each of ``variables``, each pick kept while it is there, or with ``again`` put back to
        none. Returns the words of those picked that are there no longer."""
        before = self.value_or_none()
        words = {key: box.currentText() for key, box in self.lists.items()}
        if tuple(variables) != tuple(self.lists):
            for part in (*self._names.values(), *self.lists.values()):
                self._grid.removeWidget(part)
                part.hide()
                part.deleteLater()
            self._names, self.lists = {}, {}
            for at, name in enumerate(variables):
                label, box = QLabel(f"{name}:", self), Choice(self, most=LIST_MOST)
                label.setTextFormat(Qt.PlainText)
                label.setBuddy(box)
                box.setAccessibleName(str(name))
                box.currentIndexChanged.connect(self._picked)
                self._grid.addWidget(label, at, 0)
                self._grid.addWidget(box, at, 1, Qt.AlignLeft)
                label.setVisible(True)
                box.setVisible(True)
                self._names[name], self.lists[name] = label, box
            self._grid.setColumnStretch(1, 1)
            self.joined.emit()
        gone = []
        for name, box in self.lists.items():
            wanted = None if again else before.get(name)
            box.blockSignals(True)
            box.clear()
            box.addItem(NONE_WORDS, None)
            for one in posteriors:
                box.addItem(f"{one.label}  —  {NARROWED_WORDS}" if one.narrowed else one.label, one.id)
            found = box.findData(wanted) if wanted is not None else 0
            box.setCurrentIndex(max(found, 0))
            box.blockSignals(False)
            box.say_whole()
            if found < 0:
                gone.append(words[name])
        if self.value_or_none() != before:
            self.changed.emit()
        return tuple(gone)

    def _picked(self, _index: int) -> None:
        self.changed.emit()

    def value_or_none(self) -> dict:
        return {name: box.currentData() for name, box in self.lists.items() if box.currentData() is not None}

    def text(self) -> str:
        return ", ".join(f"{name}: {box.currentText()}" for name, box in self.lists.items())

    def stops(self) -> list:
        return list(self.lists.values())


def page_button(words: str, parent: QWidget) -> QPushButton:
    """A page's own button, no wider than its words."""
    button = QPushButton(words, parent)
    button.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
    return button


def page_title(parent: QWidget) -> QLabel:
    title = style.set_class(QLabel("", parent), cls="head")
    title.setTextFormat(Qt.PlainText)
    title.setFont(fonts.inter("head"))
    title.setWordWrap(True)
    return title


class ReportPage(QWidget):
    """The page: ``title`` and ``lead``; ``notice``, what it put back or could not keep; ``report_form`` with
    ``run_button``; ``map_form`` with ``map_button``; and ``view``, the latest report and the latest map.
    ``report_pressed`` and ``map_pressed`` say a button was pressed, ``joined`` that a stop of the Tab key came or
    went."""

    report_pressed = Signal()
    map_pressed = Signal()
    joined = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._offered: "Offered | None" = None
        self._stood: "Offered | None" = None     # what its rows were last offered, whatever is in use since
        self._offering = self._ready = self._locked = False
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(design.scaled(design.GAP["block"]))
        self.title = page_title(self)
        self.lead = Sentence("")
        self.notice = MessageRow("warn", "")
        for part in (self.title, self.lead, self.notice):
            box.addWidget(part)
        self.notice.setVisible(False)
        self.report_form, self.map_form = Form(), Form()
        self.report_form.head.set_text(REPORT_HEADING)
        self.map_form.head.set_text(MAP_HEADING)
        form = self.report_form
        self.designs = TickList()
        form.add("design", self.designs, usual=(), label=DESIGNS_LABEL)
        form.add("threshold", FloatField(None), usual=None)
        self.threshold_hint = form.add_sentence(THRESHOLD_HINT, under="threshold")
        self.confirming = _Confirming()
        form.add("confirm", self.confirming, usual={})
        form.add_sentence(CONFIRMING_HINT, under="confirm")
        form = self.map_form
        self.points_said = add_points(form, label=POINTS_LABEL)
        self.map_at = Choice(most=LIST_MOST)
        form.add("design", self.map_at, usual=MAP_AT, label=MAP_AT_LABEL)
        self.run_button, self.map_button = page_button(RUN_REPORT_WORDS, self), page_button(RUN_MAP_WORDS, self)
        self.run_button.clicked.connect(lambda: self.report_pressed.emit())
        self.map_button.clicked.connect(lambda: self.map_pressed.emit())
        for form, button in ((self.report_form, self.run_button), (self.map_form, self.map_button)):
            box.addWidget(form)
            box.addWidget(button, 0, Qt.AlignLeft)
            form.edited.connect(self._edited)
        for ticks in (self.designs, self.map_form.rows["cell"].widget, self.confirming):
            ticks.joined.connect(self.joined)
        self.view = IdentifiabilityView(self)
        self.view.joined.connect(self.joined)
        box.addWidget(self.view)
        self.offer(None)

    @property
    def forms(self) -> tuple:
        """The page's forms, in its order."""
        return self.report_form, self.map_form

    # ── what it offers ──
    def stands_on(self) -> "str | None":
        """The posterior its rows are about, by its id; None while none is in use."""
        return None if self._offered is None else self._offered.posterior

    def offer(self, offered: "Offered | None", *, waits: bool = False) -> bool:
        """Stand on ``offered``: None with no posterior on sets of recordings in use, or, with ``waits``, with one that is
        read once the run in hand is over. For the posterior it stood on last every choice stays; for another, the rows
        about the last one are put back as they open, and the points too where the cells are others. True when a choice
        a person had made was put back or could not be kept, which ``notice`` then says."""
        last, self._offered = self._stood, offered
        for part in (*self.forms, self.run_button, self.map_button):
            part.setVisible(offered is not None)
        if offered is None:
            self.title.setText(TITLE)
            self.lead.set_text(WAITS_LEAD if waits else NO_POSTERIOR_LEAD)
            self.say("")
            self.view.clear()
            self._judge_buttons()
            return False
        self._stood = offered
        self._offering = True
        try:
            again = last is None or last.posterior != offered.posterior
            other_cells = again and (last is None or last.cells != offered.cells)
            stay = {"threshold", "prior_draws"} if other_cells else {"threshold", "prior_draws", "cell"}
            altered = [] if last is None or not again else [
                row.label_text() for form in self.forms for key, row in form.rows.items()
                if key not in stay and row.is_shown() and not row.at_usual()]
            gone = self._offer_rows(offered, again, other_cells)
        finally:
            self._offering = False
        self.title.setText(TITLE_OF.format(offered.label))
        self.lead.set_text(NARROWED_LEAD if offered.narrowed else LEAD)
        self.threshold_hint.set_text(threshold_words(offered))
        self.points_said.set_text(POINTS_HINT if offered.cells else NO_CELL_HINT)
        self._show_rows()
        self._say()
        self._judge_buttons()
        if altered:
            self.say(PUT_BACK_TEXT.format(offered.label, ", ".join(altered)))
        elif gone:
            self.say(GONE_TEXT.format(", ".join(f"'{words}'" for words in gone)))
        elif again:
            self.say("")
        return bool(altered or gone)

    def _offer_rows(self, offered: Offered, again: bool, other_cells: bool) -> list:
        """Each row offered what ``offered`` holds, put back as it opens with ``again`` (the points with ``other_cells``);
        the words of what was chosen and is there no longer."""
        gone = [*self.designs.offer(offered.designs, fresh=offered.usual, again=again)]
        self.report_form.rows["design"].set_usual(offered.usual)
        gone += self.confirming.offer(offered.left_out, offered.confirming, again=again)
        gone += offer_points(self.map_form, offered.cells, again=other_cells)
        usual = MAP_AT if any(name == MAP_AT for name, _words in offered.designs) else (
            offered.designs[0][0] if offered.designs else None)
        was, words = self.map_at.currentData(), self.map_at.currentText()
        listed = [(self.map_at.itemData(at), self.map_at.itemText(at)) for at in range(self.map_at.count())]
        if again or listed != list(offered.designs):
            self.map_at.blockSignals(True)
            self.map_at.clear()
            for name, said in offered.designs:
                self.map_at.addItem(said, name)
            found = -1 if again else self.map_at.findData(was)
            self.map_at.setCurrentIndex(found if found >= 0 else self.map_at.findData(usual))
            self.map_at.blockSignals(False)
            self.map_at.say_whole()
            if found < 0 and not again and was is not None and words not in gone:
                gone.append(words)
        self.map_form.rows["design"].set_usual(usual)
        return gone

    def _show_rows(self) -> None:
        """The rows the posterior in use has: a narrowed one's report has none, and the confirming posteriors stand once a
        threshold is typed, where the training left a variable out of some designs."""
        offered, rows = self._offered, self.report_form.rows
        whole = offered is not None and not offered.narrowed
        rows["design"].set_shown(whole)
        rows["threshold"].set_shown(whole)
        rows["confirm"].set_shown(whole and bool(offered.left_out) and bool(rows["threshold"].widget.text().strip()))
        self.report_form.setVisible(whole)

    def say(self, sentence: str) -> None:
        """Say ``sentence`` over the forms as a warning, until a choice is made; "" for nothing."""
        self.notice.set_sentence(sentence)
        self.notice.setVisible(bool(sentence))

    def _edited(self) -> None:
        """A choice made: the rows it brings or takes away, and what it breaks under its own; a notice has been read."""
        if self._offering:
            return
        self.say("")
        self._show_rows()
        self._say()

    # ── what its choices break ──
    def report_problems(self) -> dict:
        """What the report's rows break, by their keys, in their order."""
        offered, rows, found = self._offered, self.report_form.rows, {}
        if offered is None or offered.narrowed:
            return found
        if not rows["design"].value():
            found["design"] = NO_DESIGN_TEXT
        try:
            threshold = self._threshold()
        except Refusal as refused:
            found["threshold"], threshold = refused.message, None
        if threshold is not None and rows["confirm"].is_shown():
            said = self._confirming_problem()
            if said:
                found["confirm"] = said
        return found

    def _threshold(self) -> "float | None":
        value = number_or_blank(self.report_form.rows["threshold"].widget, "threshold")
        return None if value is None else require_between("threshold", value, 0, 1, open_lo=True, open_hi=True)

    def _confirming_problem(self) -> str:
        """The first pick that could confirm nothing of the variable it stands for, "" for none."""
        offered = self._offered
        held = {one.id: one for one in offered.confirming}
        for name, ident in self.confirming.value_or_none().items():
            one, wanted = held[ident], tuple(other for other in offered.variables if other != name)
            if one.narrowed:
                return NARROWED_CONFIRMS_TEXT.format(one.label)
            if set(one.variables) != set(wanted):
                return NOT_WITHOUT_TEXT.format(one.label, variables_words(one.variables), name, variables_words(wanted))
        return ""

    def map_problems(self) -> dict:
        """What the map's rows break, by their keys."""
        return {} if self._offered is None else points_problems(self.map_form)

    def _say(self) -> None:
        """Under each row what it breaks, and under the designs and the map's design why one ticked cannot be read."""
        troubles = {} if self._offered is None else self._offered.troubles
        ticked = [troubles[name] for name in self.designs.value_or_none() if name in troubles]
        at = self.map_at.currentData()
        say_problems(self.report_form, self.report_problems(), {"design": " ".join(ticked)} if ticked else {})
        say_problems(self.map_form, self.map_problems(), {"design": troubles[at]} if at in troubles else {})

    # ── what a press hands its stage ──
    def report_arguments(self) -> dict:
        """The designs and, with a threshold, the threshold; nothing for a narrowed posterior."""
        if self._offered.narrowed:
            return {}
        given, threshold = {"designs": self.report_form.rows["design"].value()}, self._threshold()
        return given if threshold is None else {**given, "threshold": threshold}

    def picked(self) -> dict:
        """The posteriors picked to confirm, by their variables: none while their row is off the page."""
        return self.confirming.value_or_none() if self.report_form.rows["confirm"].is_shown() else {}

    def map_arguments(self) -> dict:
        return points_arguments(self.map_form)

    def map_design(self) -> "str | None":
        """The design the map is read at, by its name."""
        return self.map_at.currentData()

    # ── the page ──
    def mark(self, form: Form, key: "str | None", sentence: str) -> "QWidget | None":
        """Stand ``sentence`` under the row ``key`` of ``form`` as a refusal, until the row is edited; the row's control
        that takes the keyboard, or None where the form shows no such row."""
        return mark_row(form, key, sentence)

    def ease(self) -> None:
        """The disk was read again: a refusal stands no longer as an error."""
        for form in self.forms:
            form.ease()

    def set_ready(self, ready: bool) -> None:
        """Whether a posterior is in use and no run is live, so that a button can start one."""
        self._ready = ready
        self._judge_buttons()

    def lock(self, locked: bool) -> None:
        """A run locks the two forms and their buttons; what is shown stays."""
        self._locked = locked
        for form in self.forms:
            form.setEnabled(not locked)
        self._judge_buttons()

    def _judge_buttons(self) -> None:
        for button in (self.run_button, self.map_button):
            button.setEnabled(self._ready and not self._locked and self._offered is not None)

    def fit(self, width: int) -> None:
        for form in self.forms:
            form.fit(width)

    def stops(self) -> list:
        """What the Tab key stops at, in the page's order."""
        return [*self.report_form.stops(), self.run_button, *self.map_form.stops(), self.map_button, *self.view.stops()]


def mark_row(form: Form, key: "str | None", sentence: str) -> "QWidget | None":
    """Stand ``sentence`` under the row ``key`` of ``form`` as a refusal, until the row is edited. The control of the row
    that takes the keyboard, the form itself for a row with none; None where the form shows no such row."""
    row = form.rows.get(key)
    if row is None or row.widget is None or not row.is_shown() or form.isHidden():
        return None
    row.mark(sentence)
    return row.focus_target() or form
