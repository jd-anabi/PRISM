"""Step 4, Checks: whether the posterior in use, trained on sets of recordings, can be trusted. The pass rule decides,
a block for each of its three designs (each running its calibration and its predictive check there, and passing only
when both pass), under the headline that counts the designs passed; the step check, the use of each part of the input
and the timing of a short fit inform, and the card test is a tool, a row each in one table under them. A narrowed
posterior is checked at its round's design alone: the rule's three designs do not apply to it, and a fourth block, at
its round's design, decides.

A design's name opens its result page in the place of the step's page, with "All checks" to go back, once a record
decides it. Each block and each row has its button; the foot's main button runs the pass rule at every design, or at
a narrowed posterior's round's design.

What the data can tell of each parameter stands last in the table: the identifiability report and the local map, whose
rows open one page of their own (``report_page``) in the place of the list and the form, with "Back to the checks" to go
back. The page reads files and records alone; its two buttons start its runs, as a check's.

What the page shows is read when it is shown, when a run ends and when Records changes the store, by the screen's one
reading of what the checks need; never while a run is live, when the page shows what was read last. A design's result
page, its figures among it, is made at a reading, from the records that decide it. What the report's page offers is read
with them, whether it is open or not, so that opened while a run is live it stands on the last reading: the designs the
posterior in use can be read at, with the recordings they hold now, against which a saved report is told current, or of
other recordings, or of a file changed since; one at a design no reading has looked at yet is shown with words that say
so.

Every run is a stage of the set path, imported as its press starts it, never as the window opens. The pass rule's
sizes are its full ones, the only sizes that decide a design; the two sizes a person may set, the step check's and the
use of each part of the input's, stand on the page's form. A press of a check of the posterior remembers the
posterior, the one key of the step, for Home's "Continue with these".
"""
import random
from dataclasses import replace
from types import SimpleNamespace

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from core import config, experiments
from core.refusals import Refusal
from core.SBI import check_sets

from ... import check_lineage, check_readings, check_scratch, design, fonts, record_words, remembered, set_readings
from ... import style
from ...chain import variables_of
from ...check_catalogue import (AGAIN_WORDS, ALL_THREE_WORDS, DESIGN_KEY, DESIGNS, OPEN_PAGE_WORDS, ROUND, RUN_WORDS,
                                SET_GROUPS, design_of, set_entry)
from ...memory_limit import limit_words, memory_limit_in_force
from ...reported import reported
from ...run.controller import controller
from ...run.model import RunSpec
from ...step_facts import NEEDS_A_PRIOR, NEEDS_A_PRIOR_BLOCKS, Fact, set_posterior_in_use, variables_words
from ...widgets.marker import Marker
from ...widgets.page import Sentence
from . import check_forms
from .check_page import DesignBlock, DesignPage
from .report_page import NOW_TEXT, Confirming, Offered, ReportPage, cells_holding, cells_read
from .step_page import StepPage

TITLE = "Checks"
SENTENCE = "Whether the posterior in use can be trusted. The pass rule decides; the other checks inform."
#: The main button for a narrowed posterior, which is checked at its round's design alone.
ROUND_MAIN_WORDS = "Run the pass rule at its round's set"
#: The link above a design's result page that goes back to the step's page.
ALL_CHECKS_WORDS = "All checks"
#: The same link above the report's page.
BACK_WORDS = "Back to the checks"
#: What stops the checks of a posterior: none in use, or one of the earlier design, which they do not read.
NO_POSTERIOR_BLOCKS = "needs a posterior"
NOT_ON_SETS_POSTERIOR_TEXT = ("The posterior in use was not trained on sets of recordings, and these checks read "
                              "only one that was: train one in step 3, or load a saved one.")
NOT_ON_SETS_POSTERIOR_BLOCKS = "the posterior in use is not one of sets of recordings"
#: What a run of the pass rule writes, said before it starts.
WRITES_TEXT = ("Each set writes its calibration's record, its predictive check's and the pass rule's own, under "
               "Records.")
#: What the round's block says of its design, which no experiment file names.
ROUND_ABOUT_TEXT = "The recordings of the observation the round narrowed the posterior on."
#: What the block of a design says whose recordings are those of a design before it.
SAME_RECORDINGS_TEXT = "The same recordings as '{}', so the pass rule checks them once."
#: The design the step check is read at for an amortized posterior.
BENCH = "bench"
#: A check's seed is drawn at the press, below this, and its record names it.
DRAWN_SEED_BELOW = 2 ** 31
#: The rows of the table of the checks that inform and the tool, in their order, and its columns.
INFORMING = ("step", "input_use", "timing", "card_test")
INFORMING_COLUMNS = ("Informs, and a tool", "State", "Reading")
#: The rows of what the data can tell, whose buttons open the report's page, in their order; and the page's sentences of
#: what the report and the map it shows were made from.
TELLING = ("report", "local_map")
REPORT_FROM_TEXT = "The report of '{}', a posterior of {}, made on {}."
MAP_FROM_TEXT = "The map of '{}', a posterior of {}, made on {}."
#: The settings of the Training step a timing of a short fit is handed, as its stage names them.
TIMED_SETTINGS = ("wall_s", "pass_rows", "validation_rows", "max_passes")
#: The overall verdict's marker: every design passed, one failed, some passed, none yet.
_VERDICT_MARKERS = {"passed": "fine", "failed": "err", "some": "half", "none": "later"}
#: What a drawing holds of the pass rule's records until a block first asks for them.
_NOT_READ = object()


def _left_out(posterior) -> tuple:
    """The variables the training of ``posterior`` left out of some of the designs it drew, in their order: those a
    report can judge the need of. None for a posterior of one variable, which every design holds."""
    variables = variables_of(posterior)
    if len(variables) < 2:
        return ()
    drawn = experiments.drawn_subsets(replace(posterior.experiment, family=posterior.family))
    return tuple(name for name in variables if any(name not in subset for subset in drawn))


class _InformingRow:
    """One row of the table of the checks that inform: the check's ``name``, its state's ``marker`` and ``state``
    word, its ``reading`` and its ``button``, each a widget of the table. The button runs the check, or with ``opens``
    opens the page it stands on, in those words whatever ran."""

    def __init__(self, key: str, grid: QGridLayout, at: int, parent: QWidget, *, opens: str = "") -> None:
        self.key, self._opens = key, opens
        self.name = QLabel(set_entry(key).name, parent)
        self.name.setTextFormat(Qt.PlainText)
        self.name.setWordWrap(True)
        self.marker = Marker("later")
        self.state = QLabel("", parent)
        self.state.setTextFormat(Qt.PlainText)
        cell = QHBoxLayout()
        cell.setContentsMargins(0, 0, 0, 0)
        cell.setSpacing(design.scaled(design.GAP["message_marker"]))
        cell.addWidget(self.marker, 0, Qt.AlignTop)
        cell.addWidget(self.state, 1)
        self.reading = Sentence("")
        self.button = QPushButton(opens or RUN_WORDS, parent)
        grid.addWidget(self.name, at, 0, Qt.AlignTop)
        grid.addLayout(cell, at, 1, Qt.AlignTop)
        grid.addWidget(self.reading, at, 2, Qt.AlignTop)
        grid.addWidget(self.button, at, 3, Qt.AlignTop | Qt.AlignRight)

    def show_row(self, row) -> None:
        """Show ``row`` (None before the first reading): its state with its marker and its date, the reading its line
        holds after them, and the button named for a first run or another."""
        state = row.state if row is not None else "Not run yet"
        self.marker.set_kind(check_readings.SET_STATE_MARKERS.get(state, "later"))
        head, reading = _parts_of(row)
        self.state.setText(head or state)
        self.reading.set_text(reading)
        ran = row is not None and (row.record is not None or bool(row.earlier) or row.when is not None)
        self.button.setText(self._opens or (AGAIN_WORDS if ran else RUN_WORDS))


class _Overview(QWidget):
    """The step's own view under "In use": the headline, the designs' blocks in ``grid`` and the table of the checks that
    inform. Told the body's width, it stands the rule's three designs side by side while the width holds each at its
    least, and one above another when it does not; the round's block stands after them either way. A block's least
    grows with what it comes to say and with the style it takes when first shown, after the width was told: the width
    told last is held, and asked again whenever a block's size changes."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.grid = QGridLayout()
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(design.scaled(design.SIZE["col_gap"]))
        self.grid.setVerticalSpacing(design.scaled(design.GAP["block"]))
        self.placed: list = []
        self.columns = 0
        self._told: "int | None" = None

    def place(self, columns: int) -> None:
        """The blocks laid ``columns`` to a row, in their order."""
        for block in self.placed:
            self.grid.removeWidget(block)
        for at, block in enumerate(self.placed):
            self.grid.addWidget(block, at // columns, at % columns, Qt.AlignTop)
        for column in range(len(DESIGNS)):
            self.grid.setColumnStretch(column, 1 if column < columns else 0)
        self.columns = columns

    def fit(self, width: int) -> None:
        self._told = width
        self._arrange()

    def _arrange(self) -> None:
        if self._told is None:
            return
        least = max((block.minimumSizeHint().width() for block in self.placed), default=0)
        side_by_side = len(DESIGNS) * least + (len(DESIGNS) - 1) * self.grid.horizontalSpacing() <= self._told
        columns = len(DESIGNS) if side_by_side else 1
        if columns != self.columns:
            self.place(columns)

    @reported(QWidget.event)
    def event(self, event) -> bool:
        if event.type() == QEvent.LayoutRequest:
            self._arrange()
        return super().event(event)


def _parts_of(row) -> tuple[str, str]:
    """A row's line in its two parts: its state with its date, and the reading after them; nothing before the first
    reading."""
    if row is None:
        return "", ""
    head, _stop, reading = row.line.partition(". ")
    return head.removesuffix("."), reading.strip()


class ValidatePanel(StepPage):
    """Step 4. ``headline`` and ``headline_sentence`` stand over the designs, ``verdict_marker`` beside the headline;
    ``blocks`` holds each design's block by its check's key, the rule's three then the round's; ``informing`` each row
    of the table of the checks that inform, by its key, and ``telling`` those of what the data can tell; ``design_page``
    is a design's result page, shown in the place of ``overview`` under ``back``, "All checks", and ``report_page`` the
    report's and the map's, shown in the place of the form too; ``open_key`` is the check whose page is open (None for
    the step's page itself). The page reads what the checks need at its own readings, so the screen does not read them
    again while it is in sight."""

    #: Whether the page's reading reads what the checks need, which the screen then leaves to it while it is in sight.
    reads_the_checks = True

    def __init__(self, screen, parent=None):
        super().__init__(screen, TITLE, SENTENCE, step="checks", parent=parent)
        self.open_key: "str | None" = None
        self._abouts: dict = {}
        self._abouts_for: "str | tuple | None" = None  # what those were read for (``_in_use``); None before any reading
        self._read_for: "tuple | None" = None  # what step 1 and step 3 held at the last reading; None once that is told
        self._judged_at: "str | None" = None  # the design such a posterior's narrowing is judged at; None: not known
        self._same: dict = {}               # by its name, the design before it whose recordings a design's are, or None
        self._three: dict = {}               # each design of the rule as last read: (its experiment, why it is not read)
        self._told_for: "str | None" = None  # the posterior what follows was read for, by its id
        self._now: dict = {}                 # what each design looked at held then, by its name and by its file's; None
                                             # for one that cannot be read
        self._others: tuple = ()             # the model's other experiments it can be read at
        self._confirming: tuple = ()         # the posteriors that could confirm its claims
        self._cells: dict = {}               # what each of the model's cell files held then
        self._moved = False                  # whether the last reading moved a choice on the report's page
        self._shown: dict = {}               # what the report's page shows of each of its records
        self._asked: "str | None" = None     # the button of the report's page pressed last, for a refusal of its run
        self.overview = _Overview(self)
        box = QVBoxLayout(self.overview)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(design.scaled(design.GAP["block"]))
        verdict = QHBoxLayout()
        verdict.setContentsMargins(0, 0, 0, 0)
        verdict.setSpacing(design.scaled(design.GAP["message_marker"]))
        self.verdict_marker = Marker("later")
        verdict.addWidget(self.verdict_marker, 0, Qt.AlignTop)
        lines = QVBoxLayout()
        lines.setContentsMargins(0, 0, 0, 0)
        lines.setSpacing(design.scaled(design.GAP["head_lead"]))
        self.headline = style.set_class(QLabel(""), cls="head")
        self.headline.setTextFormat(Qt.PlainText)
        self.headline.setFont(fonts.inter("head"))
        self.headline.setWordWrap(True)
        self.headline_sentence = Sentence("")
        lines.addWidget(self.headline)
        lines.addWidget(self.headline_sentence)
        verdict.addLayout(lines, 1)
        self.headline_block = QWidget(self.overview)
        self.headline_block.setLayout(verdict)
        box.addWidget(self.headline_block)
        self.blocks = {}
        for name in (*DESIGNS, ROUND):
            key = DESIGN_KEY.format(name)
            block = DesignBlock(key, self.overview)
            block.opened.connect(self.open_check)
            block.pressed.connect(self._design_pressed)
            self.blocks[key] = block
        self.overview.placed = list(self.blocks.values())
        self.overview.place(len(DESIGNS))
        box.addLayout(self.overview.grid)
        table = QGridLayout()
        table.setContentsMargins(0, 0, 0, 0)
        table.setHorizontalSpacing(design.scaled(design.SIZE["col_gap"]))
        table.setVerticalSpacing(design.scaled(design.GAP["gate_rows"]))
        for column, title in enumerate(INFORMING_COLUMNS):
            head = style.set_class(QLabel(title, self.overview), cls="small")
            head.setTextFormat(Qt.PlainText)
            table.addWidget(head, 0, column)
        table.setColumnStretch(2, 1)
        self.informing = {key: _InformingRow(key, table, at, self.overview)
                          for at, key in enumerate(INFORMING, start=1)}
        for row in self.informing.values():
            row.button.clicked.connect(lambda _checked=False, key=row.key: self._informing_pressed(key))
        at = len(INFORMING) + 1
        table.setRowMinimumHeight(at, design.scaled(design.GAP["block"]))
        for column, title in enumerate((SET_GROUPS[-1], *INFORMING_COLUMNS[1:])):
            head = style.set_class(QLabel(title, self.overview), cls="small")
            head.setTextFormat(Qt.PlainText)
            table.addWidget(head, at + 1, column)
        self.telling = {key: _InformingRow(key, table, row, self.overview, opens=OPEN_PAGE_WORDS)
                        for row, key in enumerate(TELLING, start=at + 2)}
        for row in self.telling.values():
            row.button.clicked.connect(lambda _checked=False, key=row.key: self.open_check(key))
        box.addLayout(table)
        self.back = style.set_class(QPushButton(ALL_CHECKS_WORDS, self), cls="link")
        self.back.setCursor(Qt.PointingHandCursor)
        self.back.clicked.connect(lambda: self.open_check(None))
        self.design_page = DesignPage(self)
        self.design_page.pressed.connect(self._design_pressed)
        self.report_page = ReportPage(self)
        self.report_page.report_pressed.connect(lambda: self._told_pressed("report"))
        self.report_page.map_pressed.connect(lambda: self._told_pressed("local_map"))
        self.report_page.joined.connect(self._a_stop_joined)
        at = self._body.indexOf(self.in_use) + 1
        self._body.insertWidget(at, self.overview)
        self._body.insertWidget(at + 1, self.back, 0, Qt.AlignLeft)
        self._body.insertWidget(at + 2, self.design_page)
        self._body.insertWidget(at + 3, self.report_page)
        for part in (self.back, self.design_page, self.report_page):
            part.setVisible(False)
        check_forms.build_form(self.form)
        self.refresh_local_gates()

    # ── what a plan fills ──
    def plan_fields(self) -> dict:
        """The rows a plan fills: the step check's observations and the use of each part of the input's rows."""
        return {key: self.form.rows[key] for key in check_forms.PLAN_ROWS}

    def plan_read(self, applied: bool) -> dict:
        """What the checks' runs read of this step: the two sizes as the form holds them, the step check's and the use of
        each part of the input's (the pass rule runs at its full sizes alone); the step holds nothing a later step's run
        reads."""
        return {} if applied else {key: row.value() for key, row in self.plan_fields().items()}

    # ── what is in use ──
    def _held_records(self) -> tuple:
        session = getattr(self._screen, "session", None)
        return getattr(session, "inf_prior", None), getattr(session, "posterior", None)

    def _set_posterior(self):
        """The posterior in use when it was trained on sets of recordings, else None."""
        posterior = self._held_records()[1]
        return posterior if posterior is not None and set_readings.is_sets(getattr(posterior, "manifest", None)) else None

    def _narrowed(self) -> bool:
        posterior = self._set_posterior()
        return posterior is not None and set_readings.is_narrowed(posterior.manifest)

    def in_use_words(self) -> tuple:
        """The posterior in use, as the Training step names a set posterior: its label, and its kind, the experiment it
        was trained for and its prior; nothing with none."""
        prior, posterior = self._held_records()
        if posterior is None:
            return "", ""
        manifest = getattr(posterior, "manifest", None)
        label = record_words.label_of(posterior)
        if not set_readings.is_sets(manifest):
            return label, ""
        parents = getattr(manifest, "parents", None)
        trained = parents.get("prior") if isinstance(parents, dict) else None
        named = (getattr(prior, "name", None) or record_words.label_of(prior)
                 if prior is not None and trained == getattr(prior, "id", None) else "")
        return set_posterior_in_use(label, set_readings.posterior_kind(manifest), set_readings.experiment_of(manifest),
                                    named)

    # ── the rows, as the screen last read them ──
    def _rows(self) -> "tuple | None":
        rows = getattr(self._screen, "check_rows", None)
        return rows() if callable(rows) else None

    def _by_key(self) -> dict:
        return {row.key: row for row in self._rows() or ()}

    def _summary(self):
        summary = getattr(self._screen, "checks_summary", None)
        return summary() if callable(summary) else None

    def _passed(self) -> int:
        return sum(row.state == "Passed" for key, row in self._by_key().items() if key in self.blocks)

    def _draw(self, *, read: bool) -> None:
        """The headline, each design's block and the table of the checks that inform, from the screen's last reading
        and what is in use now; a design's result page, figures and all, is made only at a reading (``read``)."""
        summary = self._summary()
        self.headline.setText(summary.headline if summary is not None else "")
        self.headline_sentence.set_text(
            summary.sentence if summary is not None else "")
        self.headline_block.setVisible(summary is not None)
        self.verdict_marker.set_kind(_VERDICT_MARKERS[self._verdict(summary)])
        by_key = self._by_key()
        narrowed = self._narrowed()
        abouts = self._abouts_in_use()
        readings = _NOT_READ                 # what the pass rule's records say, read once for every block
        for key, block in self.blocks.items():
            row = by_key.get(key)
            name = design_of(key)
            figures = ()
            if row is not None and row.state != "Does not apply":
                if readings is _NOT_READ:
                    readings = self._design_readings()
                reading = (next((one for one in readings.designs if one.design == name), None)
                           if readings is not None else None)
                figures = check_readings.design_figures(
                    name, *((reading.least, reading.floor, reading.flagged, reading.read) if reading is not None
                            else (None, None, None, None)), judged_at=self._judged_in(readings))
            about = abouts.get(name, ROUND_ABOUT_TEXT if name == ROUND else "")
            same = self._same.get(name) if about else None
            block.show_row(row, about=about if same is None else (
                f"{about} {SAME_RECORDINGS_TEXT.format(check_readings.design_words(same))}"), figures=figures)
            block.setVisible(name != ROUND or narrowed)
        for key, line in self.informing.items():
            line.show_row(by_key.get(key))
        for key, line in self.telling.items():
            line.show_row(self._told_row(key))
        self._show_told()
        self._enable_buttons()
        if read and self.open_key is not None:
            self._show_design(self.open_key)

    def _verdict(self, summary) -> str:
        if summary is None or self._set_posterior() is None or not summary.of:
            return "none"
        if summary.failed:
            return "failed"
        if summary.passed == summary.of:
            return "passed"
        return "some" if summary.passed else "none"

    def _design_readings(self):
        """What the pass rule's records say of the posterior in use, design by design, from the screen's last reading;
        None when nothing is read or nothing is in use."""
        kept = getattr(self._screen, "checks_held", None)
        held = getattr(self._screen, "set_in_use", lambda: None)()
        if kept is None or held is None:
            return None
        return check_lineage.design_readings(held, kept.records, kept.files)

    def _goes_on(self) -> bool:
        goes_on = getattr(self._screen, "goes_on_from", None)
        return not callable(goes_on) or goes_on(self.step)

    def _enable_buttons(self) -> None:
        """Each button greyed while a run is live or what its check reads is not in use: a posterior trained on sets of
        recordings for the designs, the step check and the use of each part of the input; a prior and an experiment for
        the timing; a model of one's own configured for the card test. All of them while what is in use can no longer be
        gone on from, its model not being what it was."""
        live = controller().is_live() or not self._goes_on()
        posterior = self._set_posterior() is not None
        for block in self.blocks.values():
            block.button.setEnabled(posterior and not live)
        self.design_page.again.setEnabled(posterior and not live)
        session = getattr(self._screen, "session", None)
        draft = getattr(session, "draft", None)
        experiment = isinstance(getattr(draft, "experiment", None), str) and bool(draft.experiment)
        ready = {"step": posterior, "input_use": posterior,
                 "timing": self._held_records()[0] is not None and experiment,
                 "card_test": getattr(session, "cfg", None) is not None and experiment}
        for key, line in self.informing.items():
            line.button.setEnabled(ready[key] and not live)
        for line in self.telling.values():
            line.button.setEnabled(posterior)            # it opens a page, which locks its own while a run is live
        self.report_page.set_ready(posterior and not live)

    # ── what a page answers ──
    def main_words(self) -> str:
        """The pass rule at every design; for a narrowed posterior, at its round's design."""
        return ROUND_MAIN_WORDS if self._narrowed() else ALL_THREE_WORDS

    def main_pressed(self) -> None:
        """Run the pass rule at every design, or at a narrowed posterior's round's design: one run either way."""
        self._asked = None
        self._run_the_rule(None)

    def facts_from_form(self) -> tuple:
        """What stops the pass rule (no prior, no posterior, or one not trained on sets of recordings), what it does and
        writes, the memory limit, that nothing else can run meanwhile, the earlier steps' changes not applied, and what
        it says of the plan in use. A size of the form that breaks its rule is said under its field, and stops its own
        check alone."""
        prior, posterior = self._held_records()
        blocks = []
        if prior is None and posterior is None:
            blocks.append(Fact("lock", NEEDS_A_PRIOR, NEEDS_A_PRIOR_BLOCKS))
        elif posterior is None:
            blocks.append(Fact("lock", check_lineage.RULE_NEEDS_POSTERIOR_TEXT, NO_POSTERIOR_BLOCKS))
        elif self._set_posterior() is None:
            blocks.append(Fact("lock", NOT_ON_SETS_POSTERIOR_TEXT, NOT_ON_SETS_POSTERIOR_BLOCKS))
        found = check_forms.problems(self.form)
        for key, row in self.form.rows.items():
            row.set_line("err" if key in found else "", found[key][0] if key in found else "")
        said = [] if self._narrowed() else [Fact("info", self._what_runs())]
        said += [Fact("info", WRITES_TEXT), Fact("info", limit_words(memory_limit_in_force())),
                 Fact("info", check_readings.ONE_AT_A_TIME_TEXT)]
        others = tuple(Fact("warn", words) for words in self._others_pending() if words)
        return (*blocks, *said, *others, *self.plan_lines())

    def _what_runs(self) -> str:
        """That the pass rule reads every design, with its time where one was measured on the model and the sets in use, and
        else what the sets hold, as the last reading found them."""
        read = [held for held, _why in self._three.values()] if self._abouts_for == self._in_use() else []
        whole = len(read) == len(DESIGNS) and None not in read
        sets = tuple((len(held.recordings), sum(one.length for one in held.recordings))
                     for name, held in zip(self._three, read) if self._same.get(name) is None) if whole else ()
        variables = len(read[0].channels) if whole and check_readings.timed(self._model_held(), sets) else None
        return check_readings.all_three_text(self._passed(), variables, sets)

    def region_stops(self) -> list:
        """What the Tab key stops at under what the step holds: each design's block and each row's button, or, with a
        design's result page or the report's page open, the way back and the page."""
        if self.open_key is not None:
            page = self.report_page if self.open_key in self.telling else self.design_page
            return [self.back, *page.stops()]
        return [*(stop for block in self.blocks.values() if block.isVisible() for stop in block.stops()),
                *(line.button for line in (*self.informing.values(), *self.telling.values()))]

    def first_focus(self):
        """With the report's page open, its way back; else the form's first setting."""
        return self.back if self.open_key in self.telling else super().first_focus()

    def to_the_form(self) -> None:
        """The form in sight: the report's page, which stands in its place, goes back first."""
        if self.open_key in self.telling:
            self.open_check(None)
        super().to_the_form()

    def refresh_local_gates(self) -> None:
        """What is in use, the headline, the blocks and the table, from the last reading and what is in use now; no
        reading. Another experiment or posterior in use than the last reading's marks the page to read again: soon while
        it is shown, else at its next showing."""
        self._draw(read=False)
        if self._read_for is not None and any(now is not then for now, then in zip(self._held(), self._read_for)):
            self._read_for = None
            self.read_soon()
        super().refresh_local_gates()

    def set_controls_enabled(self, enabled: bool) -> None:
        """A run locks the form, the foot's two buttons, every check's button and what the report's page sets."""
        self.report_page.lock(not enabled)
        super().set_controls_enabled(enabled)
        self._enable_buttons()

    # ── a check's own page ──
    def open_check(self, key: "str | None") -> None:
        """Open the page of the check ``key`` in the place of the step's page, the keyboard on the way back: a design's
        result page, or the report's page, which stands in the place of the form too, for the report and the map. None
        for the step's page again, the keyboard on that design's link or on the row's button. KeyError for a key of
        neither, before anything moves."""
        if key is not None and key not in self.telling:
            self.blocks[key]                 # noqa: B018 -- refused before anything moves
        left, self.open_key = self.open_key, key
        tells = key in self.telling
        if tells:
            if not controller().is_live():
                if self._abouts_for != self._in_use():
                    self._abouts = self._read_abouts()
                self._read_designs()
            self._offer_told()
            self._show_told()
        elif key is not None:
            self._show_design(key)
        self.back.setText(BACK_WORDS if tells else ALL_CHECKS_WORDS)
        self.overview.setVisible(key is None)
        self.form.setVisible(not tells)
        self.back.setVisible(key is not None)
        self.design_page.setVisible(key is not None and not tells)
        self.report_page.setVisible(tells)
        if self._keys_ordered:
            self.order_the_keys()
        self.redraw()
        if not self.isVisible():
            return
        if key is not None:
            self.back.setFocus(Qt.OtherFocusReason)
        elif left is not None:
            came_from = self.telling[left].button if left in self.telling else self.blocks[left].name_link
            if came_from.isVisible():
                came_from.setFocus(Qt.OtherFocusReason)

    def _show_design(self, key: str) -> None:
        kept = getattr(self._screen, "checks_held", None)
        posterior = self._set_posterior()
        self.design_page.show_design(key, self._by_key().get(key), about=self._abouts_in_use().get(design_of(key), ""),
                                     posterior=record_words.label_of(posterior) if posterior is not None else "",
                                     records=kept.records if kept is not None else (), model=self._model_held())

    # ── the readings ──
    def read_facts(self) -> None:
        """The page's one reading. While a run is live nothing is read, and the list and an open report's page are drawn
        from the screen's last reading, which is the newer where a run ended with this step out of sight."""
        if controller().is_live():
            self._draw(read=False)
        super().read_facts()

    def read_disk(self) -> None:
        """What the checks need, read by the screen, what step 1's experiment records and its digest before it; each
        design's sentence, for the posterior in use; the designs as they are now, and what the report's page offers; then
        the blocks, the table and an open page drawn from them."""
        self._read_for = self._held()
        for name in ("read_the_experiment", "read_checks"):
            read = getattr(self._screen, name, None)
            if callable(read):
                read()
        self._abouts = self._read_abouts()
        self._read_designs()
        self.report_page.ease()
        self._moved = self._offer_told() if self.open_key in self.telling else False
        self._draw(read=True)

    def _held(self) -> tuple:
        """What step 1 holds, and the posterior in use."""
        return getattr(getattr(self._screen, "session", None), "draft", None), self._set_posterior()

    def _model_held(self) -> str:
        """The model of the configuration in use; "" for none."""
        model = getattr(getattr(getattr(self._screen, "session", None), "cfg", None), "model", None)
        return model if isinstance(model, str) else ""

    def _in_use(self) -> "str | tuple":
        """What the designs are read for: the posterior in use, trained on sets of recordings, by its id; with none, the
        experiment step 1 holds, by its model and its name."""
        posterior = self._set_posterior()
        if posterior is not None:
            return posterior.id
        draft = getattr(getattr(self._screen, "session", None), "draft", None)
        return getattr(draft, "model", None), getattr(draft, "experiment", None)

    def _abouts_in_use(self) -> dict:
        """Each design's own sentence, as last read; none while another posterior is in use than it was read for, or,
        with none in use, another experiment is held, whose designs may be others, until the next reading."""
        return self._abouts if self._abouts_for == self._in_use() else {}

    def _read_abouts(self) -> dict:
        """Each design's own sentence, what its recordings are: with a set posterior in use, the design as its checks
        read it (``set_pass_rule.read_design``: the set of that name of the experiment it was trained for), and with
        none, that of the experiment step 1 holds (``set_readings.sets_to_check``). None for a design that is refused.
        Any other error is raised. Each experiment read, or why it was not, is kept for what the report's page offers;
        with it, of a design whose recordings are those of one before it, which, and the design the narrowing of such a
        posterior is judged at."""
        model, self._three, self._abouts_for = self._model_held(), {}, self._in_use()
        if not model:
            return {}
        posterior, session = self._set_posterior(), self._screen.session
        if posterior is None:
            self._three = {name: (None, read) if isinstance(read, str) else (read, "")
                           for name, read in set_readings.sets_to_check(getattr(session, "draft", None)).items()}
        else:
            from core.SBI import set_pass_rule       # here, not at the top: no window opens on the set path
            for name in DESIGNS:
                try:
                    self._three[name] = (set_pass_rule.read_design(session.cfg, posterior, name, say=False), "")
                except Refusal as refused:           # a design that cannot be read says nothing of itself
                    self._three[name] = (None, refused.message)
        abouts, self._same, before = {}, {}, []
        for name, (read, _why) in self._three.items():
            if read is None:
                continue
            abouts[name] = check_sets.described(read)
            self._same[name] = next((earlier for earlier, theirs in before if check_sets.equal(read, theirs)), None)
            before.append((name, read))
        self._judged_at = self._where_judged()
        return abouts

    def _judged_in(self, readings) -> "str | None":
        """The design a design not run yet says the narrowing is judged at: where its next run's is, by the posterior's
        sets as last read; where those do not say it, the one its records name (two spontaneous recordings for records
        that name none)."""
        if self._judged_at is not None and self._abouts_in_use():
            return self._judged_at
        floor = next((one.floor for one in readings.designs if one.floor is not None), None) if readings else None
        return None if floor is None else floor.get("judged_at") or check_readings.FLOOR_DESIGN

    def _where_judged(self) -> "str | None":
        """The design the narrowing of a posterior of the parameters in use is judged at, by its sets as last read
        (``check_sets.bar_of``); None when the sets that say it cannot be read."""
        cfg = self._screen.session.cfg
        pair, usual = (self._three.get(name, (None, ""))[0] for name in (check_sets.PAIR, check_sets.USUAL))
        if pair is None or usual is None:
            return None
        names = [name for name in (*cfg.params_dict, *cfg.rescale_params) if name not in cfg.assumed_params]
        return check_sets.bar_of(names, pair, usual)[1]

    # ── the report and the map ──
    def _read_designs(self) -> None:
        """What each design the posterior in use is told of, or can be read at, holds now, by its name: the rule's
        three, every other experiment of the model's folder, and any its reports and maps were read at, a twin of a
        design by its own name among them; None for one that cannot be read, or records other variables. With them, what
        the report's page offers: the folder's experiments the checks would read, each once and by the name it was read
        under, so that a design whose file has a twin of the posterior's variables is offered by the name a posterior
        trained without one of them, which confirms, reads it by too; and the posteriors that could confirm a claim,
        where the training left a variable out; and what each cell file of the model holds, read once, for the points
        the page offers and those a map was read at. A narrowed posterior is read at its round's design, which no file
        holds. All of it is read at every reading, the page open or not: the page opened while a run is live stands on
        the last one, and what that one did not look at is not said to be gone or changed."""
        posterior, model = self._set_posterior(), self._model_held()
        self._told_for, self._now, self._cells, self._others, self._confirming = None, {}, {}, (), ()
        if posterior is None or not model:
            return
        self._told_for = posterior.id
        self._cells = cells_read(self._screen.session.cfg)
        if self._narrowed():
            return
        from core.SBI import set_pass_rule
        kept, held = getattr(self._screen, "checks_held", None), getattr(self._screen, "set_in_use", lambda: None)()
        told = check_lineage.designs_told(held, kept.records) if kept is not None and held is not None else ()
        three = {name: read for name, (read, _why) in self._three.items()}
        self._now = {**three, **{read.name: read for read in three.values() if read is not None}}    # by its file's too
        others = []
        for name in (*remembered.experiment_names(config.experiments_folder(model)), *told):
            if name in self._now:
                continue
            try:
                read = set_pass_rule.read_design(self._screen.session.cfg, posterior, name, say=False)
            except Refusal:
                self._now[name] = None
                continue
            if read.name == name or read.name not in self._now:
                others.append(name)
            self._now[name] = self._now[read.name] = read
        self._others = tuple(others)
        self._confirming = self._read_confirming(posterior, model) if _left_out(posterior) else ()

    @staticmethod
    def _read_confirming(posterior, model: str) -> tuple:
        """The posteriors that could confirm a claim, from their records: every other one of the model trained on sets
        of recordings, each with the variables it was trained on; the page refuses one picked that could not."""
        from core.artifacts import default_store
        found = []
        for record in check_lineage.read_records(default_store(), ("posterior",)):
            manifest = record.manifest
            held = SimpleNamespace(kind="posterior", name=manifest.get("name"), body=manifest.get("body"),
                                   created=manifest.get("created"))
            held.manifest = held
            ident, settings = manifest.get("id"), manifest.get("config")
            if (not isinstance(ident, str) or ident == posterior.id or not set_readings.is_sets(held)
                    or not isinstance(settings, dict) or settings.get("model") != model):
                continue
            found.append(Confirming(ident, record_words.label_of(held), set_readings.variables_of(held),
                                    set_readings.is_narrowed(held)))
        return tuple(found)

    def _offer_told(self) -> bool:
        """The report's page stands on the posterior in use and on what the last reading found for it; True when it put
        back a choice a person had made, or could not keep one, which it says."""
        posterior = self._set_posterior()
        if posterior is None:
            return self.report_page.offer(None)
        if self._told_for != posterior.id:           # not read since it came into use
            return self.report_page.offer(None, waits=True)
        narrowed = self._narrowed()
        designs = (ROUND,) if narrowed else (*self._three, *self._others)
        return self.report_page.offer(Offered(
            posterior=posterior.id, label=record_words.label_of(posterior), variables=variables_of(posterior),
            left_out=() if narrowed else _left_out(posterior), narrowed=narrowed,
            designs=tuple((name, check_readings.design_words(name)) for name in designs),
            usual=designs if narrowed else DESIGNS,
            troubles={} if narrowed else {name: why for name, (_read, why) in self._three.items() if why},
            cells=cells_holding(self._screen.session.cfg, self._cells), confirming=self._confirming))

    def _told_row(self, key: str):
        """The row of the report or of the map, from the last reading; None before any. For a posterior not read for yet
        a record of its own that the reading holds is said to be there, its designs' files not compared yet."""
        kept, held = getattr(self._screen, "checks_held", None), getattr(self._screen, "set_in_use", lambda: None)()
        if kept is None or held is None:
            return None
        return check_lineage.told_row(key, held, kept.records, self._now if held.posterior == self._told_for else {},
                                      kept.files)

    def _show_told(self) -> None:
        """The report's page, while it is open: the newest report and map of the posterior in use whose designs hold the
        recordings they were read at, each with what it was made from, and the word of a newer one whose do not; and,
        beside a map's point, that the file of its cell has changed since. One whose designs have not been looked at
        since it was made says that they are not compared yet, and nothing of its cells. For a posterior that came into
        use while a run is live, and is not read for yet, the page names none and offers nothing, and says that it waits;
        and what stands already is not drawn again."""
        if self.open_key not in self.telling:
            return
        posterior, view = self._set_posterior(), self.report_page.view
        kept, held = getattr(self._screen, "checks_held", None), getattr(self._screen, "set_in_use", lambda: None)()
        if posterior is None or posterior.id != self._told_for:
            self.report_page.offer(None, waits=posterior is not None)
            self._shown = {}
            return
        if kept is None or held is None:
            view.clear()
            self._shown = {}
            return
        read = getattr(getattr(posterior, "region", None), "variables", None) or variables_of(posterior)
        label, variables = record_words.label_of(posterior), variables_words(read)
        for key, show, words in (("report", view.show_report, REPORT_FROM_TEXT),
                                 ("local_map", view.show_map, MAP_FROM_TEXT)):
            told = check_lineage.told_of_posterior(key, held, kept.records, self._now, kept.files)
            current = told.current
            stale = " ".join((*(() if told.compared else (check_lineage.NOT_COMPARED_TEXT,)),
                              *(() if told.stale is None else (check_lineage.stale_text(told),))))
            made_from = "" if current is None else words.format(label, variables, check_lineage.made_on(current))
            moved = {} if key == "report" else {
                "moved": check_lineage.cells_since(current, self._cells) if told.compared else {}}
            shown = (None if current is None else current.folder, made_from, stale, moved)
            if self._shown.get(key) != shown:
                show(None if current is None else current.manifest["body"]["results"], made_from=made_from, stale=stale,
                     **moved)
                self._shown[key] = shown

    def _told_pressed(self, key: str) -> None:
        """A button of the report's page: the files and the records are read again first, and what that moved on the
        page, or another posterior come into use, is said there and starts nothing; then what the page's choices break
        is refused under its own row, and the run starts."""
        page = self.report_page
        stood, self._asked = page.stands_on(), key
        self.read_facts()
        posterior = self._set_posterior()
        if posterior is None or self._told_for != posterior.id:
            return                           # the page says so, and the buttons are greyed with it
        if self._moved or page.stands_on() != stood:
            if not self._moved:
                page.say(NOW_TEXT.format(record_words.label_of(posterior)))
            return
        found = page.report_problems() if key == "report" else page.map_problems()
        if found:
            field, sentence = next(iter(found.items()))
            # no design ticked says itself what to do: the table's sentence is of a design's file
            self._refusal(Refusal(sentence, field=field), fix="" if field == "design" else None)
            return
        try:
            (self._start_report if key == "report" else self._start_map)(posterior)
        except Refusal as refused:
            self._refusal(refused)

    def _start_report(self, posterior) -> None:
        """The identifiability report of the posterior in use, at the designs ticked, with the threshold typed and the
        posteriors picked to confirm, each loaded first; a narrowed posterior's at its round's design, with neither."""
        from core.SBI import set_report
        cfg, page = self.session.cfg, self.report_page
        arguments, picked = page.report_arguments(), page.picked()
        if picked:
            arguments["confirming"] = tuple(self._loaded_to_confirm(ident) for ident in picked.values())
        self._remember(self.dispatch(set_report.report_sets, cfg, posterior, device="cuda", **arguments), posterior)

    def _loaded_to_confirm(self, ident: str):
        """The posterior ``ident`` read back; one that cannot be is refused under the confirming posterior."""
        from core.artifacts import default_store
        from core.SBI import set_records
        try:
            return set_records.load_set_posterior(default_store(), self.session.cfg, ident)
        except Refusal as refused:
            raise Refusal(refused.message, field="confirm") from None

    def _start_map(self, posterior) -> None:
        """The local map of the posterior in use at the design chosen, read as the pass rule reads it for the posterior
        and refused as it refuses it, or a narrowed posterior's at its round's design, at the points chosen."""
        from core.SBI import local_map, set_pass_rule
        cfg, page = self.session.cfg, self.report_page
        made_at = (set_pass_rule.round_design(posterior) if self._narrowed()
                   else set_pass_rule.read_design(cfg, posterior, page.map_design()))
        self._remember(self.dispatch(local_map.map_sets, cfg, posterior, made_at, device="cuda",
                                     **page.map_arguments()), posterior)

    def _marked_elsewhere(self, exc) -> bool:
        """A refusal of a run of the report's page stands under that page's own row, in the form of the button pressed,
        the page opened again when it was left; one with no row there is said as every refusal is."""
        if self._asked is None:
            return False
        if self.open_key not in self.telling:
            self.open_check(self._asked)
        page = self.report_page
        target = page.mark(page.report_form if self._asked == "report" else page.map_form, exc.field, exc.message)
        if target is None:
            return False
        self._keyboard_to(target)
        return True

    # ── the checks' runs ──
    def _design_pressed(self, key: str) -> None:
        """A design's button: the pass rule at that design; the round's, at the round's design."""
        self._asked = None
        if key:
            self._run_the_rule(None if design_of(key) == ROUND else design_of(key))

    def _run_the_rule(self, name: "str | None") -> None:
        """The pass rule of the posterior in use at the design ``name``, or at every design (a narrowed posterior's
        round's design) with None, at its full sizes, its seed drawn by the stage and named in its record."""
        posterior = self._set_posterior()
        if posterior is None:
            return                           # the facts say why, and the buttons are greyed with them
        from core.SBI import set_pass_rule
        self._remember(self.dispatch(set_pass_rule.pass_rule_sets, self.session.cfg, posterior, design=name,
                                     device="cuda"), posterior)

    def _informing_pressed(self, key: str) -> None:
        """A row's button: its check, started with what it reads."""
        self._asked = None
        try:
            {"step": self._start_step, "input_use": self._start_input_use, "timing": self._start_timing,
             "card_test": self._start_card_test}[key]()
        except Refusal as refused:
            self._refusal(refused)

    def _start_step(self) -> None:
        """The step check of the posterior in use at its usual set, read as the pass rule reads it for the posterior
        and refused as it refuses it, or a narrowed posterior's at its round's design, at the form's observations."""
        posterior = self._set_posterior()
        if posterior is None:
            return
        arguments = check_forms.call_arguments(self.form, "step")
        from core.SBI import set_checks, set_pass_rule
        cfg = self.session.cfg
        made_at = (set_pass_rule.round_design(posterior) if self._narrowed()
                   else set_pass_rule.read_design(cfg, posterior, BENCH))
        self._remember(self.dispatch(set_checks.step_check_sets, cfg, posterior, made_at, device="cuda", **arguments),
                       posterior)

    def _start_input_use(self) -> None:
        """The use of each part of the input by the posterior in use, by each training of an average, at the form's
        rows."""
        posterior = self._set_posterior()
        if posterior is None:
            return
        arguments = check_forms.call_arguments(self.form, "input_use")
        from core.SBI import set_checks
        self._remember(self.dispatch(set_checks.input_use_sets, self.session.cfg, posterior, device="cuda",
                                     **arguments), posterior)

    def _start_timing(self) -> None:
        """The timing of a short fit of the training the Training step would start: on the prior in use, for the
        experiment and with the statistic sets step 1 holds, at the Training step's settings, its seed the Training
        step's or one drawn."""
        session = self.session
        prior, draft = session.inf_prior, session.draft
        if prior is None or not getattr(draft, "experiment", ""):
            return
        knobs, seed = self._training_settings()
        experiment = draft.read_experiment()
        from core.SBI import set_training
        # the timing takes its frames from the configuration, which step 2 made for the file as it stood then
        cfg = session.cfg.at_frame_interval(experiment.frame_interval)
        self.dispatch(set_training.time_sets, cfg, prior, experiment, sets=draft.sets, learned=draft.learned,
                      seed=random.randrange(DRAWN_SEED_BELOW) if seed is None else seed, device="cuda", **knobs)

    def _training_settings(self) -> tuple:
        """The Training step's settings a timing is handed, read through its rules (the first broken is refused under
        its own key), and its seed, None when none is typed."""
        panel = getattr(self._screen, "posterior_panel", None)
        rows = panel.form.rows
        found = panel.problems()
        for key in (*TIMED_SETTINGS, "seed"):
            if key in found:
                raise Refusal(found[key][1], field=key)
        return {key: rows[key].value() for key in TIMED_SETTINGS}, rows["seed"].value()

    def _start_card_test(self) -> None:
        """The card test on the configuration in use, for the experiment step 1 holds, in a scratch store, from a seed drawn
        now."""
        cfg, draft = getattr(self.session, "cfg", None), self.session.draft
        if cfg is None or not getattr(draft, "experiment", ""):
            return
        self.dispatch(check_scratch.set_card_check, cfg, draft.read_experiment(), seed=random.randrange(DRAWN_SEED_BELOW))

    def _remember(self, started: bool, posterior) -> None:
        """A check of ``posterior`` that started remembers it as the posterior last checked, for Home."""
        ident = getattr(posterior, "id", None)
        if started and isinstance(ident, str) and ident:
            remembered.put_many([(remembered.SETS_POSTERIOR_KEY, ident)])

    def run_spec(self, fn, *args, **kwargs) -> RunSpec:
        """A check's run: named for its check, at its key and its sizes, with the plan in use."""
        key = self._check_of(fn, args, kwargs)
        if key is None:
            return super().run_spec(fn, *args, **kwargs)
        plan = self._screen.plan_entry() if self._screen is not None else None
        sizes = {name: kwargs[name] for name in check_forms.PLAN_ROWS if name in kwargs}
        return check_forms.check_spec(key, sizes=sizes, plan=plan)

    @staticmethod
    def _check_of(fn, args, kwargs) -> "str | None":
        """The check whose stage ``fn`` is, called with ``args`` and ``kwargs``, each stage looked up where it lives now:
        the pass rule's by the design it is handed (every design with none, a narrowed posterior's round's); None for
        none. Asked at a press alone, so the set path is imported here, as the run starts."""
        from core.SBI import local_map, set_checks, set_pass_rule, set_report, set_training
        if fn is set_pass_rule.pass_rule_sets:
            design_name = kwargs.get("design")
            if design_name is not None:
                return DESIGN_KEY.format(design_name)
            posterior = args[1] if len(args) > 1 else None
            narrowed = set_readings.is_narrowed(getattr(posterior, "manifest", None))
            return DESIGN_KEY.format(ROUND) if narrowed else check_forms.ALL_DESIGNS_KEY
        stages = {"step": set_checks.step_check_sets, "input_use": set_checks.input_use_sets,
                  "timing": set_training.time_sets, "card_test": check_scratch.set_card_check,
                  "report": set_report.report_sets, "local_map": local_map.map_sets, "rough": local_map.rough_sets}
        return next((key for key, stage in stages.items() if fn is stage), None)
