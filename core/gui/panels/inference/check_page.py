"""The two parts of the Checks step that stand for one design of the pass rule: its block on the step's page, and its
result page, in the place of the page's checks, with "All checks" to go back.

A design's block names the design, which opens its result page once a record decides it, says what it is (its
experiment's own sentence), its state and when it was read, its three figures (the calibration's least coverage, the
floor and the predictive check's flagged count, each against what it is held to) and its button. The result page says
the design's state in its heading, for a posterior of several variables a line for each set of them the design was
decided for, then each of its checks in a section of its own: the calibration's coverage of each parameter at four
levels against its line, the floor, and the predictive check with its references, reported and never judged, its warning
that it is not sharp, and the figures it drew.

Neither reads anything: the page hands each its row, its words and its records at the page's own readings. Each is
made inside the page, out of sight until it is shown.
"""
from collections.abc import Mapping, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from ... import check_readings, design, fonts, style
from ...check_catalogue import AGAIN_AT_THIS_DESIGN_WORDS, AT_THIS_DESIGN_WORDS, design_of, set_entry
from ...step_facts import Fact
from ...texts import date_text
from ...widgets.message_row import MessageRow
from ...widgets.page import Sentence
from ...widgets.result_region import ResultRegion
from ...widgets.rule_table import Column, RuleTable, TextCell, ValueCell
from . import check_results

#: The columns of a design's three figures.
FIGURE_COLUMNS = ("Check", "Read", "Reading")
#: The result page's heading and the sentence under it.
RESULT_TITLE = "{}: {}"
READ_FOR_TEXT = "Read for {} on {}."
#: The marker of each state a section of the result page reads; a verdict that cannot be read is marked as the checks'
#: list marks a check not run yet.
SECTION_MARKERS = {"Passed": "fine", "Failed": "err", check_results.REPORTED: "info",
                   check_results.UNREAD: check_readings.STATE_MARKERS[check_results.UNREAD]}


def _heading(words: str, cls: str = "head") -> QLabel:
    """Words in a line of their own, set as the look's row ``cls`` of its type table sets them: a heading, or strong."""
    label = style.set_class(QLabel(words), cls=cls)
    label.setTextFormat(Qt.PlainText)
    label.setFont(fonts.inter(cls))
    label.setWordWrap(True)
    return label


class DesignBlock(QWidget):
    """The block of the design of the check ``key``: ``name_link`` (a link once a record decides it, else ``name``),
    ``about``, ``state_line``, the table of its three ``figures``, and its ``button``. ``opened`` and ``pressed`` carry
    the check's key."""

    opened = Signal(str)
    pressed = Signal(str)

    def __init__(self, key: str, parent=None) -> None:
        super().__init__(parent)
        self.key, self.design = key, design_of(key)
        one = set_entry(key)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(design.scaled(design.GAP["head_table"]))
        self.name = _heading(one.name, "strong")
        self.name_link = style.set_class(QPushButton(one.name), cls="link")
        self.name_link.setCursor(Qt.PointingHandCursor)
        self.name_link.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self.name_link.clicked.connect(lambda: self.opened.emit(self.key))
        box.addWidget(self.name)
        box.addWidget(self.name_link, 0, Qt.AlignLeft)
        self.about = Sentence("")
        box.addWidget(self.about)
        self.state_line = MessageRow("later", "")
        box.addWidget(self.state_line)
        self.figures = RuleTable([Column(FIGURE_COLUMNS[0], wrap=True), Column(FIGURE_COLUMNS[1], "fit", wrap=True),
                                  Column(FIGURE_COLUMNS[2], "fit", right=True)], selectable=False)
        box.addWidget(self.figures)
        self.button = QPushButton(AT_THIS_DESIGN_WORDS)
        self.button.clicked.connect(lambda: self.pressed.emit(self.key))
        line = QHBoxLayout()
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(self.button)
        line.addStretch(1)
        box.addLayout(line)
        box.addStretch(1)
        self.decided = False
        self.show_row(None, about="", figures=())

    def show_row(self, row, *, about: str, figures: Sequence[tuple]) -> None:
        """Show the design's ``row`` (None before the first reading): its state line with its state's marker, its name a
        link once a record decides it; ``about``, its experiment's sentence; its three ``figures`` (``design_figures``'
        rows); and its button, named for a first run or another, which a design that does not apply has none of."""
        state = row.state if row is not None else "Not run yet"
        self.decided = row is not None and row.record is not None
        self.name.setVisible(not self.decided)
        self.name_link.setVisible(self.decided)
        self.about.set_text(about)
        self.about.setVisible(bool(about))
        self.state_line.set_kind(check_readings.SET_STATE_MARKERS.get(state, "later"))
        self.state_line.set_sentence(row.line if row is not None else "")
        self.state_line.setVisible(row is not None and bool(row.line))
        applies = state != "Does not apply"
        self.figures.set_rows([[TextCell(what, wrap=True), TextCell(how, quiet=True, wrap=True),
                                ValueCell(reading, second=against)] for what, how, reading, against in figures])
        self.figures.setVisible(applies and bool(figures))
        ran = row is not None and (row.record is not None or bool(row.earlier))
        self.button.setText(AGAIN_AT_THIS_DESIGN_WORDS if ran else AT_THIS_DESIGN_WORDS)
        self.button.setVisible(applies)

    def stops(self) -> list:
        """What the Tab key stops at in the block, in its order: its name's link, while it is one, and its button."""
        return [part for part in (self.name_link, self.button) if part.isVisible()]


class SubsetLines(QWidget):
    """A line for each set of variables a design was decided for, ``rows``, each with the marker of its state; off the
    page while there is none."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.rows: list = []
        self._box = QVBoxLayout(self)
        self._box.setContentsMargins(0, 0, 0, 0)
        self._box.setSpacing(design.scaled(design.GAP["field_message"]))
        self.setVisible(False)

    def set_lines(self, lines: Sequence) -> None:
        """Show ``lines``, each a state and its sentence, in the place of those shown."""
        for row in self.rows:
            self._box.removeWidget(row)
            row.hide()
            row.deleteLater()
        self.rows = [MessageRow(SECTION_MARKERS[state], sentence) for state, sentence in lines]
        for row in self.rows:
            self._box.addWidget(row)
        self.setVisible(bool(self.rows))


class DesignPage(QWidget):
    """The result page of a design, in the place of the Checks step's page: ``title``, ``lead``, ``again`` (its
    button, "Run again at this design", carrying the design's key in ``pressed``), ``subsets``, a line for each set of
    variables the design was decided for, and a section for each of its checks, ``calibration``, ``floor`` and
    ``predictive``, each a result region. ``key`` is the design shown."""

    pressed = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.key: "str | None" = None
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(design.scaled(design.GAP["block"]))
        self.title = _heading("")
        box.addWidget(self.title)
        self.lead = Sentence("")
        box.addWidget(self.lead)
        self.again = QPushButton(AGAIN_AT_THIS_DESIGN_WORDS)
        self.again.clicked.connect(lambda: self.pressed.emit(self.key or ""))
        line = QHBoxLayout()
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(self.again)
        line.addStretch(1)
        box.addLayout(line)
        self.subsets = SubsetLines(self)
        box.addWidget(self.subsets)
        self.calibration = ResultRegion(self)
        self.floor = ResultRegion(self)
        self.predictive = ResultRegion(self)
        for region in (self.calibration, self.floor, self.predictive):
            box.addWidget(region)
        box.addStretch(1)

    def show_design(self, key: str, row, *, about: str, posterior: str, records: Sequence) -> None:
        """Show the design of the check ``key`` as its ``row`` has it decided: the state in the heading, ``about``, when
        it was read for the posterior named ``posterior`` and the earlier design it was read as under it, then each
        check of the design from the rule's record and the two records it wrote there, found among ``records``. Each
        figure's file is read here, so the page calls this at its readings alone."""
        self.key = key
        name = set_entry(key).name
        state = row.state if row is not None else "Not run yet"
        self.title.setText(RESULT_TITLE.format(name, state))
        when = date_text(row.when) if row is not None and row.when is not None else ""
        entry = _entry_of(row.record if row is not None else None, design_of(key))
        self.lead.set_text(" ".join(part for part in (about, READ_FOR_TEXT.format(posterior, when) if when else "",
                                                      check_results.same_as_said(entry)) if part))
        self.subsets.set_lines(() if entry is None else check_results.subset_lines(entry))
        if entry is None:
            for region in (self.calibration, self.floor, self.predictive):
                region.clear()
            return
        calibration = check_results.record_of(records, entry.get("calibration"))
        predictive = check_results.record_of(records, entry.get("predictive"))
        state, said, table = check_results.calibration_section(entry, None if calibration is None
                                                               else calibration.manifest)
        self.calibration.set_verdict(SECTION_MARKERS[state], " ".join(
            part for part in (check_results.section_text(check_results.CALIBRATION_TITLE, state), said) if part))
        self.calibration.set_table(table)
        state, said = check_results.floor_section(design_of(key), entry,
                                                  None if calibration is None else calibration.manifest)
        self.floor.set_verdict(SECTION_MARKERS[state], " ".join(
            (check_results.section_text(check_results.FLOOR_TITLE, state), said)))
        state, said, table = check_results.predictive_section(entry, None if predictive is None
                                                              else predictive.manifest)
        self.predictive.set_verdict(SECTION_MARKERS[state], " ".join(
            part for part in (check_results.section_text(check_results.PREDICTIVE_TITLE, state), said) if part))
        self.predictive.set_sentences((Fact("info", check_readings.REFERENCES_TEXT),
                                       Fact("warn", check_readings.NOT_SHARP_TEXT)))
        self.predictive.set_table(table)
        self.predictive.set_pictures(check_results.predictive_figures(
            None if predictive is None else predictive.manifest, None if predictive is None else predictive.folder))

    def words(self) -> list:
        """Every sentence the page says, in its order, its tables' cells among them: what a test reads of it."""
        said = [self.title.text(), self.lead.plain_text(), *(row.sentence.plain_text() for row in self.subsets.rows)]
        for region in (self.calibration, self.floor, self.predictive):
            if region.verdict is not None:
                said.append(region.verdict.sentence.plain_text())
            said.extend(fact.sentence for fact in region.sentences())
            table = region.table_words()
            if table is not None:
                said.extend((*table.columns, *(cell for row in table.rows for cell in row), table.caption))
            said.extend(caption.text() for caption, _picture in region.pictures)
        return [words for words in said if words]

    def stops(self) -> list:
        """What the Tab key stops at on the page, in its order: its button, then each section's own."""
        return [self.again, *(stop for region in (self.calibration, self.floor, self.predictive)
                              for stop in region.stops())]


def _entry_of(record, design: "str | None") -> "Mapping | None":
    """The pass rule's record's entry for ``design``, or None."""
    manifest = getattr(record, "manifest", None)
    body = manifest.get("body") if isinstance(manifest, Mapping) else None
    results = body.get("results") if isinstance(body, Mapping) else None
    for held in (results.get("designs") if isinstance(results, Mapping) else None) or ():
        if isinstance(held, Mapping) and held.get("name") == design:
            return held
    return None
