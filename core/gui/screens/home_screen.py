"""Home: what to do next, where each step of parameter inference stands, what each part of PRISM is for, the
newest records and the latest runs; on a computer where nothing has been made yet, two plain choices in place of
the next step, and a third where the model has no experiment to train for; and while PRISM holds no model, the two ways
to give it one and the way from there to a first result.

Home states only what the function it is handed reads, at the moment it reads. It reads once when it is built,
again when it is told to while it is shown, and once when it is shown after it was marked to read again; never
while it is hidden. A table is filled again only when its rows have changed, so a person reading it with the keys
keeps their row. A row that opens something opens on a click, on Enter and on Space, under a pointing hand.
"""
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from .. import chain, design, fonts, keys, style
from ..reported import reported
from ..run import ends
from ..widgets.message_row import MessageRow
from ..widgets.page import Columns, Page, PageHead, Sentence, _may_wrap
from ..widgets.rule_table import Column, RuleTable, StateCell, TextCell
from ..widgets.ruled import Ruled, SectionHead
from ..widgets.ways_in import Ways, WaysIn

LATEST = 5                       # how many of the newest records Home lists
LAST_RUNS = 3                    # how many of the latest runs Home lists

_HEAD = ("Home", "What to do next, where your work stands, and what each part is for.")
_FIRST_HEAD = ("What do you want to do?",
               "PRISM simulates the models you type, and infers a model's parameters from recordings. Nothing has been "
               "made yet.")

# While PRISM holds no model: the head over the two ways to give it one (``WaysIn``), and what stands under them.
_EMPTY_HEAD = ("Start with a model",
               "PRISM infers a cell's parameters from recordings of it. It holds no model, so the first thing to do is give "
               "it one.")
#: The way from no model to a first result: what comes, what it is, and what it waits for.
_THE_WAY_TITLE = "From here to a first result"
_THE_WAY = (
    ("A model", "Equations and parameters, typed or imported.", "Now"),
    ("An experiment", "What you record of a cell, how it is driven, and how far your recordings may differ.",
     "Needs a model"),
    ("Parameter inference", "Six steps: train on simulated recordings, check the training, then infer from yours.",
     "Needs an experiment"),
)
#: Of what stands among the models that PRISM cannot read, with the words of the link that leads to why.
_ONE_UNREAD = "The folder {} stands among your models, and PRISM cannot read a model in it."
_SEVERAL_UNREAD = "{} folders stand among your models in which PRISM cannot read a model: {}."
_NOT_LOOKED_IN = "PRISM cannot look in the folder of your models."
_SEE_WHY = "See why"
_NAMED_UNREAD = 3                # how many of those folders Home names

# The first opening's third choice, for a model that has no experiment a training can be made for, and what it asks for.
_AN_EXPERIMENT = "Type an experiment"
_AN_EXPERIMENT_SENTENCE = ("What you record of a cell and how it is driven. {} has none to train for yet, and a training "
                           "needs one.")
_ASKS_AN_EXPERIMENT = "type_an_experiment"

# The first opening's two choices, in their order: the button's words, the sentence beside it, and the part and
# page the button opens. The first is the main one, but where an experiment is needed first.
_CHOICES = (
    ("Begin parameter inference", "Six steps, each needing the one before. It starts with choosing a model.",
     "inference", "model"),
    ("Read what each part is for", "A short section per part.", "help", None),
)

# the keys that open the row a table's keyboard is on
_OPENING_KEYS = (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space)


@dataclass(frozen=True)
class RecordRow:
    """One record as Home lists it: the store's word for its kind, its id, its label, the word for one record of
    its kind, and the moment it was made, in local time (None when its manifest gives none)."""
    kind: str
    id: str
    label: str
    kind_word: str
    made: datetime | None


@dataclass(frozen=True)
class RunRow:
    """One run as Home's "Last runs" lists it: its id, its word and name, when it started and when it ended (None
    while it runs, or when not known), and how it ended (one of the run history's outcomes, or "running")."""
    run: str
    label: str
    started: datetime | None
    ended: datetime | None
    outcome: str


@dataclass(frozen=True)
class HomeFacts:
    """What Home states, read at one moment: the inference session, its six steps' states, the run's status (None
    for none: nothing runs, and no end waits to be seen), every record of the store in use, whether the records
    folder in use has a run in its history or a run is live, the latest runs of that folder, newest first, and what
    was in use last time (None for nothing read); the sentence a press left on Home ("" for none): where its chain of
    loads stopped, or why it could not start one; the checks' summary Parameter inference last worked out (None
    before it is built, and before it has read the checks); whether PRISM holds no model, the folders among the models
    that it cannot read one in, by their names, the model that has no experiment a training can be made for, where no
    model has one ("" otherwise), and, while PRISM holds none, that the model applied is ``gone``, as a sentence ("" for
    none applied)."""
    session: object
    states: tuple
    run: object
    records: tuple[RecordRow, ...]
    has_runs: bool = False
    runs: tuple[RunRow, ...] = ()
    picks: object = None
    offers: tuple = ()
    notice: str = ""
    checks: object = None
    no_model: bool = False
    unread: tuple[str, ...] = ()
    needs_an_experiment: str = ""
    gone: str = ""


def _capital(words: str) -> str:
    """Words as a table's cell begins them, with a capital letter."""
    return words[:1].upper() + words[1:]


def _unread_words(folders) -> str:
    """What Home says of the ``folders`` among the models that PRISM cannot read a model in, the first of them by name; ""
    for none. A name of "" is the folder of every model's itself, of which no other folder is known."""
    if not folders:
        return ""
    if "" in folders:
        return _NOT_LOOKED_IN
    if len(folders) == 1:
        return _may_wrap(_ONE_UNREAD.format(folders[0]))
    more = len(folders) - _NAMED_UNREAD
    named = ", ".join(folders[:_NAMED_UNREAD]) + (f" and {more} more" if more > 0 else "")
    return _may_wrap(_SEVERAL_UNREAD.format(len(folders), named))


def _newest(records) -> list:
    """The records newest first; one whose moment is not known comes last."""
    return sorted(records, key=lambda row: (row.made is None, -row.made.timestamp() if row.made else 0.0))


def _made_words(made: datetime | None) -> str:
    """When a record was made, as the window writes a date: with its weekday within seven days of now."""
    return "" if made is None else design.date_text(made, datetime.now(made.tzinfo))


def _heading(words: str, right: QWidget | None = None) -> QHBoxLayout:
    """A block's heading line: its words at the heading's size and weight, and a link at its right when one is
    handed in, standing on the line's foot. The table under it brings its own heavy rule."""
    label = QLabel(words)
    label.setTextFormat(Qt.PlainText)
    style.set_class(label, cls="head")                   # what the sheet's rule for a heading matches
    # The font is given here, when the label is built, and nowhere later: a font handed to a widget after a
    # sheet has dressed it is dropped at the next change of sheet.
    label.setFont(fonts.inter("head"))
    label.setFixedHeight(design.scaled(design.TYPE["head"][1]))
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(label)
    row.addStretch(1)
    if right is not None:
        row.addWidget(right, 0, Qt.AlignBottom)
    return row


def _block(heading: QHBoxLayout, *parts: QWidget) -> QWidget:
    """A block of a column: its heading line, the space the look puts between a heading and its table, and what
    stands under the heading, a table most often."""
    block = QWidget()
    lines = QVBoxLayout(block)
    lines.setContentsMargins(0, 0, 0, 0)
    lines.setSpacing(0)
    lines.addLayout(heading)
    lines.addSpacing(design.scaled(design.GAP["head_table"]))
    for part in parts:
        lines.addWidget(part)
    return block


class _MainButton(QPushButton):
    """Home's main button. A double-click presses it once: the second press of a double-click would land on the button
    Home has drawn again by then, which says something else, since "Continue with these" keeps the person on Home."""

    def mouseDoubleClickEvent(self, event):
        event.accept()


def _label(words: str, cls: str = "", *, wraps: bool = False) -> QLabel:
    """Words of a row, as they are written."""
    label = QLabel(words)
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(wraps)
    if cls:
        style.set_class(label, cls=cls)
    if cls == "strong":                                  # given at build: one given after a sheet dressed it is dropped
        label.setFont(fonts.inter("strong"))
    return label


class _TheWay(QWidget):
    """The way from no model to a first result: a row for each thing, its number, its name, what it is and what it waits
    for, between two heavy rules."""

    def __init__(self) -> None:
        super().__init__()
        lines = QVBoxLayout(self)
        lines.setContentsMargins(0, 0, 0, 0)
        lines.setSpacing(0)
        lines.addWidget(SectionHead(_THE_WAY_TITLE))
        room = design.scaled(design.GAP["side_block"])
        rows = Ruled(bottom=design.SIZE["rule"], gap_top=room, gap_bottom=room)
        grid = QGridLayout()
        beside = design.scaled(design.SIZE["table_lead"])
        grid.setContentsMargins(beside, 0, beside, 0)
        grid.setHorizontalSpacing(design.scaled(design.SIZE["table_col_gap"]))
        grid.setVerticalSpacing(design.scaled(design.GAP["side_block"]))
        grid.setColumnStretch(2, 1)
        for at, (name, what, waits) in enumerate(_THE_WAY):
            for column, label in enumerate((_label(str(at + 1)), _label(name, "strong"), _label(what, wraps=True),
                                            _label(waits, "quiet"))):
                grid.addWidget(label, at, column, Qt.Alignment() if column == 2 else Qt.AlignTop)
        rows.box.addLayout(grid)
        lines.addWidget(rows)


class _Body(QWidget):
    """The middle of Home: the next step, or the choices, over two columns. It hands the width the page gives
    it on to the columns, which stand one above the other on a narrow page."""

    def __init__(self, tops, columns: Columns) -> None:
        super().__init__()
        self._columns = columns
        lines = QVBoxLayout(self)
        lines.setContentsMargins(0, 0, 0, 0)
        lines.setSpacing(0)
        for top in tops:
            lines.addWidget(top)
        lines.addSpacing(design.scaled(design.GAP["block"]))
        lines.addWidget(columns)

    def fit(self, width: int) -> None:
        """The width the page gives the middle, handed on to the two columns."""
        self._columns.fit(width)


class HomeScreen(QWidget):
    """Home. ``read`` gives what Home states, as a ``HomeFacts``; ``navigate(part, page)`` asks for a place to be
    opened: a part and one of its pages, a step of parameter inference as ("inference", step), or the records of
    one kind as ("records", kind); ``open_run(run)`` asks for a run's page to be opened, by the run's id: a row of
    "Last runs", or the next step of a run whose end has not been seen; ``action_pressed(action)`` asks for what a
    button does in place of opening a place, "continue_with_these" for what was in use last time, "type_a_model" and
    "import_a_model" for the two ways to give PRISM a model, and "type_an_experiment" for the model that has none."""

    navigate = Signal(str, object)
    open_run = Signal(str)
    action_pressed = Signal(str)
    # The main button pressed, whatever it then does: said first.
    pressed = Signal()

    def __init__(self, read: Callable[[], HomeFacts], parent=None) -> None:
        super().__init__(parent)
        self._read = read
        self._stale = False
        self._first = self._empty = False
        self._next = None
        self._rows: dict = {}            # each table's view: the rows it holds, to fill it again only on a change
        self._opens: dict = {}           # each table's view: the place each of its rows opens

        self.page = Page()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.page)
        self._head = PageHead(*_HEAD)
        self.page.add_fixed(self._head)
        self.page.add_gap(design.scaled(design.GAP["head_to_body"]), design.scaled(design.GAP["head_to_body_small"]))

        # under the heading, until the next press or run: where a chain of loads a press of Home's asked for stopped, or
        # why the press could not start one
        self.notice = MessageRow("warn", "")
        self.notice.setVisible(False)
        # the next step: its heading over a rule, a sentence, and the main button
        self.next_heading = SectionHead("")
        self._next_sentence = Sentence()
        self.next_button = style.set_class(_MainButton(), cls="primary")
        self.next_button.clicked.connect(self._next_pressed)
        # beside the button that takes the offer of a run whose end has not been seen: the way to its page
        self.next_link = style.set_class(QPushButton(), cls="link")
        self.next_link.setCursor(Qt.PointingHandCursor)
        self.next_link.setFixedHeight(design.scaled(design.SIZE["line_h"]))
        self.next_link.setVisible(False)
        self.next_link.clicked.connect(self._link_pressed)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(design.scaled(design.GAP["action"]))
        buttons.addWidget(self.next_button)
        buttons.addWidget(self.next_link, 0, Qt.AlignVCenter)
        buttons.addStretch(1)
        self._next_block = QWidget()
        lines = QVBoxLayout(self._next_block)
        lines.setContentsMargins(0, 0, 0, 0)
        lines.setSpacing(design.scaled(design.SIZE["row_gap"]))    # one space between those shown: a next
        lines.addWidget(self.notice)
        lines.addWidget(self.next_heading)                         # step with no sentence keeps no room for one
        lines.addWidget(self._next_sentence)
        lines.addLayout(buttons)

        # the first opening: two buttons, each with its sentence beside it, under the experiment where one is needed first
        self._choices_block = Ways([(_AN_EXPERIMENT, ""), *((words, sentence) for words, sentence, _part, _page
                                                            in _CHOICES)])
        self.experiment_button, *self.choices = self._choices_block.buttons
        self.experiment_button.clicked.connect(lambda _checked=False: self._asks(_ASKS_AN_EXPERIMENT))
        for button in self.choices:
            button.clicked.connect(self._choice_pressed)

        # with no model: that the one applied is gone, the two ways to give PRISM one, what stands among the models that it
        # cannot read, and the way to a first result
        self._empty_block = QWidget()
        self.gone = MessageRow("warn", "")
        ways = WaysIn()
        ways.asked.connect(self._asks)
        self.ways_in = ways.buttons
        self.unread = MessageRow("warn", "")
        self.unread_link = style.set_class(QPushButton(_SEE_WHY), cls="link")
        self.unread_link.setAccessibleName("See why PRISM cannot read it, under Your own models")
        self.unread_link.setCursor(Qt.PointingHandCursor)
        self.unread_link.setFixedHeight(design.scaled(design.SIZE["line_h"]))
        self.unread_link.clicked.connect(lambda _checked=False: self.navigate.emit("models", "list"))
        self._unread_block = QWidget()
        beside = QHBoxLayout(self._unread_block)
        beside.setContentsMargins(0, 0, 0, 0)
        beside.setSpacing(design.scaled(design.GAP["action"]))
        beside.addWidget(self.unread, 1)
        beside.addWidget(self.unread_link, 0, Qt.AlignVCenter)
        lines = QVBoxLayout(self._empty_block)
        lines.setContentsMargins(0, 0, 0, 0)
        lines.setSpacing(design.scaled(design.GAP["head_to_body"]))
        lines.addWidget(self.gone)
        lines.addWidget(ways)
        lines.addWidget(self._unread_block)
        lines.addWidget(_TheWay())

        # the three tables
        self.steps_table = RuleTable([Column("Step", "fit"), Column("State", "fit"), Column("Holds or waits for")])
        self.parts_table = RuleTable([Column("Part", "fit"), Column("What it is for")])
        self.records_table = RuleTable([Column("Name"), Column("Kind", "fit"), Column("Made", "fit")])
        self.runs_table = RuleTable([Column("Run"), Column("Started", "fit"), Column("Ended", "fit"),
                                     Column("How it ended", "fit")])
        for table in (self.steps_table, self.parts_table, self.records_table, self.runs_table):
            view = table.view
            view.viewport().setCursor(Qt.PointingHandCursor)
            view.clicked.connect(self._row_clicked)
            view.installEventFilter(self)
            self._rows[view], self._opens[view] = None, ()
        self._all_records = style.set_class(QPushButton("All records"), cls="link")
        self._all_records.setCursor(Qt.PointingHandCursor)
        self._all_records.setFixedHeight(design.scaled(design.SIZE["line_h"]))
        self._all_records.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self._all_records.clicked.connect(self._all_records_pressed)
        self._no_records = Ruled(top=design.SIZE["rule"], gap_top=design.scaled(design.GAP["head_table"]))
        self._no_records.box.addWidget(Sentence("No records yet.", quiet=True))

        # the steps at the left; the parts and the latest records at the right
        self._left = QWidget()
        column = QVBoxLayout(self._left)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(_block(_heading("Parameter inference"), self.steps_table))
        column.addStretch(1)
        right = QWidget()
        blocks = QVBoxLayout(right)
        blocks.setContentsMargins(0, 0, 0, 0)
        blocks.setSpacing(design.scaled(design.GAP["block"]))
        self._parts_block = _block(_heading("The parts of PRISM"), self.parts_table)
        blocks.addWidget(self._parts_block)
        blocks.addWidget(_block(_heading("Latest records", self._all_records), self.records_table, self._no_records))
        self._runs_block = _block(_heading("Last runs"), self.runs_table)
        blocks.addWidget(self._runs_block)
        blocks.addStretch(1)
        self._columns = Columns(self._left, right, stretch=(2, 3))     # the parts' lines need the wider column
        self.page.add_scrolling(_Body((self._next_block, self._choices_block, self._empty_block), self._columns))

        self._fill_parts()
        self._fill(read())

    # what Home states
    def refresh(self) -> None:
        """Read what Home states and show it, now while Home is shown; while it is hidden, at its next show."""
        if self.isVisible():
            self._fill(self._read())
        else:
            self._stale = True

    def mark_stale(self) -> None:
        """Have Home read again when it is next shown; nothing is read now."""
        self._stale = True

    def is_first_time(self) -> bool:
        """Whether Home shows its first opening: no record, no run and nothing chosen when it last read, and a model there
        to choose."""
        return self._first

    def is_empty(self) -> bool:
        """Whether Home shows the two ways to give PRISM a model: it held none when Home last read."""
        return self._empty

    def set_small(self, on: bool) -> None:
        """The low window, or the ordinary one again."""
        self.page.set_small(on)

    def first_focus(self) -> QWidget | None:
        """The control the keyboard starts at: the main button, which opens a page, or, for what was in use last time,
        applies it and loads it."""
        if self._empty:
            return self.ways_in[0]
        if not self._first:
            return self.next_button
        return self.choices[0] if self.experiment_button.isHidden() else self.experiment_button

    @reported(QWidget.showEvent)
    def showEvent(self, event):
        super().showEvent(event)
        if self._stale:
            self._fill(self._read())

    def _fill(self, facts: HomeFacts) -> None:
        """Show ``facts``: with no model the ways to give PRISM one, but while a run is live, whose page is the one place to
        go; else the first opening or the page of a project under way, the steps, the newest records and the latest runs,
        which are left out while there are none, and on the first opening."""
        self._stale = False
        self._empty = facts.no_model and not getattr(facts.run, "live", False)
        self._first = not self._empty and chain.first_time(has_records=bool(facts.records), has_runs=facts.has_runs,
                                                           session=facts.session)
        title, sentence = _EMPTY_HEAD if self._empty else _FIRST_HEAD if self._first else _HEAD
        self._head.title.setText(title)
        self._head.set_sentence(sentence)
        self._empty_block.setVisible(self._empty)
        self.gone.set_sentence(facts.gone)
        self.gone.setVisible(bool(facts.gone))
        self._unread_block.setVisible(bool(facts.unread))
        self.unread.set_sentence(_unread_words(facts.unread))
        needs = facts.needs_an_experiment if self._first else ""
        self._choices_block.show_way(0, bool(needs))
        self._choices_block.sentences[0].set_text(_may_wrap(_AN_EXPERIMENT_SENTENCE.format(needs)))
        self._choices_block.setVisible(self._first)
        self._next_block.setVisible(not self._first and not self._empty)
        self._left.setVisible(not self._first and not self._empty)
        self._parts_block.setVisible(not self._empty)
        self._next = chain.next_step(facts.session, facts.states, run=facts.run, picks=facts.picks,
                                     offers=facts.offers, checks=facts.checks)
        self.notice.set_sentence(facts.notice)
        self.notice.setVisible(bool(facts.notice))
        self.next_heading.set_text(self._next.heading)
        self._next_sentence.set_text(self._next.sentence)
        self._next_sentence.setVisible(bool(self._next.sentence))
        self.next_button.setText(style.access_key(self._next.button))
        self.next_link.setText(self._next.link or "")
        self.next_link.setVisible(bool(self._next.link))
        self._set_rows(self.steps_table,
                       [[TextCell(f"{state.number} {keys.step(state.key).name}"), StateCell(state.marker, state.word),
                         TextCell(state.detail, wrap=True)] for state in facts.states],
                       [("inference", state.key) for state in facts.states])
        newest = _newest(facts.records)[:LATEST]
        self._set_rows(self.records_table,
                       [[TextCell(row.label, elide="middle"), TextCell(_capital(row.kind_word), wrap=True),
                         TextCell(_made_words(row.made))] for row in newest],
                       [("records", row.kind) for row in newest])
        self.records_table.setVisible(bool(newest))
        self._all_records.setVisible(bool(newest))
        self._no_records.setVisible(not newest)
        runs = facts.runs[:LAST_RUNS]
        self._set_rows(self.runs_table,
                       [[TextCell(row.label, elide="middle"), TextCell(_made_words(row.started)),
                         TextCell(_made_words(row.ended)), StateCell(*ends.HOW.get(row.outcome, ends.HOW["running"]))]
                        for row in runs],
                       [("run", row.run) for row in runs])
        self._runs_block.setVisible(bool(runs) and not self._first)

    def _fill_parts(self) -> None:
        """The parts of PRISM, each with its line: they do not change while PRISM runs."""
        parts = keys.PARTS[1:]
        self._set_rows(self.parts_table, [[TextCell(place.name), TextCell(place.line, wrap=True)] for place in parts],
                       [(place.key, None) for place in parts])

    def _set_rows(self, table: RuleTable, rows: list, opens: list) -> None:
        """Fill ``table`` with ``rows`` only when they differ from the rows it holds; ``opens`` are the places its
        rows open, in their order."""
        view = table.view
        self._opens[view] = tuple(opens)
        if rows != self._rows[view]:
            table.set_rows(rows)
            self._rows[view] = rows

    # what Home opens
    def _next_pressed(self) -> None:
        self.pressed.emit()
        if self._next is not None and self._next.action is not None:
            self.action_pressed.emit(self._next.action)
        elif self._next is not None and self._next.run is not None:
            self.open_run.emit(self._next.run)
        elif self._next is not None:
            self.navigate.emit(self._next.part, self._next.page)

    @property
    def next(self):
        """Home's next step as it last read it (``chain.Next``), None before the first reading."""
        return self._next

    def _link_pressed(self) -> None:
        """The link beside the button: the page of the run whose end has not been seen."""
        if self._next is not None and self._next.run is not None:
            self.open_run.emit(self._next.run)

    def _asks(self, action: str) -> None:
        """A button that does something in place of opening a place."""
        self.pressed.emit()
        self.action_pressed.emit(action)

    def _choice_pressed(self) -> None:
        for button, (_words, _sentence, part, page) in zip(self.choices, _CHOICES):
            if button is self.sender():
                self.navigate.emit(part, page)

    def _all_records_pressed(self) -> None:
        self.navigate.emit("records", None)

    def _row_clicked(self, index) -> None:
        for view in self._opens:
            if index.model() is view.model():
                self._open(view, index.row())

    def _open(self, view, row: int) -> None:
        """Open the place of a table's row, or the page of a run of "Last runs"; the row is not left selected behind
        it."""
        opens = self._opens[view]
        if 0 <= row < len(opens):
            view.clearSelection()
            if view is self.runs_table.view:
                self.open_run.emit(opens[row][1])
            else:
                self.navigate.emit(*opens[row])

    @reported(False)
    def eventFilter(self, watched, event):
        """Enter and Space open the row the keyboard is on in one of the three tables."""
        if event.type() == QEvent.KeyPress and event.key() in _OPENING_KEYS:
            for view in self._opens:
                if watched is view:
                    index = view.currentIndex()
                    if index.isValid():
                        self._open(view, index.row())
                    return True
        return False
