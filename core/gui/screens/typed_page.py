"""What the two pages a person types a file of a model on share: the page of a model, and the page of an experiment.

Each holds what is typed as a draft, which is read, judged and saved without a window: the page shows it, keeps it as the
fields stand, and hands it on. No rule about what is typed is written on a page.

READING AS TYPED. The draft is read a moment after the last key, on a thread of its own that touches nothing of the
toolkit, so typing never waits; a reading that something was typed since is dropped, and the next is shown. A save reads
the page itself first, as it stands at the press.

WHAT IS WRONG stands under its own row and, in the same words, in the list before the save, which also says what a save
would do. A save that something stops brings the first of it into sight, with the keyboard in its field. No page saves
while a run is live.

A page asks nothing as it is left: what is typed stays on it until something else is opened there, or PRISM is closed, which
is asked about first (``lets_go``, ``lets_close``) where something was typed since the page was opened or saved
(``unsaved``).
"""
import copy
import logging
import threading

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from core.Helpers.model_draft import Line
from core.refusals import Refusal

from .. import design, fields, style
from ..run.controller import controller
from ..step_facts import LEADS
from ..widgets.ask import ask
from ..widgets.form import READ_AFTER_MS, _Line
from ..widgets.message_row import MessageRow
from ..widgets.page import Columns, Page, PageHead, _may_wrap, _ring_room
from ..widgets.ruled import Ruled, SectionHead
from .model_rows import StartField, flat

log = logging.getLogger(__name__)

BEFORE_TITLE = "Before you save"
KEEP_IT = "Keep it"
BUSY_TITLE, OK_TEXT = "A task is running", "OK"
#: What the foot says of a save in which nothing had changed.
NOTHING_CHANGED = "Nothing has changed, so no file was written."
NOT_SAVED_TITLE, GO_ON = "Not saved yet", "Go on with it"
NOT_SAVED_TEXT = "The page holds what you typed for {}, which is not saved and goes if you leave it."
#: The same as PRISM closes, for one page and for both, with the answer that lets it go.
CLOSING_TEXT = "Your own models holds what you typed for {}, which is not saved and goes if you close PRISM."
CLOSING_BOTH_TEXT = ("Your own models holds what you typed for {} and for {}, neither of which is saved: both go if you close "
                     "PRISM.")
CLOSE_WITHOUT_SAVING = "Close without saving"

#: How often a reading under way is looked at, in milliseconds.
_LOOK_MS = 20
_KINDS = {"err": "err", "warn": "warn", "info": "info", "ok": "fine"}


def lets_go(parent: QWidget, held: str, leaves: str) -> bool:
    """Whether what is typed on a page may go: at once where ``held``, what is not saved of it, is "", else once the
    question is answered with its other answer, ``leaves``. The safe one goes on with what is there."""
    return not held or ask(parent, NOT_SAVED_TITLE, _may_wrap(NOT_SAVED_TEXT.format(held)), GO_ON, leaves, loses_work=True)


def lets_close(parent: QWidget, held) -> bool:
    """Whether PRISM may close with ``held``, what is not saved of each page something was typed on, as its page names it:
    at once for none, else once one question about all of it is answered with its other answer. The safe one goes on with
    what is there."""
    if not held:
        return True
    said = (CLOSING_TEXT if len(held) == 1 else CLOSING_BOTH_TEXT).format(*held)
    return ask(parent, NOT_SAVED_TITLE, _may_wrap(said), GO_ON, CLOSE_WITHOUT_SAVING, loses_work=True)


def link(words: str) -> QPushButton:
    """A button that reads as a link."""
    button = style.set_class(QPushButton(words), cls="link")
    button.setCursor(Qt.PointingHandCursor)
    return button


def note(words: str) -> QLabel:
    """A small line of words beside what they are about."""
    label = style.set_class(QLabel(words), cls="small")
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(True)
    return label


class Rows(QWidget):
    """A heading whose link adds a row, a note, the rows with their columns' titles, and a rule under them. Where
    ``blank`` is given, one row is always there, that one while nothing is typed; ``added`` gives what a row that is
    added starts as, where that is not ``blank``. A row a person added is told what it ``began`` as."""

    changed = Signal()
    joined = Signal()                                        # a row came or went: the keyboard's way goes through others

    def __init__(self, heading: str, add_words: str, words: str, make, blank: dict | None, titles=None, added=None) -> None:
        super().__init__()
        self._make, self._blank, self._added, self._open = make, blank, added, True
        self.rows: list = []
        lines = QVBoxLayout(self)
        flat(lines)
        lines.setSpacing(design.scaled(design.GAP["field_message"]))
        head = SectionHead(heading)
        self.add_button = link(add_words)
        self.add_button.clicked.connect(self._add_pressed)
        head.add_right(self.add_button)
        lines.addWidget(head)
        lines.addWidget(note(words))
        room = design.scaled(design.GAP["side_block"])
        table = Ruled(bottom=design.SIZE["rule"], gap_top=0 if titles is not None else room, gap_bottom=room)
        if titles is not None:
            table.box.addWidget(titles)
        self._box = QVBoxLayout()
        flat(self._box)
        self._box.setSpacing(design.scaled(design.GAP["side_block"]))
        table.box.addLayout(self._box)
        lines.addWidget(table)

    def _made(self, value: dict | None) -> QWidget:
        row = self._make()
        if value is not None:
            row.show_value(value)
        row.number(len(self.rows))
        row.setEnabled(self._open)
        self._box.addWidget(row)
        self.rows.append(row)
        row.changed.connect(self.changed)
        row.remove.clicked.connect(lambda _checked=False: self._remove(row))
        return row

    def show_rows(self, values) -> None:
        """A row for each of ``values`` in place of the ones there, and a blank one for none where one is always
        there."""
        while self.rows:
            self._drop(self.rows[0])
        for value in values or ([self._blank] if self._blank is not None else []):
            self._made(value)
        self.joined.emit()

    def take_over(self, rows) -> None:
        """A row for each of ``rows``, those of a table made before this one, each taking over what stands in its own."""
        for old in rows:
            self._made(None).take_over(old)
        for at, row in enumerate(self.rows):
            row.number(at)                                   # by the names they have now
        self.joined.emit()

    def _drop(self, row) -> None:
        self.rows.remove(row)
        self._box.removeWidget(row)
        row.hide()
        row.deleteLater()

    def _add_pressed(self) -> None:
        row = self._made(self._blank if self._added is None else self._added())
        row.began = row.value()
        self.joined.emit()
        self.changed.emit()
        next(stop for stop in row.stops() if not stop.isHidden()).setFocus(Qt.TabFocusReason)

    def _remove(self, row) -> None:
        """The row goes: at once when nothing is typed in it, else once the question is answered with its other
        answer."""
        title, goes = row.ASKED
        if row.is_typed() and not ask(self, title, goes, KEEP_IT, "Remove it"):
            return
        self._drop(row)
        if not self.rows and self._blank is not None:
            self._made(self._blank)
        for at, left in enumerate(self.rows):
            left.number(at)
        self.add_button.setFocus(Qt.TabFocusReason)
        self.joined.emit()
        self.changed.emit()

    def values(self) -> list:
        return [row.value() for row in self.rows]

    def open_for(self, on: bool) -> None:
        self._open = on
        for part in (self.add_button, *self.rows):
            part.setEnabled(on)

    def stops(self) -> list:
        return [self.add_button, *(stop for row in self.rows for stop in row.stops())]


class _Body(QWidget):
    """The middle of a page, which hands the width the page gives it on to its two columns."""

    def __init__(self, above: QWidget, columns: Columns, below: QWidget) -> None:
        super().__init__()
        self._columns = columns
        lines = QVBoxLayout(self)
        lines.setContentsMargins(0, _ring_room(), 0, 0)      # the first field's focus ring stands whole
        lines.setSpacing(design.scaled(design.GAP["block"]))
        for part in (above, columns, below):
            lines.addWidget(part)

    def fit(self, width: int) -> None:
        self._columns.fit(width)


class TypedPage(QWidget):
    """A page something of a model is typed on. ``on_back()`` is called when the page it was opened from is asked for.

    One of its own builds its parts and hands them to ``_lay_out``, and says what follows: how the draft is read
    (``_read``) and what its reading shows (``_shows``), how the fields give the draft (``_gather``), which row and field
    an error is about (``_place``, ``_first_of``) and how it stands under its row (``_mark``), what a comma typed for a
    point is told (``_told_by_its_comma``), and how the draft is saved (``_write``, ``_go_on_with``)."""

    SAVE_WORDS = BACK_WORDS = ""
    CLOSED_TITLE, BUSY_TEXT, NOT_SAVED, NOT_READ = "", "", "", ""
    #: The fields whose refusals say in full what to do, so that nothing is said after them.
    SAYS_ITS_OWN: tuple = ()

    def __init__(self, on_back=None, parent=None) -> None:
        super().__init__(parent)
        self._on_back = on_back
        self._draft = None
        self._showing = False                                # while the page itself fills its fields
        self._chained: list = []
        self._typed_at = 0                                   # counts what was typed, to tell a reading that was overtaken
        self._thread, self._answer, self._read_at = None, [], 0
        self._after = QTimer(self)
        self._after.setSingleShot(True)
        self._after.timeout.connect(self._read_beside)
        self._look = QTimer(self)
        self._look.setInterval(_LOOK_MS)
        self._look.timeout.connect(self._look_at_it)
        self.lines: list = []                                # the rows of "Before you save"
        self._stops: list = []                               # the errors among them, which stop a save

    def unsaved(self) -> str:
        """What is on the page, as a question names it, where something was typed since it was opened, saved or begun; ""
        where nothing was."""
        raise NotImplementedError

    def as_typed(self) -> object:
        """What is on the page now, kept apart from it, to tell later whether anything was typed since (``typed_since``)."""
        return copy.deepcopy(self._draft)

    def typed_since(self, then) -> bool:
        """Whether the page holds something typed or chosen since it held ``then``, which ``as_typed`` gave."""
        held = copy.copy(self._draft)
        held.as_opened = then
        return self._has_changed(held)

    # ── the parts ──
    def _lay_out(self, title: str, sentence: str, left: QWidget, right: QWidget, above: QWidget) -> None:
        """The page: its heading, ``above``, the two columns, what is said before a save, and the foot."""
        self.head = PageHead(title, sentence)
        self.left, self.right = left, right
        self.columns = Columns(left, right, stretch=(1, 0))
        self.page = Page()
        self.page.add_fixed(self.head)
        self.page.add_gap(design.scaled(design.GAP["head_to_body"]), design.scaled(design.GAP["head_to_body_small"]))
        self.scroller = self.page.add_scrolling(_Body(above, self.columns, self._before()))
        self.page.add_gap(design.scaled(design.GAP["action"]))
        self.page.add_fixed(self._foot())
        outer = QVBoxLayout(self)
        flat(outer)
        outer.addWidget(self.page)

    def _before(self) -> QWidget:
        """What a save would do and what stands in its way."""
        self.before_box = QWidget()
        self._before_lines = QVBoxLayout(self.before_box)
        flat(self._before_lines)
        self._before_lines.setSpacing(0)
        self._before_head = SectionHead(BEFORE_TITLE)
        self._before_lines.addWidget(self._before_head)
        self._before_lines.addSpacing(design.scaled(design.GAP["head_table"]))
        return self.before_box

    def _foot(self) -> QWidget:
        """What the last press of Save did, the way back, and Save."""
        held = QWidget()
        line = QHBoxLayout(held)
        flat(line)
        line.setSpacing(design.scaled(design.GAP["action"]))
        self.said = _Line()
        self.back_button = QPushButton(self.BACK_WORDS)
        self.back_button.clicked.connect(lambda _checked=False: self._on_back() if self._on_back else None)
        self.save_button = style.set_class(QPushButton(style.access_key(self.SAVE_WORDS)), cls="primary")
        self.save_button.clicked.connect(self._save)
        room = QVBoxLayout()                                 # it keeps its place at the left while there is nothing to say
        room.addStretch(1)                                   # and stands in the middle of the buttons' height, marker and all
        room.addWidget(self.said)
        room.addStretch(1)
        line.addLayout(room, 1)
        for button in (self.back_button, self.save_button):
            line.addWidget(button, 0, Qt.AlignTop)
        return held

    # ── what stands on the page ──
    @property
    def draft(self):
        """What is typed, as the page holds it now."""
        return self._draft

    def set_small(self, on: bool) -> None:
        """The form of the low window, or the usual one."""
        self.page.set_small(on)

    def is_closed(self) -> bool:
        """Whether nothing on the page can be changed."""
        raise NotImplementedError

    # ── reading as typed ──
    def _typed(self, *_said) -> None:
        """Something was typed or chosen: the draft takes it at once, and a reading comes once the typing rests."""
        if self._showing:
            return
        self._gather()
        self._typed_at += 1
        self._say_foot("", "")
        self._after.start(READ_AFTER_MS)

    def _read_beside(self) -> None:
        """A reading of the draft as it stands, on a thread of its own; while one is under way, the next waits for it."""
        if self._thread is not None:
            self._after.start(_LOOK_MS)
            return
        draft, answer = copy.deepcopy(self._draft), []

        def read() -> None:
            try:
                answer.append(self._read(draft))
            except Exception as error:                       # noqa: BLE001 -- told on the page, by the window's thread
                answer.append(error)

        self._answer, self._read_at = answer, self._typed_at
        self._thread = threading.Thread(target=read, name="page-reading", daemon=True)
        self._thread.start()
        self._look.start()

    def _look_at_it(self) -> None:
        """What the reading under way found, once it has ended; dropped when something was typed since it began."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._look.stop()
        self._thread, answer = None, self._answer
        if self._read_at == self._typed_at and answer:
            self._take(answer[0])

    def read_now(self) -> None:
        """Read the draft as it stands, here and now; what a reading under way finds is dropped."""
        self._after.stop()
        self._typed_at += 1
        try:
            found = self._read(self._draft)
        except Exception as error:                           # noqa: BLE001 -- told on the page
            found = error
        self._take(found)

    def _take(self, found) -> None:
        """Show what a reading of the draft found."""
        if isinstance(found, Exception):
            log.error("What stands on the page could not be read.", exc_info=found)
            self._say((Line("err", self.NOT_READ),))
            return
        self._shows(found)
        self._chain()
        self.scroller.fit_body()                             # what was found may need more room than it had

    # ── what is said ──
    def _say(self, lines) -> None:
        """``lines`` before the save, the errors each under its own row too. Of a page that is closed nothing is said of a
        save: what its files hold that a person should know, and no more."""
        closed = self.is_closed()
        lines = [self._told_by_its_comma(line) for line in lines]
        self._mark(() if closed else lines)
        if closed:
            lines = [line for line in lines if line.kind == "warn" and not line.of_save]
        self._before_head.set_text(self.CLOSED_TITLE if closed else BEFORE_TITLE)
        while len(self.lines) > len(lines):
            row = self.lines.pop()
            self._before_lines.removeWidget(row)
            row.hide()
            row.deleteLater()
        for at, line in enumerate(lines):
            kind = _KINDS[line.kind]
            if at == len(self.lines):
                self.lines.append(MessageRow(kind, ""))
                self._before_lines.addWidget(self.lines[at])
            self.lines[at].set_kind(kind)
            self.lines[at].set_sentence(_may_wrap(line.sentence), lead=LEADS[kind])
        self.before_box.setVisible(bool(lines))
        self._stops = [line for line in lines if line.kind == "err"]

    @staticmethod
    def _say_line(line: _Line, kind: str, sentence: str) -> None:
        line.say(kind if sentence else "", sentence)
        line.setVisible(line.says())

    def _say_foot(self, kind: str, sentence: str) -> None:
        self._say_line(self.said, kind, sentence)

    def _way(self) -> list:
        """The controls of the page in the order the Tab key takes them."""
        raise NotImplementedError

    def _chain(self) -> None:
        """The Tab key's way down the page. The toolkit chains only what takes the Tab key at that moment, so each is made
        to, and put back."""
        stops = self._way()
        if stops == self._chained:
            return
        self._chained = stops
        policies = [(stop, stop.focusPolicy()) for stop in stops]
        for stop, policy in policies:
            stop.setFocusPolicy(policy | Qt.TabFocus)
        for before, after in zip(stops, stops[1:]):
            QWidget.setTabOrder(before, after)
        for stop, policy in policies:
            stop.setFocusPolicy(policy)

    # ── the save ──
    def _save(self) -> None:
        """Save the page as it stands: refused while a run is live, and shown what is wrong when something is."""
        if self.is_closed():
            return
        if controller().is_live():
            ask(self, BUSY_TITLE, self.BUSY_TEXT, OK_TEXT, marker="info")
            return
        try:
            self._use_read_again()                           # a training may have ended since the page was opened
            self.read_now()
            if self._stops:
                self._show_what_stops_it()
                return
            draft = self._draft
            name = self._write(draft)
        except Refusal as refused:
            fix = "" if refused.field in self.SAYS_ITS_OWN else fields.fix_sentence(refused.field, here="models")
            self._not_saved(f"{refused.message} {fix}".rstrip())
            return
        except Exception as error:                           # noqa: BLE001 -- told, and the page keeps what it holds
            log.exception("What stands on the page could not be saved.")
            self._not_saved(str(error) or type(error).__name__)
            return
        self._go_on_with(draft, name)

    def _use_read_again(self) -> None:
        """What used the one opened, read again before a save."""

    def _not_saved(self, why: str) -> None:
        ask(self, self.NOT_SAVED, _may_wrap(why), OK_TEXT, marker="err")

    def _first_of(self, row, line) -> "QWidget | None":
        """Where the keyboard goes for an error that names no field: a field of ``row``, or, for one about no one row, the
        field that is still blank; None where there is none."""
        raise NotImplementedError

    def _show_what_stops_it(self) -> None:
        """The first error brought into sight with the keyboard in its field, and how many there are at the foot."""
        count, line = len(self._stops), self._stops[0]
        row, field = self._place(line)
        field = field or self._first_of(row, line)
        first = field.shown()[0] if isinstance(field, StartField) else field
        if first is not None:
            first.setFocus(Qt.TabFocusReason)
        for part in (first or self.before_box, *([row.line] if row is not None else [])):
            self.scroller.bring_into_view(part)
        self._say_foot("err", f"{'One thing stops' if count == 1 else f'{count} things stop'} the save. See \"{BEFORE_TITLE}\".")
