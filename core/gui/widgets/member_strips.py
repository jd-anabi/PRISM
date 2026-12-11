"""The strips of an averaged training's run page: one for each training it trains in turn, in order, and the averaging
last. A strip holds the training's marker, its name, its state word and its words (its passes and what stopped it, its
pass in progress and its pace, how long one to come may take); under the words, for a training done this run or the one
in progress, its time axis, and for one in progress or to come, when it should end. The averaging's strip holds its
words and, under them, what it makes and when it should be saved. Above the strips a line says the moment, how long
the run has run and where it is. Only the toolkit and the window's look are imported here, never torch nor the run's
model: what each strip says is the model's (``MemberStrip``), read by its fields.
"""
from datetime import datetime

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from .. import design, fonts, style
from .marker import Marker
from .time_axis import TimeAxis

#: The averaging's strip, as it is named; and its marker by its word, as a training's.
AVERAGING_NAME = "Averaging"
MARKERS = {"Done": "done", "Now": "now", "To come": "later", "Stopped": "half", "Failed": "err",
           "Not seen to end": "half", "Not made": "none"}


def _label(face: str, *, tabular: bool = False) -> QLabel:
    label = QLabel()
    label.setTextFormat(Qt.PlainText)
    label.setFont(fonts.inter(face, tabular=tabular))
    return label


class _Strip(QWidget):
    """One strip: the marker, the name, the word and the words in a row; the time axis under them; when it should end
    under that."""

    def __init__(self) -> None:
        super().__init__()
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(design.scaled(design.GAP["stages"][1]))
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(design.scaled(design.GAP["stage_parts"]))
        self.marker = Marker("later")
        self.name = _label("strong")
        self.word = _label("body")
        self.words = _label("body", tabular=True)
        style.set_class(self.words, cls="quiet")
        for part in (self.marker, self.name, self.word, self.words):
            head.addWidget(part, 0, Qt.AlignVCenter)
        head.addStretch(1)
        column.addLayout(head)
        now = datetime.now().astimezone()
        self.axis = TimeAxis(now, now)
        column.addWidget(self.axis)
        self.due = _label("body", tabular=True)
        style.set_class(self.due, cls="quiet")
        column.addWidget(self.due)
        self._said: tuple = ()

    def say(self, name: str, word: str, words: str, due: str, times) -> None:
        """Show the strip's ``name``, its state ``word`` (its marker read from it) and ``words``, the line under them
        (``due``: when a training should end, what the averaging makes; "" for nothing), and its axis from ``times``
        (start, now, earliest end, latest end), or none."""
        said = (name, word, words, due, times)
        if said == self._said:
            return
        self._said = said
        self.marker.set_kind(MARKERS.get(word, "half"))
        self.name.setText(name)
        self.word.setText(word)
        self.words.setText(words)
        self.due.setText(due)
        self.due.setVisible(bool(due))
        if times is not None:
            self.axis.set_times(*times)
        self.axis.setVisible(times is not None)

    def read(self) -> tuple[str, str, str, str]:
        """What the strip says, as it is read: its name, its word, its words and when it should end."""
        return self.name.text(), self.word.text(), self.words.text(), self.due.text() if self.due.isVisibleTo(self) \
            else ""


class MemberStrips(QWidget):
    """The strips of an averaged training: ``show_strips`` hands it the trainings' strips and the averaging's; it adds
    or takes away strips to match their number, and a strip draws again only when what it says has changed."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._column = QVBoxLayout(self)
        self._column.setContentsMargins(0, 0, 0, 0)
        self._column.setSpacing(design.scaled(design.GAP["stages"][1]) * 2)
        self.now_line = _label("body", tabular=True)        # the digits of equal width: its times change in place
        self._column.addWidget(self.now_line)
        self._strips: list[_Strip] = []
        self._averaging = _Strip()
        self._column.addWidget(self._averaging)
        self.setAccessibleName("The trainings")

    def show_strips(self, strips, averaging=None, *, now: datetime | None = None, now_line: str = "") -> None:
        """Show ``now_line`` above the strips ("" for none), then a strip for each of ``strips`` (each read by its
        fields as ``core.gui.run.model.MemberStrip`` holds them: ``number``, ``word``, ``words``, ``due``, ``started``,
        ``ended``, ``due_from``, ``due_by``), named "Training N" when there are two or more and "Training" alone, then
        the averaging's, ``averaging`` its word, its words and the line under them (None: no averaging, for one
        training). A training done this run has its axis from its start to its end; the one in progress from its
        start, ``now``, to when it should end; any other none."""
        if self.now_line.text() != now_line:
            self.now_line.setText(now_line)
        self.now_line.setVisible(bool(now_line))
        strips = tuple(strips)
        while len(self._strips) < len(strips):
            strip = _Strip()
            self._column.insertWidget(len(self._strips) + 1, strip)       # after the now line
            self._strips.append(strip)
        while len(self._strips) > len(strips):
            strip = self._strips.pop()
            self._column.removeWidget(strip)
            strip.deleteLater()
        for shown, strip in zip(self._strips, strips):
            name = f"Training {design.number_text(strip.number)}" if len(strips) > 1 else "Training"
            times = None
            if strip.word == "Done" and strip.started is not None and strip.ended is not None:
                times = (strip.started, strip.ended, None, strip.ended)
            elif strip.word == "Now" and strip.started is not None and now is not None:
                times = (strip.started, now, strip.due_from, strip.due_by)
            shown.say(name, strip.word, strip.words, strip.due, times)
        if averaging is None:
            self._averaging.setVisible(False)
        else:
            self._averaging.say(AVERAGING_NAME, *averaging, None)
            self._averaging.setVisible(True)

    def read(self) -> list[tuple[str, str, str, str]]:
        """Each strip in sight, in order, the averaging's last: its name, its word, its words and when it should
        end."""
        return [strip.read() for strip in (*self._strips, self._averaging) if strip.isVisibleTo(self)]
