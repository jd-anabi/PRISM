"""The table of bench recordings of step 5, grouped by drive: "Spontaneous recordings" first, then a group a drive, one
tone or two, each tone its frequency in hertz and its amplitude in the unit the drive is given in; under each group its
files, each with its frame interval in milliseconds, and the button that adds one; under them all, "Add a drive".

Which drives a recording may have, and each one's unit, the page says (``set_drives``): those the posterior in use was
trained on, with the model they are of and whether that model has others. A group holds which drive it is of from the
first: its name, its model and the unit its amplitudes were typed in. With several to choose from, its list says which;
with one, it is that one, named over the group where the model has others, and nothing asks; with none, no drive can be
added. A group made before keeps what it held: one whose drive is not among them, by its name, its model and its unit,
asks which it is of, and nothing guesses it. While nobody knows them, a drive can be added and its amplitude has no unit
beside it.

The files are numbered in the order they were made, whatever group they stand in: that number is the place the engine
names a recording by, from 1, in the table of recordings it writes. A file row removed takes its file and its frame
interval with it, and the rows after it are numbered again; a drive removed takes its files with it.

Nothing here reads a file but ``value``, which reads each file's frames as an inference reads them, for as many
variables as its caller says the recordings record, and builds the rows of the table the bench experiment is written
from (``experiments.BenchRecording``). The frames are read on a thread of their own, never the window's, one reading at
a time a file (``FileFrames``): a file read before is not read again while its modification time and its size stand as
they did when its reading began and it is asked for the same count of variables, so that the reading made after every
edit reads only a file that is new or has changed, and a change of the count reads every file again; while a file is
being read, ``value`` says so (``FramesPending``) unless it is asked to wait. The same reading counts the columns of a
.csv, whose last are read whatever stands before them: ``say_what_is_read`` says under a file's row which of them are
read as which variable, as a warning where they may hold another. ``entries`` says what the table holds as typed, for a
page to judge and remember. Amplitudes and frame intervals are never handed out to be remembered (``remembered``): both are
blank at every launch, and a page may open the intervals at one it knows (``open_intervals``), which moves none that a
person typed or cleared.
"""
import math
import os
import re
import threading
from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from core import experiments
from core.Helpers import model_store
from core.refusals import Refusal

from .. import design, style
from ..step_facts import LEADS, Fact, RemoveQuestion, columns_fact
from .ask import ask
from .choice import Choice
from .form import RowTable, dress
from .labeled_inputs import FloatField, PathField
from .message_row import MessageRow

#: The head of the spontaneous group, and the words of its buttons and the foot's.
SPONTANEOUS_WORDS = "Spontaneous recordings"
ADD_FILE_WORDS = "Add a file"
REMOVE_DRIVE_WORDS = "Remove this drive"
ADD_DRIVE_WORDS = "Add a drive"
FOOT_TEXT = "A drive of two tones is headed “Tones at … and … Hz”, with an amplitude for each."
#: A drive's kinds, by the number of its tones, as its list names them.
KINDS = ((1, "One tone"), (2, "Two tones"))
INTERVAL_WORDS = "Frame interval"
MS, HZ = "ms", "Hz"
#: How the list of a group names a drive, of several.
DRIVEN_BY = "Driven by {}"
#: What a group says of an amplitude typed while another unit stood beside it: the unit then, the drive, and its own.
TYPED_IN_TEXT = "Typed in {}; {} is given in {}: the number stands as it was typed."
THE_DRIVE_WORDS = "the drive"
WHICH_WORDS = "Which drive this is"
#: What a file row asks before it goes while it holds a file or a frame interval, and what a drive asks while it holds a
#: file.
FILE_REMOVE = RemoveQuestion("Remove this recording?", "Its file and its frame interval go with it.", "Keep it",
                             "Remove it")
DRIVE_REMOVE = RemoveQuestion("Remove this drive?", "Its files go with it.", "Keep it", "Remove it")
#: The least width of a group's table of files, in the look's pixels at the ordinary text size: what a row of it needs to
#: stand whole, its file's box at its least, so that a form gives it no narrower a column.
LEAST = 620
#: The least width of a file's box in a row of the table, in the look's pixels at the ordinary text size: narrower than a
#: form's own file box, so that a row (its number, its file, its frame interval and its remove button) stands whole in
#: the window at its least size.
PATH_LEAST = 160


@dataclass(frozen=True)
class Entry:
    """One file row as typed: its ``number`` (its place, from 1, in the order the rows were made), its file's ``path``
    ("" while blank), its ``interval`` in milliseconds (None while blank or no number), the ``tones`` of its group, each
    ``(frequency in Hz, amplitude)``, None for a box left blank, its group's ``drive``, its place among the drives from 1
    (0 for a spontaneous recording), and the ``entry_point`` that drive is on, by its name (None for a spontaneous
    recording, and while nobody has said)."""
    number: int
    path: str
    interval: "float | None"
    tones: tuple
    drive: int
    entry_point: "str | None" = None


def drive_words(tones, place: int, on: "str | None" = None) -> str:
    """How a sentence names a drive: "The tone at 31.64 Hz", "The tones at 10 and 100 Hz", with ``on``, the one of
    several it is on, "The tone at 30 Hz on F"; or by its place among the drives while a frequency is blank: "Drive
    2"."""
    frequencies = [frequency for frequency, _amplitude in tones]
    if not frequencies or any(frequency is None for frequency in frequencies):
        return f"Drive {place}"
    said = [f"{frequency:g}" for frequency in frequencies]
    where = f" on {on}" if on else ""
    if len(said) == 1:
        return f"The tone at {said[0]} Hz{where}"
    return f"The tones at {' and '.join(said)} Hz{where}"


def _phase_of(component) -> float:
    return float(component.settings.get("phase") or 0.0)


def _listed(names) -> str:
    *others, last = names
    return f"{', '.join(others)} and {last}" if others else last


def _saved_drive(condition, on: bool) -> str:
    """How a sentence names the drive ``condition`` of a saved experiment, whose own name in its file no page shows: by its
    tones' frequencies, "the drive at 30 Hz", with ``on`` the one it is on too, "the drive at 30 Hz on F"; and one that is
    not of tones alone by what it is on, "a drive on F"."""
    held = condition.components
    entries = _listed(list(dict.fromkeys(one.entry_point for one in held)))
    if any(one.kind != "sin" for one in held):
        return f"a drive on {entries}"
    return f"the drive at {_listed([format(one.settings['freq'], 'g') for one in held])} Hz" + (f" on {entries}" if on else "")


def _cannot_be_shown(condition, drives: "dict | None", *, on: bool, trained: bool) -> str:
    """Why the drive ``condition`` of a saved experiment is none this table holds, with ``drives`` those a recording may
    have, None while nobody knows them: those the posterior in use was ``trained`` on, or else the model's. It is named by
    what it is, with ``on`` the drive it is on too; "" for one it holds. The phase the table has for every tone is another
    drive's to say too (``RecordingGroups.fill_from``)."""
    held, entries = condition.components, list(dict.fromkeys(one.entry_point for one in condition.components))
    named = _saved_drive(condition, on)
    if any(one.kind != "sin" for one in held):
        return f"{named} is not of tones alone"
    if len(entries) > 1:
        return f"{_saved_drive(condition, False)} is on {_listed(entries)} at once"
    if len(held) > len(KINDS):
        return f"{named} has {len(held)} tones, and a drive here has one or two"
    if any(one.settings.get("offset") for one in held):
        return f"{named} has a constant part, which a drive here has not"
    if len({_phase_of(one) for one in held}) > 1:
        return f"{named} has tones at two phases, and the table has one for every tone"
    if drives is not None and entries[0] not in drives:
        return f"{_saved_drive(condition, False)} is on {entries[0]}, which " + (
            "the posterior in use was not trained on" if trained else "this model has not")
    return ""


def read_of(path: str, variables: int = 1) -> "tuple[int, int | None]":
    """The frames of the recording at ``path`` and, for a .csv, the columns it holds, read as an inference reads it for
    ``variables`` variables (``set_inference.recording_read``, which refuses a file that is not there, that cannot be
    read as a trace or that holds another count of columns)."""
    from core.SBI import set_inference       # here, not at the top: no window opens on the set path
    return set_inference.recording_read(path, variables)


class FramesPending(Exception):
    """The frames of a file of the table are being read, on a thread of their own: the table can be built once they have
    come (``RecordingGroups.being_read`` says whether any is still being read)."""


def _given(answer) -> int:
    """The frames a reading of a file gave (``read_of``), or what refused them raised again (a refusal as a new one, in
    its own words and under its own field)."""
    if isinstance(answer, Refusal):
        raise Refusal(answer.message, field=answer.field)
    if isinstance(answer, BaseException):
        raise answer
    return answer[0]


class FileFrames:
    """The frames of each file, and the columns of a .csv (``read_of``), read on a thread of their own, never the
    window's, one reading at a time a file, and held by the file's path at the modification time and the size it had as
    its reading began and the count of variables it was read for, with what it gave or what refused it: a file is read
    again only once one of the three has changed since, so that a file written while it was read is read again, and what
    was read for one count is never the answer for another. The reading touches nothing of the toolkit: a page that
    wants the frames looks for them on its own timer."""

    #: How many times a caller that waits has a file read again that changed while it was read, before it takes the
    #: last reading as it came.
    TRIES = 3

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held: dict = {}                # by the path: (the stamp its reading began at, what it gave or refused it)
        self._reading: dict = {}             # by the path: the thread reading it

    def of(self, path: str, variables: int = 1, *, wait: bool = False) -> int:
        """The frames of the file at ``path``, read for ``variables`` variables, as held for the file as it stands; when
        none are, its reading is started, or found under way, and waited for with ``wait``, else ``FramesPending`` is
        raised. A reading found under way for another count is let end, and the file is then read again for this one. A
        file that is not there is refused at once and nothing is kept of it; one that could not be read is refused again
        as it was."""
        for _try in range(self.TRIES):
            try:
                stat = os.stat(path)
            except (OSError, ValueError):
                with self._lock:
                    self._held.pop(path, None)
                return _given(read_of(path, variables))
            stamp = (stat.st_mtime_ns, stat.st_size, variables)
            with self._lock:
                held = self._held.get(path)
                if held is not None and held[0] == stamp:
                    return _given(held[1])
                thread = self._reading.get(path)
                if thread is None:
                    thread = self._reading[path] = threading.Thread(target=self._read, args=(path, stamp),
                                                                     name="recording-frames", daemon=True)
                    thread.start()
            if not wait:
                raise FramesPending(path)
            thread.join()
        with self._lock:
            held = self._held.get(path)
        if held is None or held[0][-1] != variables:
            raise FramesPending(path)
        return _given(held[1])

    def columns(self, path: str, variables: int) -> "int | None":
        """The columns the .csv at ``path`` holds, as the reading held of it for ``variables`` variables, the one its
        frames come from, counted them. None for a .npy, for a file that was refused, with no reading of it held for as
        many variables, and while it is being read, when what is held of it is out of date. Reads nothing."""
        with self._lock:
            held = None if path in self._reading else self._held.get(path)
        if held is None or held[0][-1] != variables or isinstance(held[1], BaseException):
            return None
        return held[1][1]

    def _read(self, path: str, stamp: tuple) -> None:
        """The file at ``path`` read on this thread for the count of variables ``stamp`` ends with: what it gave, or
        what refused it, held at ``stamp``."""
        try:
            try:
                answer = read_of(path, stamp[-1])
            except Exception as error:       # noqa: BLE001 -- held, and raised to whoever asks for the frames
                answer = error
            with self._lock:
                self._held[path] = (stamp, answer)
        finally:
            with self._lock:
                self._reading.pop(path, None)

    def keep(self, paths) -> None:
        """What is held of every file but ``paths`` let go."""
        with self._lock:
            self._held = {path: held for path, held in self._held.items() if path in paths}

    def reading(self) -> bool:
        """Whether any file is being read now."""
        with self._lock:
            return bool(self._reading)

    def wait(self, timeout: float = 30.0) -> None:
        """Every reading under way ended, for a caller that must know no file is being read."""
        with self._lock:
            threads = list(self._reading.values())
        for thread in threads:
            thread.join(timeout)


class FileRow(QWidget):
    """One recording: its number, its file and its frame interval in milliseconds, and under them what its file's
    columns are read as, for a file that says it (``say_read``), a line of the row's own beside the one a refusal stands
    on. ``made`` is the order it was made in, which numbers it."""

    changed = Signal()

    def __init__(self, made: int) -> None:
        super().__init__()
        self.made = made
        self.interval_typed = False          # whether a person set its frame interval, or cleared it, not the page
        self.number = QLabel("")
        self.number.setTextFormat(Qt.PlainText)
        self.number.setFixedWidth(design.scaled(design.SIZE["field_h"]))
        self.path = PathField()
        self.path.edit.setMinimumWidth(design.scaled(PATH_LEAST))
        self.interval = FloatField(None)
        dress(self.interval)
        self.interval.setAccessibleName(INTERVAL_WORDS)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(design.scaled(design.GAP["field_message"]))
        line = QHBoxLayout()
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(design.scaled(design.SIZE["row_gap"]))
        column.addLayout(line)
        line.addWidget(self.number, 0, Qt.AlignTop)
        line.addWidget(self.path, 1)
        line.addWidget(QLabel(INTERVAL_WORDS))
        line.addWidget(self.interval)
        line.addWidget(QLabel(MS))
        self._read = MessageRow("info", "")
        self._read.setVisible(False)
        column.addWidget(self._read)
        self.path.edit.textChanged.connect(self.changed)
        self.interval.textChanged.connect(self._interval_edited)

    def _interval_edited(self) -> None:
        self.interval_typed = True
        self.changed.emit()

    def value(self) -> tuple:
        """The file and the frame interval in milliseconds, each None while blank: ``(path, ms)``."""
        return self.path.value_or_none(), self.interval.value_or_none()

    def set_value(self, value) -> None:
        path, interval = value if isinstance(value, (tuple, list)) and len(value) == 2 else (None, None)
        self.path.set_value(path)
        self.interval.setText("" if interval is None else f"{interval:g}")

    def open_at(self, interval: str, *, typed: bool = False) -> None:
        """Its frame interval at ``interval``: as the page gives it, so that a row that holds no more is one nothing is
        typed in, or, with ``typed``, as a person gave it for every recording."""
        self.interval.setText(interval)
        self.interval_typed = typed

    def say_read(self, fact: "Fact | None") -> None:
        """``fact`` under the row, as information or as a warning: what its file's columns are read as; None says
        nothing."""
        if fact is not None:
            self._read.set_kind(fact.kind)
            self._read.set_sentence(fact.sentence, lead=LEADS[fact.kind])
        self._read.setVisible(fact is not None)

    def typed(self) -> bool:
        return bool(self.path.edit.text().strip() or (self.interval_typed and self.interval.text().strip()))

    def stops(self) -> list:
        return [*self.path.stops(), self.interval]


class Group(QWidget):
    """One group of the table: the spontaneous recordings (``tones`` 0), or a drive of one tone or two, its head the
    kind, and each tone's frequency and amplitude; its files under it, in a table of rows. ``set_drives`` says which drives
    a recording may have: of several, the group's own is chosen in ``which``, above its head; the one there is stands
    there in words, ``driven_by``, where the model has others."""

    changed = Signal()
    joined = Signal()
    remove_pressed = Signal(object)

    def __init__(self, tones: int, make_row, *, on: str = "", of: str = "") -> None:
        super().__init__()
        self.tones = tones
        self._on = on                        # the drive it is of, by its name; "" while nobody has said
        self._of = of                        # the model that drive is of; "" while nobody has said
        self._typed_in = ""                  # the unit its amplitudes were typed in; "" while nobody has said
        self._beside = ["", ""]              # the unit that stood beside each amplitude as it was typed last
        self._drives: "dict | None" = None   # the drives a recording may have, each with its unit; None: not known
        self._model, self._several = "", False              # the model they are of, and whether it has several
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(design.scaled(design.GAP["field_message"]))
        self.which = self.driven_by = None
        if tones:
            self.driven_by = style.set_class(QLabel(""), cls="small")
            self.driven_by.setTextFormat(Qt.PlainText)
            box.addWidget(self.driven_by)
            self.driven_by.setVisible(False)
            self.which = Choice()
            self.which.setAccessibleName(WHICH_WORDS)
            self.which.setPlaceholderText(WHICH_WORDS)
            self.which.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
            self.which.currentIndexChanged.connect(self._which_chosen)
            box.addWidget(self.which, 0, Qt.AlignLeft)
            self.which.setVisible(False)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(design.scaled(design.SIZE["row_gap"]))
        box.addLayout(head)                  # in the group's layout first: a widget with no parent shown is a window
        self._amplitude_line = None          # a drive's second line of its head: its amplitudes, and its remove button
        self.elsewhere = MessageRow("warn", "")          # that an amplitude was typed in another unit than its drive's
        self.elsewhere.setVisible(False)
        self.kind = None
        self.frequencies: list = []
        self.amplitudes: list = []
        self._words: list = []
        self.remove_button = None
        if tones == 0:
            title = style.set_class(QLabel(SPONTANEOUS_WORDS), cls="small")
            title.setTextFormat(Qt.PlainText)
            head.addWidget(title)
        else:
            self.kind = Choice()
            for count, words in KINDS:
                self.kind.addItem(words, count)
            self.kind.setCurrentIndex(self.kind.findData(tones))
            self.kind.currentIndexChanged.connect(self._kind_chosen)
            head.addWidget(self.kind)
            for _at in range(2):
                frequency, amplitude = FloatField(None), FloatField(None)
                for field in (frequency, amplitude):
                    dress(field)
                    field.textChanged.connect(self.changed)
                self.frequencies.append(frequency)
                self.amplitudes.append(amplitude)
            self._head_line = QHBoxLayout()
            self._head_line.setContentsMargins(0, 0, 0, 0)
            self._head_line.setSpacing(design.scaled(design.SIZE["row_gap"]))
            head.addLayout(self._head_line)
            self._amplitude_line = QHBoxLayout()
            self._amplitude_line.setContentsMargins(0, 0, 0, 0)
            self._amplitude_line.setSpacing(design.scaled(design.SIZE["row_gap"]))
            box.addLayout(self._amplitude_line)
            self.remove_button = QPushButton(REMOVE_DRIVE_WORDS)
            self.remove_button.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
            self.remove_button.clicked.connect(lambda: self.remove_pressed.emit(self))
            self._lay_out_the_head()
        head.addStretch(1)
        box.addWidget(self.elsewhere)
        if self._amplitude_line is not None:
            self._amplitude_line.addStretch(1)
            self._amplitude_line.addWidget(self.remove_button)
            for at, amplitude in enumerate(self.amplitudes):
                amplitude.textChanged.connect(lambda _text, at=at: self._amplitude_typed(at))
        self.reading = MessageRow("err", "")
        self.reading.setVisible(False)
        self._said = ""
        box.addWidget(self.reading)
        self.table = RowTable(make_row, typed=lambda row: row.typed(), question=FILE_REMOVE, add_words=ADD_FILE_WORDS,
                              least_width=design.scaled(LEAST))
        self.table.changed.connect(self.changed)
        self.table.joined.connect(self.joined)
        box.addWidget(self.table)

    def _lay_out_the_head(self) -> None:
        """The head's words and boxes for the kind chosen, on two lines, so that a drive of two tones stands whole in
        the window at its least size: "Tone at [f] Hz," over "amplitude [a] N", or "Tones at [f] and [f] Hz," over
        "amplitudes [a] and [a] N", the unit the drive's own, the drive's remove button at the end of the second. Every
        word and box stands in the head from the first; the kind shows its own."""
        if not self._words:
            def words():
                label = QLabel("")
                label.setTextFormat(Qt.PlainText)
                self._words.append(label)
                return label
            for part in (words(), self.frequencies[0], words(), self.frequencies[1], words()):
                self._head_line.addWidget(part)
            for part in (words(), self.amplitudes[0], words(), self.amplitudes[1], words()):
                self._amplitude_line.addWidget(part)
        two = self.tones == 2
        at, first_and, hz, amplitude, second_and, _unit = self._words
        at.setText("Tones at" if two else "Tone at")
        hz.setText(f"{HZ},")
        amplitude.setText(f"amplitude{'s' if two else ''}")
        for part in (first_and, second_and):
            part.setText("and")
            part.setVisible(two)
        for index in range(2):
            self.frequencies[index].setVisible(index < self.tones)
            self.amplitudes[index].setVisible(index < self.tones)
        self._say_the_unit()

    def _kind_chosen(self) -> None:
        self.tones = int(self.kind.currentData())
        self._lay_out_the_head()
        self.joined.emit()
        self.changed.emit()

    # ── which drive it is ──
    def unit(self) -> str:
        """The unit its amplitudes are given in: its drive's. While it is not said which that is, the one they were typed
        in, or, of a group nothing was typed in, the first drive's, since the drives of one experiment share one; "" while
        nobody knows them."""
        given = self._drives or {}
        return (given[self._on] if self._is_among_them() else self._typed_in) or next(iter(given.values()), "")

    def _is_among_them(self) -> bool:
        """Whether its drive is one of those a recording may have: of the same name, of the same model, whose name a file
        may give in other capitals, and given in the unit its amplitudes were typed in, each as far as it was ever said."""
        given = self._drives or {}
        return (self._on in given and self._of.casefold() in ("", self._model.casefold())
                and self._typed_in in ("", given[self._on]))

    def _take(self, name: str) -> None:
        self._on, self._of, self._typed_in = name, self._model, self._drives[name]

    def set_drives(self, drives: "dict | None", *, model: str = "", several: bool = False) -> None:
        """The drives a recording may have, each with the unit it is given in, None while nobody knows them; the ``model``
        they are of, and whether it has ``several``, these among them. The group keeps the one it is of; its list stands
        there for a choice among several, and for a group whose own is not among them, with none chosen. One nobody has said
        the drive of is of the only one its model has."""
        if self.which is None:
            return
        self._drives, self._model, self._several = None if drives is None else dict(drives), model, several
        given = self._drives or {}
        if not self._on and len(given) == 1 and not several:
            self._on = next(iter(given))
        among = self._is_among_them()
        if among:
            self._take(self._on)
        self.which.blockSignals(True)
        self.which.clear()
        for name in given:
            self.which.addItem(DRIVEN_BY.format(name), name)
        self.which.setCurrentIndex(self.which.findData(self._on) if among else -1)
        self.which.blockSignals(False)
        self.which.setVisible(bool(given) and (len(given) > 1 or not among))
        self.driven_by.setText(DRIVEN_BY.format(self._on))
        self.driven_by.setVisible(among and several and self.which.isHidden())
        self._say_the_unit()

    def _which_chosen(self, at: int) -> None:
        if at >= 0:
            self._take(self.which.itemData(at))
        self._say_the_unit()
        self.changed.emit()

    def _amplitude_typed(self, at: int) -> None:
        self._beside[at] = self.unit()
        self._say_the_unit()

    def _say_the_unit(self) -> None:
        """The unit beside the amplitudes; and, under them, that one of them was typed while another stood there, the number
        being read in this one now, until it is typed again."""
        unit = self.unit()
        self._words[-1].setText(unit)
        was = next((beside for amplitude, beside in zip(self.amplitudes[:self.tones], self._beside)
                    if amplitude.value_or_none() and unit and beside and not model_store.one_unit(beside, unit)), "")
        if was:
            self.elsewhere.set_sentence(TYPED_IN_TEXT.format(was, self._on if self._is_among_them() else THE_DRIVE_WORDS,
                                                              unit), lead=LEADS["warn"])
        self.elsewhere.setVisible(bool(was))

    def on(self) -> str:
        """The drive it is of, by its name, as there was one, or as chosen or remembered; "" while nobody has said."""
        return self._on

    def of(self) -> str:
        """The model that drive is of; "" while nobody has said."""
        return self._of

    def named(self) -> "str | None":
        """The drive it is of as a sentence says it: None where its model has no other, or while it asks which."""
        return self._on if self._several and self._is_among_them() else None

    def asks_which(self) -> bool:
        """Whether it must be said which drive it is of: its list stands there, and none is chosen in it."""
        return self.which is not None and not self.which.isHidden() and self.which.currentIndex() < 0

    def set_tones(self, count: int) -> None:
        if self.kind is not None:
            self.kind.setCurrentIndex(self.kind.findData(count))

    def tone_values(self) -> tuple:
        """Each tone's ``(frequency in Hz, amplitude)``, None for a box left blank; none for the spontaneous group."""
        return tuple((self.frequencies[at].value_or_none(), self.amplitudes[at].value_or_none())
                     for at in range(self.tones))

    def set_tone_values(self, tones) -> None:
        self.set_tones(len(tones))
        for at, (frequency, amplitude) in enumerate(tones):          # every digit: one at an end of a range stays in it
            self.frequencies[at].setText("" if frequency is None else f"{frequency:.12g}")
            self.amplitudes[at].setText("" if amplitude is None else f"{amplitude:.12g}")

    def typed(self) -> bool:
        return any(row.typed() for row in self.table.rows())

    def say(self, kind: str, sentence: str) -> None:
        """The line under the head: ``sentence`` with the marker of ``kind``, nothing for an empty one."""
        self._said = sentence
        if sentence:
            self.reading.set_kind(kind)
            self.reading.set_sentence(sentence, lead={"err": "Error", "warn": "Attention"}.get(kind, "Information"))
        self.reading.setVisible(bool(sentence))

    def said(self) -> str:
        """The sentence the line under the head says, without its marker's word; "" for none."""
        return self._said

    def stops(self) -> list:
        which = [] if self.which is None or self.which.isHidden() else [self.which]
        head = [] if self.kind is None else [*which, self.kind, *self.frequencies[:self.tones],
                                             *self.amplitudes[:self.tones], self.remove_button]
        return [*head, *self.table.stops()]


class RecordingGroups(QWidget):
    """The table of recordings grouped by drive (see the module's account). ``changed`` says anything in it changed;
    ``joined``, that a control came or went, so that the Tab key's order is made again."""

    changed = Signal()
    joined = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._made = 0
        self._drives: "dict | None" = None   # the drives a recording may have, each with its unit; None: not known
        self._whose: dict = {}               # the model they are of, and whether it has several
        self._trained = False                # whether they are those a posterior in use was trained on
        self._every = ""                     # what the box of every recording's frame interval holds, for a new row
        self._marked: dict = {}              # a refusal's sentence under a row, by the row, until the row is edited
        self._frames = FileFrames()          # each file's frames, read off the window's thread
        self.groups: list[Group] = []
        self._box = QVBoxLayout(self)
        self._box.setContentsMargins(0, 0, 0, 0)
        self._box.setSpacing(design.scaled(design.GAP["block"]))
        foot = QVBoxLayout()
        foot.setContentsMargins(0, 0, 0, 0)
        foot.setSpacing(design.scaled(design.GAP["field_message"]))
        self.add_drive_button = QPushButton(ADD_DRIVE_WORDS)
        self.add_drive_button.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self.add_drive_button.clicked.connect(self._add_drive_pressed)
        foot.addWidget(self.add_drive_button, 0, Qt.AlignLeft)
        self._foot = style.set_class(QLabel(FOOT_TEXT), cls="small")
        self._foot.setWordWrap(True)
        foot.addWidget(self._foot)
        self._box.addLayout(foot)
        self.spontaneous = self._group(0)
        self.spontaneous.table.add_row()     # the table opens with one blank spontaneous row
        self._numbered()

    # ── the drives a recording may have ──
    def set_drives(self, drives: "dict | None", *, model: str = "", several: bool = False, trained: bool = False) -> None:
        """The drives a recording may have, by their names, each with the unit it is given in: none of them for a
        posterior trained on spontaneous recordings alone, with which no drive is added; None while nobody knows them. They
        are of ``model``, which has ``several`` where the posterior may read one of them alone, and are those the posterior
        in use was ``trained`` on, or, with none in use, the model's. A drive that stands in the table stays, its files with
        it."""
        drives, whose = None if drives is None else dict(drives), {"model": model, "several": several}
        self._trained = trained
        if (drives, whose) == (self._drives, self._whose):
            return
        self._drives, self._whose = drives, whose
        for group in self.drives():
            group.set_drives(drives, **whose)
        for part in (self.add_drive_button, self._foot):
            part.setVisible(drives is None or bool(drives))
        self._joined()

    def names_drives(self) -> bool:
        """Whether the model has several drives, so that which one a recording was driven by is said."""
        return bool(self._whose.get("several"))

    def takes_drives(self) -> bool:
        """Whether a recording may be driven, or nobody knows."""
        return self._drives is None or bool(self._drives)

    # ── the groups and their rows ──
    def _new_row(self) -> FileRow:
        self._made += 1
        row = FileRow(self._made)
        if self._every:
            row.open_at(self._every)
        row.changed.connect(lambda row=row: self._row_edited(row))
        return row

    def _group(self, tones: int, on: str = "", of: str = "") -> Group:
        group = Group(tones, self._new_row, on=on, of=of)
        if self._drives is not None:
            group.set_drives(self._drives, **self._whose)
        group.changed.connect(self._changed)
        group.joined.connect(self._joined)
        group.remove_pressed.connect(self.remove_drive)
        self._box.insertWidget(len(self.groups), group)
        self.groups.append(group)
        return group

    def drives(self) -> list:
        """The drives' groups, in their order."""
        return self.groups[1:]

    def add_drive(self, tones: int = 1) -> Group:
        """A drive more, of ``tones`` tones, with one blank file row; on the drive the one above it is on, or the first."""
        given = self._drives or {}
        above = next((group.on() for group in reversed(self.drives()) if group.on() in given and not group.asks_which()),
                     next(iter(given), ""))
        group = self._group(tones, above)
        group.table.add_row()
        self._joined()
        return group

    def _add_drive_pressed(self) -> None:
        group = self.add_drive()
        group.kind.setFocus(Qt.TabFocusReason)

    def remove_drive(self, group: Group) -> None:
        """Take the drive ``group`` away, its files with it: once asked, when it holds a file or a frame interval."""
        if group not in self.drives():
            return
        if group.typed() and not ask(self, DRIVE_REMOVE.title, DRIVE_REMOVE.sentence, DRIVE_REMOVE.keep,
                                     DRIVE_REMOVE.remove):
            return
        self._take_away(group)
        if self.isVisible():
            self.add_drive_button.setFocus(Qt.TabFocusReason)
        self._joined()

    def add_file(self, group: "Group | None" = None, path: "str | None" = None) -> FileRow:
        """A file row more, at the end of ``group`` (the spontaneous one when None), holding ``path``."""
        group = self.spontaneous if group is None else group
        row = group.table.add_row()
        if path:
            row.path.set_value(path)
        return row

    def rows(self) -> list:
        """Every file row, in the order made, each with its group: ``(row, group)``."""
        found = [(row, group) for group in self.groups for row in group.table.rows()]
        return sorted(found, key=lambda one: one[0].made)

    def row_of(self, number: int) -> "FileRow | None":
        """The file row the engine names ``Recording number``."""
        rows = self.rows()
        return rows[number - 1][0] if 1 <= number <= len(rows) else None

    def _take_away(self, group: Group) -> None:
        """The drive ``group`` out of the table, its files with it; what was said under them goes at the next
        numbering."""
        self.groups.remove(group)
        self._box.removeWidget(group)
        group.hide()
        group.deleteLater()

    def _numbered(self) -> None:
        """Each file row numbered in the order made. A refusal's sentence under a row that is gone goes with it, and one
        under a row whose number changed names the row by its new number ("Recording 3" becomes "Recording 2")."""
        rows = [row for row, _group in self.rows()]
        for row in [row for row in self._marked if row not in rows]:
            del self._marked[row]
        for number, row in enumerate(rows, start=1):
            old = row.number.text()
            row.number.setText(str(number))
            said = self._marked.get(row)
            if said is not None and old and old != str(number):
                renamed = re.sub(rf"\bRecording {re.escape(old)}\b", f"Recording {number}", said)
                if renamed != said:
                    self._marked[row] = renamed
                    self._group_of(row).table.set_reading(row, "err", renamed)

    def _changed(self) -> None:
        self._numbered()
        self.changed.emit()

    def _joined(self) -> None:
        self._numbered()
        self.joined.emit()
        self.changed.emit()

    def _row_edited(self, row) -> None:
        if self._marked.pop(row, None) is not None:
            self._group_of(row).table.set_reading(row, "", "")

    def _group_of(self, row) -> Group:
        return next(group for group in self.groups if row in group.table.rows())

    # ── the frame interval of every recording ──
    def fill_intervals(self, text: str) -> None:
        """Every file row's frame interval set to ``text``, as a person gave it for every recording, and a row made from
        now on opens at it."""
        self._every = text.strip()
        for row, _group in self.rows():
            row.open_at(self._every, typed=True)

    def open_intervals(self, text: str) -> None:
        """Every file row's frame interval set to ``text``, as the page gives it, but one a person typed or cleared, which
        stands; and a row made from now on opens at it. For a table that holds no file yet (``holds_a_file``): an
        interval is a fact of the recording beside it."""
        self._every = text.strip()
        for row, _group in self.rows():
            if not row.interval_typed:
                row.open_at(self._every)

    def holds_a_file(self) -> bool:
        """Whether any row names a file."""
        return any(row.path.edit.text().strip() for row, _group in self.rows())

    # ── what the table holds ──
    def entries(self) -> list:
        """Every file row as typed (``Entry``), in the order made."""
        places = {group: at for at, group in enumerate(self.groups)}
        return [Entry(number, row.path.edit.text().strip(), row.interval.value_or_none(), group.tone_values(),
                      places[group], group.on() or None)
                for number, (row, group) in enumerate(self.rows(), start=1)]

    def value(self, *, phase: float = 0.0, variables: int = 1, frames=None, wait: bool = False) -> tuple:
        """The rows of the table the bench experiment is written from, in the order made: each file's frames read by
        ``frames`` (by default as an inference reads them for ``variables`` variables, on a thread of their own, a file
        read before for as many not read again while its modification time and its size stand: ``FileFrames``), its frame
        interval in seconds, and its group's tones, on the drive the group is of, at ``phase`` radians at the first
        frame. A file that cannot be read is refused under the recording, or under its columns when it holds another
        count of them, naming it by its place and its file, unless a file before it is still being read; a blank is the
        page's to say first. While a file is being
        read, ``FramesPending`` is raised once every file's reading is under way, unless ``wait``, which waits for
        each."""
        entries = self.entries()
        if frames is None:
            self._frames.keep({entry.path for entry in entries})

            def frames(path):
                return self._frames.of(path, variables, wait=wait)
        rows, pending = [], None
        for entry in entries:
            label = f"Recording {entry.number} ('{entry.path}')"
            try:
                count = frames(entry.path)
            except FramesPending as reading:
                pending = pending or reading
                continue
            except Refusal as refused:
                if pending is not None:
                    continue                 # a file before it is still being read: said once that one has come
                raise Refusal(f"{label}: {refused}", field=refused.field) from None
            interval = math.nan if entry.interval is None else entry.interval / 1000.0
            tones = tuple(experiments.Tone(math.nan if frequency is None else float(frequency),
                                           math.nan if amplitude is None else float(amplitude), float(phase),
                                           entry.entry_point)
                          for frequency, amplitude in entry.tones)
            rows.append(experiments.BenchRecording(entry.path, count, tones, interval))
        if pending is not None:
            raise pending
        return tuple(rows)

    def being_read(self) -> bool:
        """Whether a file of the table is being read now."""
        return self._frames.reading()

    def wait_until_read(self, timeout: float = 30.0) -> None:
        """Every reading of a file of the table under way ended."""
        self._frames.wait(timeout)

    def value_or_none(self) -> list:
        """What a form reads of the table: every file row as typed."""
        return self.entries()

    def words(self) -> str:
        count = len(self.rows())
        return "1 recording" if count == 1 else f"{count} recordings"

    def text(self) -> str:
        return self.words()

    # ── what is said under a row ──
    def say_under(self, number: int, kind: str, sentence: str) -> None:
        """``sentence`` under the file row ``number`` with the marker of ``kind``, unless a refusal's stands there."""
        row = self.row_of(number)
        if row is not None and row not in self._marked:
            self._group_of(row).table.set_reading(row, kind, sentence)

    def mark(self, number: int, sentence: str) -> bool:
        """A refusal's ``sentence`` under the file row ``number``, until the row is edited or ``unmark`` takes it away.
        True when the row is there."""
        row = self.row_of(number)
        if row is None:
            return False
        self._marked[row] = sentence
        self._group_of(row).table.set_reading(row, "err", sentence)
        return True

    def unmark(self) -> None:
        """Every refusal's sentence taken from under its row: what they were said of has changed for every row."""
        self._marked = {}
        self.clear_readings()

    def marked(self) -> list:
        """Every refusal's sentence standing under a row, with the row's number: ``(number, sentence)``."""
        return [(number, self._marked[row]) for number, (row, _group) in enumerate(self.rows(), start=1)
                if row in self._marked]

    def reading(self, number: int) -> tuple:
        """What the line under the file row ``number`` says: its marker and its sentence."""
        row = self.row_of(number)
        return ("", "") if row is None else self._group_of(row).table.reading_of(row)

    def say_what_is_read(self, names, every) -> None:
        """Under each file row, what its file's columns are read as, for the variables ``names`` in the order of the
        columns, a warning where they may hold another of ``every``, the posterior's own (``columns_fact``), beside a
        refusal that stands there and never in its place; nothing under a file not read for as many variables yet, or
        with none to read. Reads nothing: the columns are those the reading of the frames counted."""
        names, every = tuple(names), tuple(every)
        for row, _group in self.rows():
            row.say_read(columns_fact(self._frames.columns(row.path.edit.text().strip(), len(names)), names, every))

    def clear_readings(self) -> None:
        """Every line said nothing again, but a refusal's, which stands until its row is edited."""
        for row, group in self.rows():
            if row not in self._marked:
                group.table.set_reading(row, "", "")
        for group in self.groups:
            group.say("", "")

    # ── what is remembered ──
    def remembered(self) -> dict:
        """What the table is remembered by: each drive's kind and frequencies, and which one it is and of which model, where
        anybody said, and each file with its group, in the order made. Never an amplitude or a frame interval."""
        places = {group: at for at, group in enumerate(self.groups)}
        which = [group.on() for group in self.drives()]
        return {"drives": [[frequency for frequency, _amplitude in group.tone_values()] for group in self.drives()],
                "files": [[places[group], row.path.edit.text().strip()] for row, group in self.rows()],
                **({"which": which, "models": [group.of() for group in self.drives()]} if any(which) else {})}

    def restore(self, held) -> None:
        """The table put back from what ``remembered`` gave: its drives, of their kinds and frequencies, their
        amplitudes blank, and their files, every frame interval blank; anything that cannot be read is passed over,
        and with nothing the table holds one blank spontaneous row."""
        for group in list(self.drives()):
            self._take_away(group)
        self.spontaneous.table.set_value([])
        self._marked = {}
        drives = held.get("drives") if isinstance(held, dict) else None
        files = held.get("files") if isinstance(held, dict) else None
        said = [held.get(key) if isinstance(held, dict) else None for key in ("which", "models")]
        for at, frequencies in enumerate(drives if isinstance(drives, list) else ()):
            if not isinstance(frequencies, list) or len(frequencies) not in (1, 2):
                continue
            on, of = (one[at] if isinstance(one, list) and at < len(one) and isinstance(one[at], str) else ""
                      for one in said)
            group = self._group(len(frequencies), on, of)
            group.set_tone_values([(frequency if _finite(frequency) else None, None) for frequency in frequencies])
        for entry in files if isinstance(files, list) else ():
            if (isinstance(entry, list) and len(entry) == 2 and isinstance(entry[0], int)
                    and 0 <= entry[0] < len(self.groups) and isinstance(entry[1], str)):
                self.add_file(self.groups[entry[0]], entry[1] or None)
        if not self.rows():
            self.spontaneous.table.add_row()
        self._joined()

    def fill_from(self, experiment) -> tuple:
        """The table filled from a saved bench experiment: one drive a condition, its tones' frequencies and amplitudes
        and the drive they are on, and a blank file row a recording, under its condition's group, in the experiment's
        order. A condition this table does not hold, one the posterior in use was not trained on among them, or one at
        another phase than the first it holds, is left out with its recordings, which are no other drive's. What each of
        those is, in words, and the phase of the drives filled, None for none: ``(left, phase)``."""
        for group in list(self.drives()):
            self._take_away(group)
        self.spontaneous.table.set_value([])
        self._marked = {}
        groups, left, phase = {None: self.spontaneous}, [], None
        for condition in experiment.conditions:
            why = _cannot_be_shown(condition, self._drives, on=self.names_drives(), trained=self._trained)
            if not why and phase not in (None, _phase_of(condition.components[0])):
                why = (f"{_saved_drive(condition, self.names_drives())} is at another phase, and the table has one for every "
                       f"tone")
            if why:
                left.append(why)
                continue
            phase = _phase_of(condition.components[0])
            group = self._group(len(condition.components), condition.components[0].entry_point)
            group.set_tone_values([(one.settings.get("freq"), one.settings.get("amp")) for one in condition.components])
            groups[condition.name] = group
        for recording in experiment.recordings:
            if recording.condition in groups:
                self.add_file(groups[recording.condition])
        if not self.rows():
            self.spontaneous.table.add_row()
        self._joined()
        return left, phase

    def stops(self) -> list:
        add = [self.add_drive_button] if self.takes_drives() else []
        return [*(stop for group in self.groups for stop in group.stops()), *add]


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
