"""The rows of the page an experiment is typed on: a variable that is recorded, a drive of the usual set, a range, and the sets
of recordings shown beside them.

Each row shows one part of an experiment as ``core.Helpers.experiment_draft`` holds it and gives it back as it stands, half
typed or wrong: a field that is blank, or that holds no number, gives None. ``changed`` says that a person put something
else in it. What is wrong with a row stands on one line under it, and the field it is about is outlined. The columns of one
table line up, whatever its rows hold.

A number is shown in six figures at the most, and is kept as it was given while its text stands: an interval of 1/2400 s
reads "0.416667" ms and stays that interval.
"""
import math

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QFontMetricsF, QPainter
from PySide6.QtWidgets import QCheckBox, QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from .. import design, fonts, paint
from ..reported import reported
from ..widgets.choice import Choice
from ..widgets.form import Fold
from ..widgets.labeled_inputs import FloatField, IntField
from ..widgets.ruled import Ruled
from .model_rows import _label, _Row, _show_number, _text, _wrapped, column_gap, flat, table_title

# The widths of the look's pixels at the ordinary text size: a variable's name, the least of what it is, the widest list of
# what it is shown in, a number of a table, a count, what a recording of the usual set is, a range's label and an end of it.
NAME_W, EXPR_W, SCALE_W, NUMBER_W, COUNT_W, KIND_W, LABEL_W, END_W = 72, 72, 150, 76, 68, 122, 200, 90
#: How high the bar of a recording is, the least of its width, and the room between two.
BAR_H, BAR_LEAST, BAR_GAP = 9, 3, 4
#: The label of a set's row beside the ranges, and of a set a training is checked on.
SET_W, CHECK_W = 48, 124

NO_UNIT, NOT_CHOSEN = "no unit", "Choose…"
#: How a drive the experiment names and the model has not stands among those a set may have.
NO_SUCH_DRIVE = "{} (the model has no such drive)"
SPONTANEOUS, NO_DRIVE, DRIVEN, DRIVEN_BY = "Spontaneous", "no drive", "Driven", "Driven by {}"


def shown_number(value) -> str:
    """``value`` as a field shows it, in six figures at the most; "" for None."""
    return "" if value is None else f"{value:.6g}"


class HeldNumber(FloatField):
    """A number shown in six figures at the most, which reads as the one it was given while its text stands. ``per`` is how
    many of the unit it is shown in make one of the unit it is held in: 1,000 for seconds shown in milliseconds."""

    def __init__(self, said: str = "", width: int = NUMBER_W, per: float = 1.0) -> None:
        super().__init__(None)
        self._per, self._held = per, ("", None)
        self.setAccessibleName(said)
        self.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.setFont(fonts.inter("body", tabular=True))
        self.setFixedWidth(design.scaled(width))

    def value_or_none(self) -> "float | None":
        """The number in the unit it is held in, None for a text that is none."""
        words, value = self._held
        if self.text().strip() == words:
            return value
        typed = super().value_or_none()
        return typed if typed is None or self._per == 1.0 else typed / self._per

    def typed(self) -> "float | str | None":
        """The number, the text itself where it is none, and None for a blank."""
        value = self.value_or_none()
        return self.text().strip() or None if value is None else value

    def hold(self, value) -> None:
        """Show ``value``. A text that reads as it already stays as it was typed; so does one that is no number, or none
        yet, where there is none to show."""
        if self.value_or_none() != value:
            words = "" if value is None else shown_number(value * self._per)
            self._held = (words, value)
            self.setText(words)

    def drop_half_typed(self) -> None:
        """A text that is no number, or none yet, gone: it was typed in what the page showed before."""
        if self.value_or_none() is None:
            self.clear()

    def stand_as(self, other: "HeldNumber") -> None:
        """The text that stands in ``other``, and the number it reads as while nobody types over it."""
        self._held = other._held
        self.setText(other.text())


def _stand_as(fields, others) -> None:
    """Each of ``fields``, those of a row made again, with what stands in its like of ``others``, letter for letter."""
    for field, other in zip(fields, others):
        if isinstance(field, HeldNumber):
            field.stand_as(other)
        else:
            field.setText(other.text())


def _count(said: str = "", width: int = COUNT_W) -> IntField:
    """A box for a whole number, its digits of equal width and at the right, blank."""
    field = IntField(None)
    field.setAccessibleName(said)
    field.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    field.setFont(fonts.inter("body", tabular=True))
    field.setFixedWidth(design.scaled(width))
    return field


def show_in(field, value) -> None:
    """``value`` in ``field``, a count or another number, as it is held."""
    if isinstance(field, HeldNumber):
        field.hold(value)
    else:
        _show_number(field, value)


def widest(words) -> int:
    """The room the widest of ``words`` takes, in pixels, at the body's size."""
    metrics = QFontMetricsF(fonts.inter("body"))
    return max((math.ceil(metrics.horizontalAdvance(word)) + 1 for word in words), default=0)


def _unit(words: str, width: int = 0) -> QLabel:
    """The unit after a field, in a column ``width`` pixels wide where that is given."""
    label = _label(words)
    if width:
        label.setFixedWidth(width)
    return label


class _Begun(_Row):
    """A row a person adds and takes away. ``began`` is what it held as it was added, None for one that was there: only
    what was typed since is asked about as it goes."""

    def __init__(self) -> None:
        super().__init__()
        self.began: dict | None = None

    def value(self) -> dict:
        raise NotImplementedError

    def is_typed(self) -> bool:
        return self.value() != self.began


# ── what is recorded ─────────────────────────────────────────────────────────────────────────────────────────────────
def variable_columns(grid: QGridLayout, units) -> None:
    """The widths of a variable's columns: its name, what it is, what it is shown in, its noise and that one's unit, and
    the button that takes it away."""
    for at, width in enumerate((NAME_W, EXPR_W, SCALE_W, NUMBER_W)):
        grid.setColumnMinimumWidth(at, design.scaled(width))
    grid.setColumnMinimumWidth(4, widest(units))
    grid.setColumnMinimumWidth(5, design.scaled(design.SIZE["field_h"]))
    grid.setColumnStretch(1, 1)


class ShareRow(_Row):
    """How often a set records one variable."""

    def __init__(self) -> None:
        super().__init__()
        self.about = _wrapped("")
        self.about.setFixedWidth(design.scaled(LABEL_W))
        self.share = HeldNumber(width=END_W)
        for at, part in enumerate((self.about, self.share, _label("of the sets"))):
            self.grid.addWidget(part, 0, at)
        self.grid.addWidget(self.line, 1, 0, 1, 4)
        self.grid.setColumnStretch(3, 1)

    def call(self, name: str, at: int) -> None:
        """Name the variable it is about, the one in place ``at``."""
        self.about.setText(f"How often {name or 'it'} is recorded")
        self.share.setAccessibleName(f"How often variable {at + 1} is recorded")

    def _fields(self) -> list:
        return [self.share]


class RecordedRow(_Begun):
    """A variable that is recorded: its name, what it is of the model, the scale it is shown in, and the noise the instrument
    adds, in that scale's unit. ``share`` is the row of how often a set records it, which the page puts elsewhere."""

    ASKED = ("Remove this variable?", "Its name, what it is and its noise go with it.")

    def __init__(self, scales: dict) -> None:
        super().__init__()
        self._units = [*scales.items(), (None, "")]
        self.name, self.expr = _text("", width=NAME_W), _text("")
        self.expr.setMinimumWidth(design.scaled(EXPR_W))
        self.scale = Choice(most=SCALE_W)
        for scale, unit in scales.items():
            self.scale.addItem(f"{unit} ({scale})")
        self.scale.addItem(NO_UNIT)
        self.scale.setPlaceholderText(NOT_CHOSEN)
        self.scale.setFixedWidth(design.scaled(SCALE_W))
        self.noise = HeldNumber()
        self.unit = _unit("", widest(scales.values()))
        self._beside = None                                      # what the noise was in as it was typed: ``_shown_in``
        self.share = ShareRow()
        for at, part in enumerate((self.name, self.expr, self.scale, self.noise, self.unit, self.remove)):
            self.grid.addWidget(part, 0, at)
        self.grid.addWidget(self.line, 1, 0, 1, 6)
        variable_columns(self.grid, scales.values())
        self.noise.textChanged.connect(self._noise_typed)        # first, so that the page reads the unit it was typed in
        for field in (self.name, self.expr, self.noise, self.share.share):
            field.textChanged.connect(self.changed)
        self.scale.currentIndexChanged.connect(self._scale_chosen)

    def _scale_chosen(self, _at: int) -> None:
        self._say_the_unit()
        self.changed.emit()

    def _say_the_unit(self) -> None:
        at = self.scale.currentIndex()
        self.unit.setText(self._units[at][1] if at >= 0 else "")

    def _shown_in(self) -> "str | None":
        """The unit the variable is shown in, "" for none, and None while nothing is chosen."""
        return self.unit.text() if self.scale.currentIndex() >= 0 else None

    def _noise_typed(self, _text: str) -> None:
        self._beside = self._shown_in()

    def typed_elsewhere(self) -> tuple:
        """The noise as it stands, "" for none and for what is no number yet, what it was in as it was typed, the variable's
        name, and what that is shown in: for the page, which says it where the two units are not one."""
        noise = self.noise.text().strip() if self.noise.value_or_none() else ""      # zero is zero in any unit
        return noise, self._beside, self.name.text().strip(), self._shown_in()

    def number(self, at: int) -> None:
        """Name every control for a screen reader, as the variable in place ``at``."""
        for part, said in ((self.name, "Name of variable {}"), (self.expr, "What variable {} is"),
                           (self.scale, "What variable {} is shown in"), (self.noise, "Noise of variable {}"),
                           (self.remove, "Remove variable {}")):
            part.setAccessibleName(said.format(at + 1))
        self.share.call(self.name.text().strip(), at)

    def value(self) -> dict:
        at = self.scale.currentIndex()
        return {"name": self.name.text(), "expr": self.expr.text(), "scale": self._units[at][0] if at >= 0 else "",
                "noise": self.noise.typed(), "keep": self.share.share.value_or_none()}

    def show_value(self, held: dict) -> None:
        self.name.setText(held["name"])
        self.expr.setText(held["expr"])
        self.expr.setCursorPosition(0)
        self._show_in(held["scale"])
        self.noise.hold(held["noise"])
        self._beside = self._shown_in()                          # a noise is held in what its variable is shown in
        self.share.share.hold(held["keep"])

    def _show_in(self, chosen: "str | None") -> None:
        """The scale ``chosen``, None for no unit and "" for none yet."""
        names = [scale for scale, _unit in self._units]
        if chosen not in ("", *names):                           # a scale of the file's that the model has not
            self._units.append((chosen, ""))
            names.append(chosen)
            self.scale.addItem(chosen)
        self.scale.setCurrentIndex(names.index(chosen) if chosen != "" else -1)
        self._say_the_unit()

    def take_over(self, old: "RecordedRow") -> None:
        """What stands in ``old``, this variable's row as it was made for its model's units before."""
        _stand_as([*self._fields(), self.share.share], [*old._fields(), old.share.share])
        self._show_in(old.value()["scale"])
        self._beside = old._beside
        self.began = old.began

    def _fields(self) -> list:
        return [self.name, self.expr, self.noise]

    def stops(self) -> list:
        return [self.name, self.expr, self.scale, self.noise, self.remove]


def recorded_titles(scales: dict) -> QWidget:
    """The titles over the variables, over a light rule."""
    return _titles(lambda grid: variable_columns(grid, scales.values()),
                   ((0, 1, "Variable"), (1, 1, "What it is"), (2, 1, "Shown in"), (3, 3, "Noise of the instrument")))


def _titles(columns, words) -> QWidget:
    """A table's titles, each (its column, how many it stands over, its words), over a light rule, with room between the rule
    and the first row."""
    whole = QWidget()
    lines = QVBoxLayout(whole)
    flat(lines)
    lines.setSpacing(0)
    held = Ruled(bottom=design.SIZE["hair"], gap_bottom=design.scaled(design.GAP["field_message"]))
    grid = QGridLayout()
    flat(grid)
    grid.setHorizontalSpacing(column_gap())
    grid.setVerticalSpacing(0)
    columns(grid)
    for at, span, title in words:
        grid.addWidget(table_title(title), 0, at, 1, span)
    for at in range(grid.columnCount()):                         # a column no widget stands in alone loses its gap
        kept = QWidget()
        kept.setFixedHeight(0)
        grid.addWidget(kept, 1, at)
    held.box.addLayout(grid)
    lines.addWidget(held)
    lines.addSpacing(design.scaled(design.GAP["side_block"]))
    return whole


# ── the usual set ────────────────────────────────────────────────────────────────────────────────────────────────────
def usual_columns(grid: QGridLayout, units) -> None:
    """The widths of the usual set's columns: what drives the recordings, its frequency and its amplitude, each with its
    unit, how many there are, how long each is, and the button that takes a drive away."""
    for at, width in ((0, design.scaled(KIND_W)), (1, design.scaled(NUMBER_W)), (2, widest(("Hz",))),
                      (3, design.scaled(NUMBER_W)), (4, widest(units)), (6, design.scaled(COUNT_W)),
                      (7, design.scaled(COUNT_W)), (8, widest(("s",))), (9, design.scaled(design.SIZE["field_h"]))):
        grid.setColumnMinimumWidth(at, width)
    grid.setColumnStretch(5, 1)


def usual_titles(units) -> QWidget:
    """The titles over the usual set, over a light rule."""
    return _titles(lambda grid: usual_columns(grid, units),
                   ((0, 1, "Recordings"), (1, 2, "Frequency"), (3, 2, "Amplitude"), (6, 1, "How many"),
                    (7, 3, "Length of each")))


class SpontaneousRow(_Row):
    """The recordings of the usual set that nothing drives: how many, and how long each is."""

    def __init__(self, units) -> None:
        super().__init__()
        self.count, self.length = _count("Spontaneous recordings"), HeldNumber("Length of a spontaneous recording", COUNT_W)
        none = _label(NO_DRIVE, "quiet")
        self.grid.addWidget(_label(SPONTANEOUS), 0, 0)
        self.grid.addWidget(none, 0, 1, 1, 4)
        for at, part in ((6, self.count), (7, self.length), (8, _unit("s"))):
            self.grid.addWidget(part, 0, at)
        self.grid.addWidget(self.line, 1, 0, 1, 10)
        usual_columns(self.grid, units)
        for field in (self.count, self.length):
            field.textChanged.connect(self.changed)

    def value(self) -> dict:
        return {"count": self.count.value_or_none(), "length": self.length.value_or_none()}

    def show_value(self, held: dict) -> None:
        show_in(self.count, held["count"])
        self.length.hold(held["length"])

    def take_over(self, old: "SpontaneousRow") -> None:
        """What stands in ``old``, the row as it was made before."""
        _stand_as(self._fields(), old._fields())

    def _fields(self) -> list:
        return [self.count, self.length]

    def stops(self) -> list:
        return [self.count, self.length]


class DrivenRow(_Begun):
    """A drive of the usual set: which of the model's it is, where the model has several, its frequency, its amplitude in the
    drive's own unit, and how many recordings are made with it, each how long."""

    ASKED = ("Remove this drive?", "Its frequency, its amplitude and its recordings go with it.")

    def __init__(self, drives: dict) -> None:
        super().__init__()
        self._drives, self._units, self._name = list(drives), dict(drives), ""
        self.entry = Choice(most=KIND_W)
        for name in self._drives:
            self.entry.addItem(DRIVEN_BY.format(name))
        self.entry.setFixedWidth(design.scaled(KIND_W))
        driven = _label(DRIVEN)
        several = len(self._drives) > 1
        self.freq, self.amp = HeldNumber(), HeldNumber()
        self.unit = _unit("", widest(drives.values()))
        self.count, self.length = _count(), HeldNumber(width=COUNT_W)
        for at, part in ((0, self.entry if several else driven), (1, self.freq), (2, _unit("Hz")), (3, self.amp),
                         (4, self.unit), (6, self.count), (7, self.length), (8, _unit("s")), (9, self.remove)):
            self.grid.addWidget(part, 0, at)
        self.grid.addWidget(self.line, 1, 0, 1, 10)
        if not several:
            self.grid.addWidget(self.entry, 0, 0)
            self.entry.setVisible(False)
        usual_columns(self.grid, drives.values())
        self._beside = ""                                        # the unit that stood beside the amplitude as it was typed
        self.amp.textChanged.connect(self._amplitude_typed)
        for field in (self.freq, self.amp, self.count, self.length):
            field.textChanged.connect(self.changed)
        self.entry.currentIndexChanged.connect(self._entry_chosen)
        self._say_the_unit()

    def _say_the_unit(self) -> None:
        self.unit.setText(self._units.get(self._entry(), ""))

    def _entry(self) -> str:
        at = self.entry.currentIndex()
        return self._drives[at] if at >= 0 else ""

    def _entry_chosen(self, _at: int) -> None:
        self._say_the_unit()
        self.changed.emit()

    def _amplitude_typed(self, _text: str) -> None:
        self._beside = self.unit.text()

    def typed_elsewhere(self) -> tuple:
        """The amplitude as it stands, "" for none and for what is no number yet, the unit that stood beside it as it was
        typed, the drive, and the drive's own unit: for the page, which says it where the two units are not one."""
        return self.amp.text().strip() if self.amp.value_or_none() else "", self._beside, self._entry(), self.unit.text()

    def number(self, at: int) -> None:
        for part, said in ((self.entry, "Which drive drive {} is"), (self.freq, "Frequency of drive {}"),
                           (self.amp, "Amplitude of drive {}"), (self.count, "Recordings with drive {}"),
                           (self.length, "Length of a recording with drive {}"), (self.remove, "Remove drive {}")):
            part.setAccessibleName(said.format(at + 1))

    def value(self) -> dict:
        return {"name": self._name, "entry": self._entry(), "freq": self.freq.value_or_none(),
                "amp": self.amp.value_or_none(), "count": self.count.value_or_none(),
                "length": self.length.value_or_none()}

    def show_value(self, held: dict) -> None:
        self._name = held["name"]
        for field, key in ((self.freq, "freq"), (self.amp, "amp"), (self.count, "count"), (self.length, "length")):
            show_in(field, held[key])
        self._drive_of(held["entry"])
        self._beside = self.unit.text()                          # an amplitude is held in its drive's unit

    def _drive_of(self, entry: str) -> None:
        """The drive ``entry``, "" for none."""
        if entry and entry not in self._drives:                  # a drive of the file's that the model has not
            self._drives.append(entry)
            self.entry.addItem(DRIVEN_BY.format(entry))
        self.entry.setCurrentIndex(self._drives.index(entry) if entry else -1)
        self._say_the_unit()

    def take_over(self, old: "DrivenRow") -> None:
        """What stands in ``old``, this drive's row as it was made for its model's units before."""
        self._name = old._name
        _stand_as(self._fields(), old._fields())
        self._drive_of(old.value()["entry"])
        self._beside = old._beside
        self.began = old.began

    def _fields(self) -> list:
        return [self.freq, self.amp, self.count, self.length]

    def stops(self) -> list:
        return [self.entry, self.freq, self.amp, self.count, self.length, self.remove]


# ── the ranges ───────────────────────────────────────────────────────────────────────────────────────────────────────
class RangeRow(_Row):
    """A range a training draws from: its label, its two ends and their unit, and beside them what it comes to in words.
    What a person types into it is kept apart from what the page shows there (``take_typed``)."""

    def __init__(self, words: str, unit: str = "", *, whole: bool = False) -> None:
        super().__init__()
        ends = [_count(width=END_W) if whole else HeldNumber(width=END_W) for _end in range(2)]
        self.lo, self.hi = ends
        self._name_the_fields(words)
        self.label = _wrapped(words)
        self.label.setFixedWidth(design.scaled(LABEL_W))
        self.unit, self.comes_to = _label(unit), _label("", "small")
        for at, part in enumerate((self.label, self.lo, _label("to"), self.hi, self.unit, self.comes_to)):
            self.grid.addWidget(part, 0, at)
        self.grid.addWidget(self.line, 1, 0, 1, 7)
        self.grid.setColumnStretch(6, 1)
        self._typed = self._showing = False
        self._beside: "list[str | None]" = [unit, unit]          # the unit each end was typed in; None: the next one shown
        for at, field in enumerate(ends):
            field.textChanged.connect(lambda _text, at=at: self._text_changed(at))

    def _name_the_fields(self, words: str) -> None:
        for field, said in ((self.lo, "Lower end of {}"), (self.hi, "Upper end of {}")):
            field.setAccessibleName(said.format(words[:1].lower() + words[1:]))

    def call(self, words: str) -> None:
        """Call the range ``words``, on its label and to a screen reader."""
        if self.label.text() != words:
            self.label.setText(words)
            self._name_the_fields(words)

    def _text_changed(self, at: int) -> None:
        self._typed |= not self._showing
        self._beside[at] = None if self._showing else self.unit.text()
        self.changed.emit()

    def set_unit(self, unit: str) -> None:
        """The unit its ends are read in. Those the page shows are in the one it says next."""
        self.unit.setText(unit)
        self._beside = [unit if was is None else was for was in self._beside]

    def typed_elsewhere(self) -> tuple:
        """Each of its ends as it stands, with the unit that stood beside it as it was typed; and the one they are read in:
        for the page, which says it where the two are not one."""
        return tuple((field.text().strip(), was or "") for field, was in zip(self._fields(), self._beside)), self.unit.text()

    def take_typed(self) -> bool:
        """Whether a person typed into it since this was asked last."""
        typed, self._typed = self._typed, False
        return typed

    def held(self) -> list:
        return [self.lo.value_or_none(), self.hi.value_or_none()]

    def show_ends(self, ends) -> None:
        self._showing, self._beside = True, [None, None]         # an end that reads as it did is the page's too
        try:
            for field, value in zip((self.lo, self.hi), ends):
                show_in(field, value)
        finally:
            self._showing = False

    def _fields(self) -> list:
        return [self.lo, self.hi]

    def wrong(self) -> list:
        """The fields an error of the range outlines: those that hold no number, else both."""
        return [field for field in (self.lo, self.hi) if field.value_or_none() is None] or [self.lo, self.hi]

    def stops(self) -> list:
        return [self.lo, self.hi]


class DrivesRow(_Row):
    """Which of a model's drives a set may have: a tick for each, under one another, and one for each of ``gone``, a drive
    the experiment names and the model has not, which is told as one, so that it can be taken out."""

    def __init__(self, words: str, drives, gone=()) -> None:
        super().__init__()
        label = _wrapped(words)
        label.setFixedWidth(design.scaled(LABEL_W))
        self.grid.addWidget(label, 0, 0, Qt.AlignTop)
        ticks = QVBoxLayout()
        flat(ticks)
        ticks.setSpacing(design.scaled(design.GAP["field_message"]))
        self.ticks = {}
        for name in (*drives, *gone):
            self.ticks[name] = tick = QCheckBox(NO_SUCH_DRIVE.format(name) if name in gone else name)
            tick.setAccessibleName(f"A set may have the drive {name}")
            ticks.addWidget(tick)
            tick.toggled.connect(self._ticked)
        self.grid.addLayout(ticks, 0, 1)
        self.grid.addWidget(self.line, 1, 0, 1, 2)
        self.grid.setColumnStretch(1, 1)
        self._typed = self._showing = False

    def _ticked(self, _on: bool) -> None:
        self._typed |= not self._showing
        self.changed.emit()

    def take_typed(self) -> bool:
        typed, self._typed = self._typed, False
        return typed

    def held(self) -> list:
        return [name for name, tick in self.ticks.items() if tick.isChecked()]

    def show_ends(self, names) -> None:
        self._showing = True
        try:
            for name, tick in self.ticks.items():
                tick.setChecked(name in names)
        finally:
            self._showing = False

    def stops(self) -> list:
        return list(self.ticks.values())


class FieldRow(_Row):
    """A label, a field with what stands beside it, and the line of what is wrong with it."""

    def __init__(self, words: str, field: QWidget, *beside, wide: bool = False) -> None:
        super().__init__()
        self.field = field
        label = _label(words)
        label.setFixedWidth(design.scaled(LABEL_W))
        self.grid.addWidget(label, 0, 0)
        line = QHBoxLayout()
        flat(line)
        line.setSpacing(column_gap())
        line.addWidget(field, int(wide))
        for part in beside:
            line.addWidget(part)
        if not wide:
            line.addStretch(1)
        self.grid.addLayout(line, 0, 1)
        self.grid.addWidget(self.line, 1, 1)
        self.grid.setColumnStretch(1, 1)

    def _fields(self) -> list:
        return [self.field]


class RareFold(Fold):
    """"Rarely changed" for this page's own rows: ``held`` is the column they stand in. An error in one of them opens it."""

    def __init__(self) -> None:
        super().__init__()
        self._wrong = False
        self.held = QVBoxLayout()
        flat(self.held)
        self.held.setSpacing(design.scaled(design.GAP["side_block"]))
        self.grid.addLayout(self.held, 0, 0, 1, 2)

    def _in_error(self) -> bool:
        return self._wrong

    def say(self, words: str, summary: str) -> None:
        """What its button says, and the line of its values while it is shut."""
        self.button.setText(words)
        self.summary.setText(summary)

    def set_wrong(self, wrong: bool) -> None:
        self._wrong = wrong
        if wrong and not self.is_open():
            self.set_open(True)


# ── the sets beside the ranges ───────────────────────────────────────────────────────────────────────────────────────
class SetBars(QWidget):
    """A set of recordings as a row of bars, one a recording, as wide as it is long: an outline for one that nothing drives,
    filled for a driven one. ``most`` is the length, in seconds, and the count of the largest set it is shown beside, so
    that sets under one another are drawn to one measure."""

    def __init__(self) -> None:
        super().__init__()
        self._bars, self._most = (), (1.0, 1)
        self.setFixedHeight(design.scaled(BAR_H))
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def show_set(self, bars, most) -> None:
        """Show ``bars``, each (its length in seconds, whether it is driven)."""
        self._bars, self._most = tuple(bars), most
        self.update()

    def widths(self) -> list:
        """The width of each bar, in pixels: to the measure of the largest set, none narrower than can be seen, all of
        them inside the row."""
        gap, least = design.scaled(BAR_GAP), design.scaled(BAR_LEAST)
        length, count = self._most
        per = max(self.width() - (count - 1) * gap, 0) / max(length, 1e-12)
        made = [max(per * long, least) for long, _driven in self._bars]
        room = max(self.width() - (len(made) - 1) * gap, 0)
        return made if sum(made) <= room else [one * room / sum(made) for one in made]

    @reported()
    def paintEvent(self, _event):
        painter = QPainter(self)
        try:                                                     # a raise below must not leave a live painter on the widget
            at, ink = 0.0, design.colour("rule")
            for (_long, driven), width in zip(self._bars, self.widths()):
                paint_bar(painter, QRectF(at, 0, width, self.height()), ink, driven)
                at += width + design.scaled(BAR_GAP)
        finally:
            painter.end()


def paint_bar(painter, box: QRectF, ink, driven: bool) -> None:
    """One recording's bar in ``box``: filled where it is ``driven``, else its outline."""
    if driven:
        painter.fillRect(box, ink)
    else:
        paint.fill_px(painter, box, ink, top=1, bottom=1, left=1, right=1)


class _Key(QWidget):
    """The key to the bars: a short one of one kind beside its word."""

    def __init__(self, words: str, driven: bool) -> None:
        super().__init__()
        self._driven = driven
        line = QHBoxLayout(self)
        flat(line)
        self._w = design.scaled(18)
        line.addSpacing(self._w + column_gap())
        line.addWidget(_label(words, "small"))

    @reported()
    def paintEvent(self, _event):
        painter = QPainter(self)
        try:
            high = design.scaled(BAR_H)
            paint_bar(painter, QRectF(0, (self.height() - high) / 2, self._w, high), design.colour("rule"), self._driven)
        finally:
            painter.end()


def bars_key() -> QWidget:
    """What the bars mean."""
    held = QWidget()
    line = QHBoxLayout(held)
    flat(line)
    line.setSpacing(design.scaled(design.SIZE["row_gap"]))
    for part in (_Key("spontaneous", False), _Key("driven", True), _label("width: its length", "small")):
        line.addWidget(part)
    line.addStretch(1)
    return held


class DrawnSet(Ruled):
    """One of the sets a training might draw: its place, its words, and its bars, over a light rule."""

    def __init__(self, at: int) -> None:
        room = design.scaled(design.GAP["side_block"])
        super().__init__(bottom=design.SIZE["hair"], colour="rule_light", gap_top=room, gap_bottom=room)
        self.words, self.bars = _wrapped(""), SetBars()
        line = QHBoxLayout()
        flat(line)
        line.setSpacing(column_gap())
        place = _label(f"Set {at + 1}", "strong")
        place.setFixedWidth(design.scaled(SET_W))
        line.addWidget(place, 0, Qt.AlignTop)
        beside = QVBoxLayout()
        flat(beside)
        beside.setSpacing(design.scaled(design.GAP["field_message"]))
        beside.addWidget(self.words)
        beside.addWidget(self.bars)
        line.addLayout(beside, 1)
        self.box.addLayout(line)


class CheckedSet(QWidget):
    """One of the sets a training is checked on: which it is, and what it holds."""

    def __init__(self) -> None:
        super().__init__()
        self.name, self.words = _wrapped("", "strong"), _wrapped("")
        self.name.setFixedWidth(design.scaled(CHECK_W))
        self.words.setAlignment(Qt.AlignTop | Qt.AlignLeft)      # beside the first line of a name of two
        line = QHBoxLayout(self)
        flat(line)
        line.setSpacing(column_gap())
        line.addWidget(self.name, 0, Qt.AlignTop)
        line.addWidget(self.words, 1)
