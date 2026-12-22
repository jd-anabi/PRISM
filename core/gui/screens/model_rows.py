"""The rows of the page a model is typed on: a variable's equation, a named expression, a drive, a number with its range, a
constant.

Each row shows one part of a model as ``core.Helpers.model_draft`` holds it and gives it back as it stands, half typed
or wrong: a field that is blank, or that holds no number, gives None. ``changed`` says that a person, or the page, put
something else in it. What is wrong with a row stands on one line under it, and the field it is about is outlined. The
columns of one table line up, whatever its rows hold; a name too long for its column wraps inside itself.
"""
import math

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

from core.Helpers import model_draft, model_store

from .. import design, fonts, style
from ..widgets.choice import Choice
from ..widgets.form import _Line
from ..widgets.labeled_inputs import COMMA_SENTENCE, FloatField
from ..widgets.marker import painted_icon
from ..widgets.page import _may_wrap
from ..widgets.ruled import Ruled

# The widths of the look's pixels at the ordinary text size: a variable's or an expression's name, a number of a table,
# the least of a start's number, and the least of the names beside a table's numbers.
NAME_W, NUMBER_W, START_W, FOUND_W = 64, 80, 56, 64

# The room a box that is typed in keeps beside its words, more than one that is only chosen from.
_CARET_W = 6

#: What a list of units offers; any other unit can be typed in its place.
LENGTHS, TIMES = ("nm", "um", "mm"), ("ms", "s", "us")
NO_UNIT = "none"
FORCES = ("pN", "nN", "fN", "N", NO_UNIT)
DRIVE_UNITS = ("pN", "nN", "N", "nm", "um", "nm/ms")
INPUT_UNITS = ("K", "nm", "ms", "pN", "N")
CONSTANT_UNITS = ("J/K", "J", "nm", "ms", "pN", "K")

#: How a variable starts: by the word a model file has for a start drawn from a range, "" for one number.
STARTS = {"": "a number", "whole": "a whole number from", "uniform": "any number from"}
#: What a drive is divided by, in the order the list shows them.
OWN_SCALE, NAMED_SCALE, WORKED_OUT = "the model's own scale", "a scale of its own", "an expression"
FIRST_DRIVE_SCALE = "f_scale"
#: How a name that a drive's expression reads is given.
A_SCALE, A_CONSTANT = "a scale with a range", "a constant"
#: How the training reads a parameter, by the word a model file has for it.
READ_AS = {"linear": "plain", "log": "on a log scale"}


def column_gap() -> int:
    """The space between two columns of a table, at the text size in force."""
    return design.scaled(design.GAP["marker_text"])


def number_words(value) -> str:
    """A number as a field shows it: the fewest digits that read back as the same number, "" for None."""
    if value is None:
        return ""
    words = repr(float(value))
    return words[:-2] if words.endswith(".0") else words


def _label(words: str, cls: str = "") -> QLabel:
    """A label of one line, its words as they are."""
    label = QLabel(words)
    label.setTextFormat(Qt.PlainText)
    if cls:
        style.set_class(label, cls=cls)
        if cls == "strong":                                  # given at build: one given after a sheet dressed it is lost
            label.setFont(fonts.inter("strong"))
    return label


def _wrapped(words: str, cls: str = "") -> QLabel:
    """A label that wraps, inside a long name too."""
    label = _label(_may_wrap(words), cls)
    label.setWordWrap(True)
    return label


def _text(said: str, hint: str = "", width: int = 0) -> QLineEdit:
    """A box for one line of text, ``said`` its name to a screen reader; of ``width`` when that is given."""
    field = QLineEdit()
    field.setAccessibleName(said)
    field.setPlaceholderText(hint)
    if width:
        field.setFixedWidth(design.scaled(width))
    return field


def _number(said: str, width: int = NUMBER_W) -> FloatField:
    """A box for a number, its digits of equal width and at the right, blank."""
    field = FloatField(None)
    field.setAccessibleName(said)
    field.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    field.setFont(fonts.inter("body", tabular=True))
    field.setFixedWidth(design.scaled(width))
    return field


def _show_number(field: FloatField, value) -> None:
    """``value`` in ``field``. A text that reads as it already stays as it was typed; so does one that is no number, or none
    yet, where there is none to show: a person may be in the middle of it."""
    if field.value_or_none() != value:
        field.setText(number_words(value))


def comma_in(field: QWidget | None) -> str:
    """What a comma typed for a point in ``field`` is told, from the moment it is there; "" for a field without one."""
    boxes = field.shown() if isinstance(field, StartField) else (field,)
    return COMMA_SENTENCE if any(isinstance(box, FloatField) and "," in box.text() for box in boxes) else ""


def outline(field: QWidget, sentence: str) -> None:
    """Outline ``field`` as one in error under ``sentence``, or take that back with ""; a number keeps what it says of
    itself, that a comma is no decimal sign."""
    if isinstance(field, StartField):
        for one in field.shown():
            outline(one, sentence)
    elif isinstance(field, FloatField):
        field.set_error(sentence or field.own_error())
    elif isinstance(field, QLineEdit):
        style.set_class(field, state="error" if sentence else "")
        field.setAccessibleDescription(sentence)


def flat(box) -> None:
    """A layout with no margin of its own."""
    box.setContentsMargins(0, 0, 0, 0)


def remove_button(words: str) -> QPushButton:
    """The button at a row's end that takes the row away."""
    button = QPushButton()
    button.setObjectName("iconButton")
    button.setIcon(painted_icon("close"))
    side = design.scaled(design.SIZE["marker"])
    button.setIconSize(QSize(side, side))
    button.setFixedWidth(design.scaled(design.SIZE["field_h"]))
    button.setToolTip(words)
    return button


class UnitChoice(Choice):
    """A unit: chosen from a list, or typed. Its letters count as typed, a millinewton being no meganewton."""

    changed = Signal()

    def __init__(self, units, said: str) -> None:
        super().__init__()
        self.setEditable(True)
        self.setInsertPolicy(Choice.InsertPolicy.NoInsert)
        self.setCompleter(None)                              # it would finish a unit in whichever case it found first
        self.addItems(list(units))
        self.setAccessibleName(said)
        self.editTextChanged.connect(lambda _text: self.changed.emit())

    def _whole_width(self) -> int:
        """As wide as its longest unit in the box it is typed in, which keeps room for the caret at both its ends."""
        return super()._whole_width() + design.scaled(_CARET_W)

    def unit(self) -> str:
        """The unit as it stands, "" for "none"."""
        words = self.currentText().strip()
        return "" if words == NO_UNIT else words

    def show_unit(self, unit: str) -> None:
        """Show ``unit``, added to the list when it is not there; "" is "none" where the list offers that."""
        words = unit or (NO_UNIT if self.findText(NO_UNIT, Qt.MatchExactly) >= 0 else "")
        if words and self.findText(words, Qt.MatchExactly | Qt.MatchCaseSensitive) < 0:
            self.insertItem(0, words)
        self.setCurrentText(words)


class StartField(QWidget):
    """How a variable starts: a number, or one drawn from a range, whole or any. What was typed for one way is there when
    it is chosen again."""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.kind = Choice()
        for word, words in STARTS.items():
            self.kind.addItem(words, word)
        self.value, self.lo, self.hi = FloatField(0), FloatField(None), FloatField(None)
        self.to = _label("to")
        line = QHBoxLayout(self)
        flat(line)
        line.setSpacing(design.scaled(design.SIZE["indicator"]) // 3)
        line.addWidget(self.kind)
        for part in (self.value, self.lo, self.to, self.hi):
            if part is not self.to:
                part.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                part.setFont(fonts.inter("body", tabular=True))
                part.setMinimumWidth(design.scaled(START_W))
                part.setMaximumWidth(design.scaled(design.SIZE["number_w"]))
                part.textChanged.connect(self.changed)
            line.addWidget(part, 0 if part is self.to else 1)
        line.addStretch(0)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self._dress()

    def _dress(self) -> None:
        drawn = bool(self.kind.currentData())
        self.value.setVisible(not drawn)
        for part in (self.lo, self.to, self.hi):
            part.setVisible(drawn)

    def _kind_changed(self, _index: int) -> None:
        self._dress()
        self.changed.emit()

    def start(self):
        """The start as a model file holds it: a number, a range one is drawn from, or None for a blank."""
        draw = self.kind.currentData()
        if not draw:
            return self.value.value_or_none()
        ends = [field.value_or_none() for field in (self.lo, self.hi)]
        if draw == "whole":
            ends = [int(end) if end is not None and math.isfinite(end) and end.is_integer() else end for end in ends]
        return {"draw": draw, "lo": ends[0], "hi": ends[1]}

    def show_start(self, start) -> None:
        drawn = model_store.is_random_start(start)
        self.kind.setCurrentIndex(self.kind.findData(start["draw"] if drawn else ""))
        for field, value in ((self.lo, start["lo"]), (self.hi, start["hi"])) if drawn else ((self.value, start),):
            _show_number(field, value)

    def shown(self) -> tuple:
        """The numbers in sight."""
        return (self.lo, self.hi) if self.kind.currentData() else (self.value,)

    def stops(self) -> list:
        return [self.kind, self.value, self.lo, self.hi]


class _Row(QWidget):
    """What every row has: ``line``, what is wrong with it, and, where a person adds rows and takes them away, ``remove``,
    the button that does."""

    changed = Signal()
    #: The question its removal asks: its title, and what goes with it; none for a row that no one takes away.
    ASKED = ()

    def __init__(self) -> None:
        super().__init__()
        self.remove = remove_button(self.ASKED[0].rstrip("?")) if self.ASKED else None
        self.line = _Line()
        self.grid = QGridLayout(self)
        flat(self.grid)
        self.grid.setHorizontalSpacing(column_gap())
        self.grid.setVerticalSpacing(design.scaled(design.GAP["field_message"]))

    def _fields(self) -> list:
        """Every field an error may outline."""
        return []

    def say(self, sentence: str = "", *fields) -> None:
        """Say ``sentence`` under the row and outline ``fields``; no sentence takes both back."""
        for field in self._fields():
            outline(field, sentence if field in fields else "")
        self.line.say("err" if sentence else "", sentence)
        self.line.setVisible(self.line.says())

    def _label(self, words: str) -> QLabel:
        label = _label(words, "quiet")
        label.setMinimumHeight(design.scaled(design.SIZE["field_h"]))
        return label


class VariableRow(_Row):
    """A variable: its name, how fast it changes, its noise, and how it starts."""

    ASKED = ("Remove this variable?", "Its equation, its noise and its start go with it.")

    def __init__(self) -> None:
        super().__init__()
        self.name = _text("", width=NAME_W)
        self.rate = _text("")
        self.noise = _text("")
        self.start = StartField()
        self.grid.addWidget(self.name, 0, 0)
        labels = [self._label(words) for words in ("Rate", "Noise", "Starts at")]
        for at, (label, field) in enumerate(zip(labels, (self.rate, self.noise, self.start))):
            label.setFixedWidth(max(one.sizeHint().width() for one in labels))
            self.grid.addWidget(label, at, 1)
            self.grid.addWidget(field, at, 2)
        self.grid.addWidget(self.remove, 0, 3)
        self.grid.addWidget(self.line, 3, 0, 1, 4)
        self.grid.setColumnStretch(2, 1)
        for field in (self.name, self.rate, self.noise):
            field.textChanged.connect(self.changed)
        self.start.changed.connect(self.changed)

    def number(self, at: int) -> None:
        """Name every control for a screen reader, as the variable in place ``at``; the first shows what to type."""
        which = f"variable {at + 1}"
        for part, said in ((self.name, "name of {}"), (self.rate, "rate of {}"), (self.noise, "noise of {}"),
                           (self.start.kind, "how {} starts"), (self.start.value, "start of {}"),
                           (self.start.lo, "lowest start of {}"), (self.start.hi, "highest start of {}"),
                           (self.remove, "remove {}")):
            words = said.format(which)
            part.setAccessibleName(words[0].upper() + words[1:])
        self.rate.setPlaceholderText("" if at else "such as mu*x - x^3")

    def value(self) -> dict:
        return {"name": self.name.text(), "drift": self.rate.text(), "D": self.noise.text(), "init": self.start.start()}

    def show_value(self, held: dict) -> None:
        self.name.setText(held["name"])
        self.rate.setText(str(held["drift"]))
        self.noise.setText(str(held["D"]))
        self.start.show_start(held["init"])

    def is_typed(self) -> bool:
        return bool(self.name.text().strip() or self.rate.text().strip())

    def _fields(self) -> list:
        return [self.name, self.rate, self.noise, self.start]

    def stops(self) -> list:
        return [self.name, self.rate, self.remove, self.noise, *self.start.stops()]


class ExpressionRow(_Row):
    """A named expression: its name and what it stands for."""

    ASKED = ("Remove this expression?", "Its name and what it stands for go with it.")

    def __init__(self) -> None:
        super().__init__()
        self.name = _text("", width=NAME_W)
        self.text = _text("")
        self.grid.addWidget(self.name, 0, 0)
        self.grid.addWidget(self.text, 0, 1)
        self.grid.addWidget(self.remove, 0, 2)
        self.grid.addWidget(self.line, 1, 0, 1, 3)
        self.grid.setColumnStretch(1, 1)
        for field in (self.name, self.text):
            field.textChanged.connect(self.changed)

    def number(self, at: int) -> None:
        for part, said in ((self.name, "Name of expression {}"), (self.text, "What expression {} stands for"),
                           (self.remove, "Remove expression {}")):
            part.setAccessibleName(said.format(at + 1))

    def value(self) -> dict:
        return {"name": self.name.text(), "expr": self.text.text()}

    def show_value(self, held: dict) -> None:
        self.name.setText(held["name"])
        self.text.setText(held["expr"])

    def is_typed(self) -> bool:
        return bool(self.name.text().strip() or self.text.text().strip())

    def _fields(self) -> list:
        return [self.name, self.text]

    def stops(self) -> list:
        return [self.name, self.text, self.remove]


class _Asked(QWidget):
    """One name that a drive's expression reads: whether it is a scale or a constant, and a scale's unit; a constant's
    stands with its value, in the table of constants."""

    def __init__(self, name: str, drive: str, unit: str, constant: bool) -> None:
        super().__init__()
        self.kind = Choice()
        self.kind.addItems([A_SCALE, A_CONSTANT])
        self.kind.setCurrentIndex(int(constant))
        self.kind.setAccessibleName(f"What {name} is, in {drive}")
        self.unit = UnitChoice(INPUT_UNITS, f"Unit of {name}, in {drive}")
        self.unit.show_unit(unit)
        self._in = _label("in")
        line = QHBoxLayout(self)
        flat(line)
        line.setSpacing(column_gap())
        for part in (self.kind, self._in, self.unit):
            line.addWidget(part)
        line.addStretch(1)
        self.dress()

    def is_constant(self) -> bool:
        return self.kind.currentText() == A_CONSTANT

    def dress(self) -> None:
        for part in (self._in, self.unit):
            part.setVisible(not self.is_constant())


class DriveRow(_Row):
    """A drive: its name in the equations, what it is divided by to be a number of theirs, and the unit it is given in.
    ``asked`` holds a control for each name its expression reads that a person says more of. ``constant_asked`` says that
    one of those was made a constant, or a scale again. What was typed for one way of dividing it is there when that way
    is chosen again."""

    ASKED = ("Remove this drive?", "Its name, its unit and its scale go with it.")
    constant_asked = Signal(str, bool)

    def __init__(self) -> None:
        super().__init__()
        self.name = _text("", width=NAME_W)
        self.unit = UnitChoice(DRIVE_UNITS, "")
        self.given_in = _label("given in", "quiet")
        self.divided = Choice()
        self.divided.addItems([OWN_SCALE, NAMED_SCALE, WORKED_OUT])
        self.scale = _text("")
        self.scale.setText(FIRST_DRIVE_SCALE)
        self.expression = _text("", "such as n*k_B*T/x_scale")
        self.asked: dict = {}
        self._labels: dict = {}
        self._units: dict = {}                               # the unit given to each name an expression read, by name
        self.note = _wrapped("", "small")
        self._at = 0

        first = QWidget()
        beside = QHBoxLayout(first)
        flat(beside)
        beside.setSpacing(column_gap())
        for part in (self.name, self.given_in, self.unit):
            beside.addWidget(part)
        beside.addStretch(1)
        name, divided, self._scale_label, self._expression_label = labels = [
            self._label(words) for words in ("Name in the equations", "Divided by", "That scale's name", "Its expression")]
        self._label_w = max(label.sizeHint().width() for label in labels)
        for at, (label, field) in enumerate(zip(labels, (first, self.divided, self.scale, self.expression))):
            label.setFixedWidth(self._label_w)
            self.grid.addWidget(label, at, 0)
            if field is self.divided:
                self.grid.addWidget(field, at, 1, Qt.AlignLeft)
            else:
                self.grid.addWidget(field, at, 1)
        self.grid.addWidget(self.remove, 0, 2)
        self._asked_box = QGridLayout()
        flat(self._asked_box)
        self._asked_box.setHorizontalSpacing(column_gap())
        self._asked_box.setVerticalSpacing(design.scaled(design.GAP["field_message"]))
        self._asked_box.setColumnStretch(1, 1)
        self.grid.addLayout(self._asked_box, 4, 0, 1, 2)
        self.grid.addWidget(self.note, 5, 1)
        self.grid.addWidget(self.line, 6, 0, 1, 3)
        self.grid.setColumnStretch(1, 1)
        self.divided.setCurrentIndex(self.divided.findText(NAMED_SCALE))
        self._dress()
        for field in (self.name, self.scale, self.expression):
            field.textChanged.connect(self.changed)
        self.unit.changed.connect(self.changed)
        self.divided.currentIndexChanged.connect(self._divided_changed)

    def _dress(self) -> None:
        way = self.divided.currentText()
        for part in (self.given_in, self.unit, self.scale, self._scale_label):
            part.setVisible(way != OWN_SCALE)
        for part in (self.expression, self._expression_label, *self.asked.values(), *self._labels.values()):
            part.setVisible(way == WORKED_OUT)

    def _divided_changed(self, _index: int) -> None:
        self._dress()
        self.changed.emit()

    def number(self, at: int) -> None:
        self._at = at
        for part, said in ((self.name, "Name of drive {}"), (self.unit, "Unit drive {} is given in"),
                           (self.divided, "What drive {} is divided by"), (self.scale, "Name of the scale of drive {}"),
                           (self.expression, "Expression for the scale of drive {}"), (self.remove, "Remove drive {}")):
            part.setAccessibleName(said.format(at + 1))

    def ask_about(self, names, constants) -> None:
        """Hold a control for each of ``names``, those among ``constants`` shown as constants; one that is there keeps the
        keyboard and what it says."""
        if list(names) != list(self.asked) or any(self.asked[name].is_constant() != (name in constants) for name in names):
            for name in list(self.asked):
                for part in (self.asked.pop(name), self._labels.pop(name)):
                    self._asked_box.removeWidget(part)
                    part.hide()
                    part.deleteLater()
            for at, name in enumerate(names):
                unit = self._units.setdefault(name, model_draft.FIRST_INPUT_UNIT)
                row = _Asked(name, f"drive {self._at + 1}", unit, name in constants)
                label = _wrapped(f"{name} is", "quiet")
                label.setFixedWidth(self._label_w)
                label.setMinimumHeight(design.scaled(design.SIZE["field_h"]))
                self._asked_box.addWidget(label, at, 0)
                self._asked_box.addWidget(row, at, 1)
                self.asked[name], self._labels[name] = row, label
                row.unit.changed.connect(lambda name=name: self._unit_given(name))
                row.kind.currentIndexChanged.connect(lambda _index, name=name: self._kind_given(name))
        self._dress()

    def give_unit(self, name: str, unit: str) -> None:
        """The unit of ``name``, one of ``asked``, as it was given elsewhere."""
        if name in self.asked:
            self.asked[name].unit.show_unit(unit)

    def _unit_given(self, name: str) -> None:
        self._units[name] = self.asked[name].unit.unit()
        self.changed.emit()

    def _kind_given(self, name: str) -> None:
        self.asked[name].dress()
        self.constant_asked.emit(name, self.asked[name].is_constant())

    def value(self) -> dict:
        held, way = {"name": self.name.text()}, self.divided.currentText()
        if way != OWN_SCALE:
            held.update(unit=self.unit.unit(), scale=self.scale.text())
        if way == WORKED_OUT:
            # What the expression reads is known once it was read; until then, every unit that was given.
            read = [name for name, row in self.asked.items() if not row.is_constant()] if self.asked else self._units
            held["derived"] = {"expr": self.expression.text(), "inputs": {name: self._units[name] for name in read}}
        return held

    def show_value(self, held: dict) -> None:
        self.name.setText(held["name"])
        derived = held.get("derived")
        self.divided.setCurrentIndex(self.divided.findText(
            WORKED_OUT if derived else NAMED_SCALE if "scale" in held else OWN_SCALE))
        self.unit.show_unit(held.get("unit", DRIVE_UNITS[0]))
        self.scale.setText(held.get("scale", FIRST_DRIVE_SCALE))
        self._units = dict(derived["inputs"]) if derived else {}
        self.expression.setText(derived["expr"] if derived else "")

    def say_note(self, words: str) -> None:
        """What is worth knowing of the drive as it stands; "" for nothing."""
        self.note.setText(_may_wrap(words))
        self.note.setVisible(bool(words))

    def is_typed(self) -> bool:
        return bool(self.name.text().strip() or self.expression.text().strip())

    def _fields(self) -> list:
        return [self.name, self.scale, self.expression]

    def stops(self) -> list:
        return [self.name, self.unit, self.remove, self.divided, self.scale, self.expression,
                *(part for row in self.asked.values() for part in (row.kind, row.unit))]


class ConstantRow(_Row):
    """A constant typed by hand: its value and its unit. It has no button that takes it away: it goes with the last
    expression that reads it."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.value = _number(f"Value of the constant {name}", design.SIZE["number_w"])
        self.unit = UnitChoice(CONSTANT_UNITS, f"Unit of the constant {name}")
        for at, part in enumerate((_wrapped(name, "strong"), self.value, _label("in"), self.unit)):
            self.grid.addWidget(part, 0, at)
        self.grid.addWidget(self.line, 1, 0, 1, 4)
        self.grid.setColumnStretch(0, 1)
        self.value.textChanged.connect(self.changed)
        self.unit.changed.connect(self.changed)

    def held(self) -> dict:
        return {"value": self.value.value_or_none(), "unit": self.unit.unit()}

    def show_value(self, held: dict) -> None:
        _show_number(self.value, held["value"])
        self.unit.show_unit(held["unit"])

    def _fields(self) -> list:
        return [self.value]

    def stops(self) -> list:
        return [self.value, self.unit]


class NumberRow:
    """The widgets of one row of a ``NumberTable``: the name over ``about``, the usual value, the two limits, how the
    training reads it where the table asks that, and ``line``, what is wrong with it. What is typed into its numbers is
    kept apart from what the page shows there (``take_typed``)."""

    def __init__(self, name: str, *, read_as: bool, changed) -> None:
        self.name = _wrapped(name, "strong")
        self.about = _label("", "small")
        self.about.setWordWrap(True)
        self.about.setVisible(False)
        self.names = QWidget()
        lines = QVBoxLayout(self.names)
        flat(lines)
        lines.setSpacing(0)
        for part in (self.name, self.about):
            lines.addWidget(part)
        self.value = _number(f"Usual value of {name}")
        self.lo, self.hi = _number(f"Lower limit of {name}"), _number(f"Upper limit of {name}")
        self.to = _label("to")
        self.read_as = None
        if read_as:
            self.read_as = Choice()
            for word, words in READ_AS.items():
                self.read_as.addItem(words, word)
            self.read_as.setAccessibleName(f"How the training reads {name}")
            self.read_as.currentIndexChanged.connect(lambda _index: changed())
        self.line = _Line()
        self._typed, self._showing = set(), False

        def text_changed(key: str) -> None:
            if not self._showing:
                self._typed.add(key)
            changed()

        for key, field in (("value", self.value), ("lo", self.lo), ("hi", self.hi)):
            field.textChanged.connect(lambda _text, key=key: text_changed(key))

    def take_typed(self) -> set:
        """Which of its numbers, "value", "lo" and "hi", a person typed since this was asked last."""
        typed, self._typed = self._typed, set()
        return typed

    def cells(self) -> list:
        """The widgets of the row's one line, column by column."""
        return [self.names, self.value, self.lo, self.to, self.hi, *([self.read_as] if self.read_as is not None else [])]

    def held(self) -> dict:
        """The numbers as the row shows them, None for a blank, with how the training reads them where that is asked."""
        numbers = {key: field.value_or_none() for key, field in (("value", self.value), ("lo", self.lo), ("hi", self.hi))}
        return numbers if self.read_as is None else {**numbers, "box": self.read_as.currentData()}

    def show(self, held: dict) -> None:
        self._showing = True
        try:
            for key, field in (("value", self.value), ("lo", self.lo), ("hi", self.hi)):
                _show_number(field, held[key])
        finally:
            self._showing = False
        if self.read_as is not None:
            self.read_as.setCurrentIndex(self.read_as.findData(held["box"]))

    def say_about(self, words: str) -> None:
        self.about.setText(words)
        self.about.setVisible(bool(words))

    def say(self, sentence: str = "", *fields) -> None:
        """Say ``sentence`` under the row and outline ``fields``; no sentence takes both back."""
        for field in (self.value, self.lo, self.hi):
            outline(field, sentence if field in fields else "")
        self.line.say("err" if sentence else "", sentence)
        self.line.setVisible(self.line.says())

    def open_for(self, *, value: bool, limits: bool) -> None:
        """Whether a person can change the usual value, and how the training reads it, and the two limits."""
        for part, on in ((self.value, value), (self.read_as, value), (self.lo, limits), (self.hi, limits)):
            if part is not None:
                part.setEnabled(on)

    def stops(self) -> list:
        return [part for part in (self.value, self.lo, self.hi, self.read_as) if part is not None]


class NumberTable(QWidget):
    """Names, each with a usual value and a range, their numbers under one another. ``rows`` holds a ``NumberRow`` for
    each name shown, in order; a name that stays keeps its row, and with it the keyboard."""

    changed = Signal()

    def __init__(self, titles, *, read_as: bool = False) -> None:
        super().__init__()
        self._read_as = read_as
        self.rows: dict = {}
        self._grid = QGridLayout(self)
        flat(self._grid)
        self._grid.setHorizontalSpacing(column_gap())
        self._grid.setVerticalSpacing(design.scaled(design.GAP["field_message"]))
        self._grid.setColumnStretch(0, 1)
        self._grid.setColumnMinimumWidth(0, design.scaled(FOUND_W))
        # A title stands over its column; the third over the two limits and the word between them.
        for at, words in zip((0, 1, 2, 5), titles):
            self._grid.addWidget(table_title(words), 0, at, 1, 3 if at == 2 else 1)
        self._columns = 6 if read_as else 5
        self._grid.addWidget(Ruled(bottom=design.SIZE["hair"]), 1, 0, 1, self._columns)

    def show_names(self, names) -> None:
        """A row for each of ``names``, in their order; the rows of the others go."""
        if list(names) == list(self.rows):
            return
        for name, row in list(self.rows.items()):
            for part in (*row.cells(), row.line):
                self._grid.removeWidget(part)
                if name not in names:
                    part.hide()
                    part.deleteLater()
        self.rows = {name: self.rows.get(name) or NumberRow(name, read_as=self._read_as, changed=self.changed.emit)
                     for name in names}
        for at, row in enumerate(self.rows.values()):
            for column, part in enumerate(row.cells()):
                self._grid.addWidget(part, 2 * at + 2, column)
            self._grid.addWidget(row.line, 2 * at + 3, 0, 1, self._columns)

    def stops(self) -> list:
        return [stop for row in self.rows.values() for stop in row.stops()]


def table_title(words: str) -> QLabel:
    """A column's title: small and strong."""
    label = QLabel(words)
    label.setTextFormat(Qt.PlainText)
    label.setFont(fonts.inter("small", 600))
    return label
