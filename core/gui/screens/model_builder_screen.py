"""The page a model is typed on, reached from the list under Your own models.

The equations stand at the left, with the expressions they name and the drives that act on them; what PRISM found in them
at the right, each parameter and each scale with its usual value and the range a training searches; and under both, what
a save would do and what stands in its way. The model itself, half typed or wrong, is a ``model_draft.Draft``: the page
shows it, keeps it as the fields stand, and hands it to ``read_draft`` and ``save_draft``, which judge it. No rule about
models is written here.

How it is read as it is typed, what is said before a save and the save itself are those of every page something is typed on
(typed_page.py). While an equation does not read, the tables stay as they were.

A MODEL THAT WAS USED. One that a record in Records was made with opens closed, saying which: its files stay as they are,
or the record would tell of a model that is no longer there. "Save a copy…" opens every field under another name, and
"Add ranges…" the ranges alone, under a name of their own. A model whose file holds what no field here shows opens closed
and stays so: a save would drop it.

The page asks nothing as it is left: what is typed stays on it until another model is opened or a new one begun, which the
list of models asks about first.
"""
import copy
import logging
from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

from core import drives, registry
from core.artifacts import used
from core.Helpers import model_draft, model_store
from core.Helpers.model_import import listed
from core.Models import user_model
from core.refusals import Refusal

from .. import design, style
from ..run.view import WordsAndButtons
from ..widgets.ask import ask, ask_text
from ..widgets.choice import Choice
from ..widgets.form import _Line
from ..widgets.help_badge import HelpBadge
from ..widgets.message_row import MessageRow
from ..widgets.page import _may_wrap
from ..widgets.ruled import Ruled, SectionHead
from .model_rows import (FORCES, LENGTHS, NAME_W, TIMES, ConstantRow, DriveRow, ExpressionRow, NumberTable, StartField,
                         UnitChoice, VariableRow, column_gap, comma_in, flat, outline, table_title)
from .typed_page import NOTHING_CHANGED, Rows, TypedPage, note

log = logging.getLogger(__name__)

TITLE = "Your model"
SENTENCE = "Type the equations. PRISM finds the parameters in them and asks for a range for each."
EQUATIONS_NOTE = ("One row a variable. The first is what a recording measures, unless the experiment says otherwise. The "
                  "rate is how fast the variable changes. The noise is its strength D: each step of a simulation scales its "
                  "noise by the square root of 2D, and 0 is none.")
#: The functions an equation may name, as a person writes them.
FUNCTIONS = ("sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "exp", "log", "sqrt", "abs", "sign")
EQUATION_HELP = ("An equation holds the variables, the named expressions, the drives, numbers, pi, + - * / ^ ( ), and "
                 f"{', '.join(FUNCTIONS[:-1])} and {FUNCTIONS[-1]}. Any other name in it is a parameter. It has no units: "
                 "the scales give it a length and a time.")
EXPRESSIONS_NOTE = "Shorthands the equations use. Leave empty if you have none."
DRIVES_NOTE = "What acts on the model from outside, such as a force. Leave empty if you have none."
FOUND_TITLE = "Parameters found ({})"
FOUND_NOTE = ("A training searches the whole of each range. Read as: this changes how the training reads the parameter. "
              "Draws stay even across the range.")
NONE_FOUND = "None yet. Each name in the equations that is nothing else here becomes a parameter."
UNITS_NOTE = ("The scales are in these, and a temperature is in K. A drive has a unit of its own. A change here leaves the "
              "numbers as you typed them.")
RANGES_NOTE = ("The ranges are saved under this name as a bounds file, the usual values as a cell of the same name. The "
               "Prior step lists them under it.")
RANGES_ALONE_NOTE = "The ranges are saved under this name as a bounds file. The Prior step lists them under it."
NO_NAME_YET = "a model with no name yet"
SCALE_WORDS = {"x_scale": "one unit of length, in {}", "t_scale": "one unit of time, in {}"}
NOT_IN_FILE = "; not in this file"

COPY_WORDS, ADD_RANGES_WORDS = "Save a copy…", "Add ranges…"
COPY_TITLE, COPY_SENTENCE = "Save a copy", ("The copy opens here with every field open. {} stays as it is, and nothing is "
                                            "written until you save.")
RANGES_TITLE, RANGES_SENTENCE = "Add ranges", ("The ranges open here, to be changed and saved under a name of their own. "
                                               "Nothing else of {} changes.")
RANGES_OPEN = "Only its ranges are open here, to be saved as new ones."
#: What the numbers of a scale's row are called, by the part of it each is.
NUMBER_NAMES = {"value": "usual value", "lo": "lower limit", "hi": "upper limit"}

#: A blank row of each kind, as the page begins with one.
_NO_VARIABLE = {"name": "", "drift": "", "D": "0", "init": 0.0}
_NO_EXPRESSION = {"name": "", "expr": ""}
#: The widest name a model can have: a question that says why a name is taken keeps the room for it.
_WIDEST_NAME = "M" * 24


def _titles(first: str, second: str, help_text: str = "") -> QWidget:
    """The titles over a table whose first column holds names, over a light rule."""
    held = Ruled(bottom=design.SIZE["hair"], gap_bottom=design.scaled(design.GAP["field_message"]))
    line = QHBoxLayout()
    flat(line)
    line.setSpacing(column_gap())
    name = table_title(first)
    name.setFixedWidth(design.scaled(NAME_W))
    line.addWidget(name)
    line.addWidget(table_title(second))
    if help_text:
        line.addWidget(HelpBadge(help_text))
    line.addStretch(1)
    held.box.addLayout(line)
    whole = QWidget()                                        # room between the light rule and the first row
    lines = QVBoxLayout(whole)
    flat(lines)
    lines.setSpacing(0)
    lines.addWidget(held)
    lines.addSpacing(design.scaled(design.GAP["side_block"]))
    return whole


class ModelBuilderScreen(TypedPage):
    """The page. ``on_saved(name)`` is called after a save, once the model is registered; ``on_back()`` when the list of
    models is asked for."""

    SAVE_WORDS, BACK_WORDS = "Save model", "Back to your models"
    CLOSED_TITLE = "About this model"
    BUSY_TEXT = "Wait for the running task to finish before saving a model."
    NOT_SAVED = "Model not saved"
    NOT_READ = "PRISM could not read the model as it stands here. What went wrong is in the window's log file."

    def __init__(self, on_saved=None, on_back=None, parent=None) -> None:
        super().__init__(on_back, parent)
        self._on_saved = on_saved
        self._draft = model_draft.Draft()
        self._mode = "open"                                  # or "closed", or "ranges" while those alone are open
        self._units_held = ""
        self._limits_typed = False                           # a limit was typed since the ranges were shown
        self._constants_left: dict = {}                      # a constant made a scale: what it held, if it comes back
        self._lay_out(TITLE, SENTENCE, self._left(), self._right(), self._used())

        for table in (self._variables, self._expressions, self._drives, self.parameters, self.scales):
            table.changed.connect(self._typed)
        for table in (self._variables, self._expressions, self._drives):
            table.joined.connect(self._chain)
        for field in (self.name_edit, self.ranges_edit):
            field.textChanged.connect(self._typed)
        for box in self.unit_boxes:
            box.changed.connect(self._typed)
        self.reset()

    # ── the parts ──
    def _left(self) -> QWidget:
        """The names and the units, then the equations, the named expressions and the drives."""
        held = QWidget()
        lines = QVBoxLayout(held)
        flat(lines)
        lines.setSpacing(design.scaled(design.GAP["block"]))
        form = QGridLayout()
        form.setHorizontalSpacing(design.scaled(design.SIZE["row_gap"]))
        form.setVerticalSpacing(design.scaled(design.GAP["field_message"]))
        form.setColumnStretch(1, 1)
        self.name_edit, self.ranges_edit = QLineEdit(), QLineEdit()
        self.name_edit.setAccessibleName("Name of the model")
        self.ranges_edit.setAccessibleName("Name of the ranges")
        self.name_line, self.units_line, self.ranges_line = _Line(), _Line(), _Line()
        self.ranges_box = Choice(most=300)
        self.ranges_box.setAccessibleName("Ranges shown")
        self.ranges_box.activated.connect(self._other_ranges)
        self.unit_boxes, units, across = [], QWidget(), QHBoxLayout()
        units.setLayout(across)
        flat(across)
        across.setSpacing(design.scaled(design.SIZE["row_gap"]))
        for kind, words in (("Length", LENGTHS), ("Time", TIMES), ("Force", FORCES)):
            column, box = QVBoxLayout(), UnitChoice(words, f"Unit of {kind.lower()}")
            column.setSpacing(design.scaled(design.GAP["head_lead"]))
            column.addWidget(style.set_class(QLabel(kind), cls="small"))
            column.addWidget(box)
            across.addLayout(column)
            self.unit_boxes.append(box)
        across.addStretch(1)
        self._units_note, self._ranges_note = note(UNITS_NOTE), note(RANGES_NOTE)
        self._shown_label = QLabel("Ranges shown")
        rows = ((QLabel("Name"), self.name_edit), (None, self.name_line), (QLabel("Units"), units),
                (None, self._units_note), (None, self.units_line), (self._shown_label, self.ranges_box),
                (QLabel("Name of the ranges"), self.ranges_edit), (None, self._ranges_note), (None, self.ranges_line))
        for at, (label, field) in enumerate(rows):
            if label is not None:
                label.setMinimumHeight(design.scaled(design.SIZE["field_h"]))
                form.addWidget(label, at, 0, Qt.AlignBottom if field is units else Qt.AlignTop)
            if field is self.ranges_box:
                form.addWidget(field, at, 1, Qt.AlignLeft)
            else:
                form.addWidget(field, at, 1)
        lines.addLayout(form)
        self._variables = Rows("Equations", "Add a variable", EQUATIONS_NOTE, VariableRow, _NO_VARIABLE,
                               _titles("Variable", "Its equation", EQUATION_HELP))
        self._expressions = Rows("Named expressions", "Add an expression", EXPRESSIONS_NOTE, ExpressionRow,
                                 _NO_EXPRESSION, _titles("Name", "Stands for"))
        self._drives = Rows("Drives", "Add a drive", DRIVES_NOTE, self._drive_row, None)
        self.add_variable, self.add_expression, self.add_drive = (
            table.add_button for table in (self._variables, self._expressions, self._drives))
        for table in (self._variables, self._expressions, self._drives):
            lines.addWidget(table)
        lines.addStretch(1)
        return held

    def _drive_row(self) -> DriveRow:
        row = DriveRow()
        row.unit.show_unit(self._draft.units[2] or self._draft.units[0])
        row.constant_asked.connect(self._constant_asked)
        return row

    def _right(self) -> QWidget:
        """What was found: the parameters, the scales, and the constants typed by hand."""
        held = QWidget()
        lines = QVBoxLayout(held)
        flat(lines)
        lines.setSpacing(design.scaled(design.GAP["field_message"]))
        gap = design.scaled(design.GAP["block"])
        self.found_head = SectionHead(FOUND_TITLE.format(0))
        self.parameters = NumberTable(("Parameter", "Usual value", "Range searched", "Read as"), read_as=True)
        self.scales = NumberTable(("Scale", "Usual value", "Range searched"))
        self._none_found = note(NONE_FOUND)
        self._found, self._found_scales = self._under(self.parameters), QWidget()
        lines.addWidget(self.found_head)
        lines.addWidget(note(FOUND_NOTE))
        lines.addWidget(self._none_found)
        lines.addWidget(self._found)
        scales = QVBoxLayout(self._found_scales)
        flat(scales)
        scales.setSpacing(design.scaled(design.GAP["field_message"]))
        scales.addSpacing(gap)
        scales.addWidget(SectionHead("Scales"))
        scales.addWidget(self._under(self.scales))
        lines.addWidget(self._found_scales)
        self.constants_box, self.constants = QWidget(), {}
        self._constants = QVBoxLayout(self.constants_box)
        flat(self._constants)
        self._constants.setSpacing(design.scaled(design.GAP["field_message"]))
        self._constants.addSpacing(gap)
        self._constants.addWidget(SectionHead("Constants"))
        lines.addWidget(self.constants_box)
        lines.addStretch(1)
        # The room a parameter's row needs is kept from the start: the equations beside it would move under the typing as
        # the first parameter is found.
        self.parameters.show_names(("x",))
        held.setMinimumWidth(self.parameters.minimumSizeHint().width())
        self.parameters.show_names(())
        return held

    @staticmethod
    def _under(table: QWidget) -> Ruled:
        """``table`` over a rule."""
        held = Ruled(bottom=design.SIZE["rule"], gap_bottom=design.scaled(design.GAP["side_block"]))
        held.box.addWidget(table)
        return held

    def _used(self) -> QWidget:
        """Why a model opened closed, with what can be done with it."""
        self.used_line = MessageRow("lock", "")
        self.copy_button, self.ranges_button = QPushButton(COPY_WORDS), QPushButton(ADD_RANGES_WORDS)
        self.copy_button.clicked.connect(self._copy_pressed)
        self.ranges_button.clicked.connect(self._ranges_pressed)
        self.used_box = WordsAndButtons(self.used_line, [self.copy_button, self.ranges_button])
        return self.used_box

    # ── what stands on the page ──
    @property
    def variables(self) -> list:
        """The rows of the variables, in order; so for the named expressions and the drives."""
        return self._variables.rows

    @property
    def expressions(self) -> list:
        return self._expressions.rows

    @property
    def drives(self) -> list:
        return self._drives.rows

    def is_closed(self) -> bool:
        return self._mode == "closed"

    def first_focus(self) -> QWidget:
        """Where the keyboard starts: the model's name; on a page that opened closed, the first thing that can be done."""
        return next((part for part in (self.name_edit, self.copy_button) if part.isEnabled() and not part.isHidden()),
                    self.back_button)

    # ── opening ──
    @staticmethod
    def _new() -> model_draft.Draft:
        return model_draft.begun(model_draft.Draft(variables=[dict(_NO_VARIABLE)]))

    def unsaved(self) -> str:
        """The model on the page, as a question names it, where something was typed since it was opened, saved or begun; ""
        where nothing was."""
        if not self._has_changed(self._draft):
            return ""
        return self._draft.name.strip().upper() or NO_NAME_YET

    _has_changed = staticmethod(model_draft.has_changed)

    def reset(self) -> None:
        """A new model: every field as the page begins, with nothing left of the last."""
        self._open(self._new())

    def load_existing(self, name: str) -> None:
        """The model ``name``, read from its files; one that was used, or that holds what the page cannot show, closed. An
        error reading it goes to the caller, and the page keeps what it held."""
        self._open(model_draft.open_draft(name))

    def _open(self, draft: model_draft.Draft) -> None:
        self._mode = "closed" if draft.used or draft.not_shown else "open"
        self._constants_left = {}
        self._show(draft)
        self.scroller.verticalScrollBar().setValue(0)
        self.read_now()

    def _show(self, draft: model_draft.Draft) -> None:
        """``draft`` in the fields. What is found in its equations follows with its reading."""
        self._draft, self._showing, self._limits_typed = draft, True, False
        try:
            self.name_edit.setText(draft.name)
            for box, unit in zip(self.unit_boxes, draft.units):
                box.show_unit(unit)
            held = model_draft.ranges_of(draft.original) if draft.original else []
            self.ranges_box.clear()
            self.ranges_box.addItems(held)
            self.ranges_box.setCurrentIndex(held.index(draft.opened.ranges) if held else -1)
            for part in (self._shown_label, self.ranges_box):
                part.setVisible(len(held) > 1)
            self.ranges_edit.setText(draft.ranges)
            self._variables.show_rows(draft.variables)
            self._expressions.show_rows(draft.intermediates)
            self._drives.show_rows(draft.entry_points)
            for table in (self.parameters, self.scales):
                table.show_names(())
            self._show_constants(())
            self._say_foot("", "")
        finally:
            self._showing = False

    def _show_constants(self, names) -> None:
        """A row for each constant typed by hand that an expression reads; one that stays keeps the keyboard."""
        for name in [name for name in self.constants if name not in names]:
            row = self.constants.pop(name)
            self._constants.removeWidget(row)
            row.hide()
            row.deleteLater()
        for name in names:
            if name not in self.constants:
                row = self.constants[name] = ConstantRow(name)
                row.show_value(self._draft.constants[name])
                row.changed.connect(self._typed)
                self._constants.addWidget(row)
        self.constants_box.setVisible(bool(self.constants))

    # ── reading as typed ──
    def _gather(self) -> None:
        """The draft as the fields stand. A parameter or a scale that has no row keeps the numbers it had."""
        draft = self._draft
        draft.name, draft.ranges = self.name_edit.text(), self.ranges_edit.text()
        draft.units = tuple(box.unit() for box in self.unit_boxes)
        draft.variables, draft.intermediates, draft.entry_points = (
            table.values() for table in (self._variables, self._expressions, self._drives))
        for name, row in self.constants.items():
            if name in draft.constants:
                draft.constants[name] = row.held()
        for part, table in (("params", self.parameters), ("scales", self.scales)):
            for name, row in table.rows.items():
                self._gather_numbers(part, name, row)

    def _gather_numbers(self, part: str, name: str, row) -> None:
        held, new, typed = getattr(self._draft, part)[name], row.held(), row.take_typed()
        self._limits_typed |= bool(typed - {"value"})
        held.update(new)
        if typed:
            model_draft.note_typed(self._draft, part, name, *typed)
            if any(new[key] != held[key] for key in ("lo", "hi")):
                self._showing = True
                try:
                    row.show(held)
                finally:
                    self._showing = False

    def _read(self, draft):
        return model_draft.read_draft(draft)

    def _shows(self, found) -> None:
        # The reading gives a proposal for each number nobody gave; everything else in it is the draft as it stands.
        self._draft, self._units_held = copy.deepcopy(found.filled), found.units_held
        draft, self._showing = self._draft, True
        try:
            for row, names in zip(self.drives, found.asked):
                row.ask_about(names, draft.constants)
            self._show_constants(found.constants)
            if found.reads:
                for part, table, names in (("params", self.parameters, found.parameters),
                                           ("scales", self.scales, found.scales)):
                    table.show_names(names)
                    for name, row in table.rows.items():
                        row.show(getattr(draft, part)[name])
                for name, row in self.scales.rows.items():
                    row.say_about(self._about_scale(name, found.scale_units[name]))
            for at, row in enumerate(self.drives):
                row.say_note(self._about_drive(draft.entry_points[at], found.asked[at]))
        finally:
            self._showing = False
        # An entry an expression gained since is in the row and not in the draft it was read from.
        draft.entry_points = self._drives.values()
        shown = len(self.parameters.rows)
        self.found_head.set_text(FOUND_TITLE.format(shown))
        self._none_found.setVisible(not shown)
        self._found.setVisible(bool(shown))
        self._found_scales.setVisible(bool(self.scales.rows))
        self._say((*self._not_numbers(found.lines), *found.lines))
        self._dress()

    def _about_scale(self, name: str, unit: str) -> str:
        """What the scale ``name`` is, in ``unit``; and that the ranges shown do not give it, while its limits are blank."""
        draft = self._draft
        divides = [str(entry["name"]).strip() for entry in draft.entry_points if entry.get("scale", "").strip() == name]
        said = (SCALE_WORDS[name].format(unit) if name in SCALE_WORDS else
                f"what {listed(divides)} is divided by, in {unit}" if divides else
                f"a temperature, in {unit}" if unit == model_draft.FIRST_INPUT_UNIT else f"in {unit}")
        blank = all(draft.scales[name][key] is None for key in ("lo", "hi"))
        return said + (NOT_IN_FILE if blank and draft.opened and name not in draft.opened.names else "")

    def _about_drive(self, entry: dict, asked) -> str:
        """What is worth knowing of a drive as it stands: the unit it is given in on the model's own scale, the constants
        of its expression that are known, and which of its names are scales."""
        name = str(entry["name"]).strip() or "The drive"
        if "scale" not in entry:
            return f"{name} is then given in {drives.given_in(entry)}."
        if "derived" not in entry:
            return ""
        if self._draft.opened and entry["scale"] in self._draft.opened.itself:
            return f"The ranges shown give {entry['scale']} itself, in place of what it is worked out from."
        read = user_model.identifiers(entry["derived"]["expr"])
        said = [f"{one} is Boltzmann's constant, already known." for one in model_draft.KNOWN_CONSTANTS
                if one in read and one not in asked]
        scales = [one for one in asked if one not in self._draft.constants]
        if scales:
            said.append(f"{listed(scales)} {'is' if len(scales) == 1 else 'are'} then under Scales, with a range.")
        return " ".join(said)

    def _constant_asked(self, name: str, constant: bool) -> None:
        """A name a drive's expression reads was made a constant, or a scale again, in the unit it had; what a constant
        held is there when it is one again."""
        if constant:
            unit = next((entry["derived"]["inputs"][name] for entry in self._draft.entry_points
                         if name in entry.get("derived", {}).get("inputs", {})), model_draft.FIRST_INPUT_UNIT)
            self._draft.constants[name] = self._constants_left.pop(name, None) or {"value": None, "unit": unit}
        elif name in self._draft.constants:
            held = self._constants_left[name] = self._draft.constants.pop(name)
            for row in self.drives:                          # the scale is in the unit the constant was in
                row.give_unit(name, held["unit"])
        self._typed()

    # ── what is said ──
    def _not_numbers(self, lines) -> list:
        """An error for each scale whose row holds a text that is no number and of which ``lines`` say nothing is wrong. The
        draft holds a blank for it, and a scale a model can do without would be left out, with what was typed."""
        said = {line.row for line in lines if line.kind == "err" and line.field == "scale"}
        found = ((name, part, getattr(row, part)) for name, row in self.scales.rows.items() if name not in said
                 for part in NUMBER_NAMES)
        return [model_draft.Line("err", f"The {NUMBER_NAMES[part]} of {name} is no number: {field.text().strip()}",
                                 field="scale", row=name, part=part)
                for name, part, field in found if field.text().strip() and field.value_or_none() is None]

    def _told_by_its_comma(self, line):
        """``line``, or, for an error about a number typed with a comma, that a point is wanted: the draft holds a blank for
        such a text, and a number that is there is not said to be missing."""
        row, field = self._place(line) if line.kind == "err" else (None, None)
        if not comma_in(field):
            return line
        boxes = field.shown() if isinstance(field, StartField) else (field,)
        typed = next(box.text().strip() for box in boxes if "," in box.text())
        part = line.part if line.field == "scale" else {"param_min": "lo", "param_max": "hi"}.get(line.field, "value")
        what = (f"start of {row.name.text().strip()}" if line.field == "init" else
                f"constant {line.row}" if line.field == "constant" else f"{NUMBER_NAMES[part]} of {line.row}")
        return replace(line, sentence=f"The {what} is typed as {typed}. {comma_in(field)}")

    def _mark(self, lines) -> None:
        """Each error of ``lines`` under the row it is about, and none anywhere else. A field that is only blank yet is
        left alone: what is missing is said before the save."""
        rows = [*self.variables, *self.expressions, *self.drives, *self.parameters.rows.values(),
                *self.scales.rows.values(), *self.constants.values()]
        said: dict = {}
        beside = {"model": "", "ranges": "", "units": ""}
        for line in lines:
            if line.kind != "err":
                continue
            if line.field in beside:
                beside[line.field] = beside[line.field] or line.sentence
            row, field = self._place(line)
            if row is not None and row not in said:
                said[row] = (line.sentence, field)
        if not self.name_edit.text().strip():
            beside["model"] = ""
        for row in rows:
            sentence, field = said.get(row, ("", None))
            row.say(comma_in(field) or sentence, field)          # a comma typed for a point is what is wrong, not a blank
        for name, under, field in (("model", self.name_line, self.name_edit), ("ranges", self.ranges_line, self.ranges_edit),
                                   ("units", self.units_line, None)):
            self._say_line(under, "err", beside[name])
            if field is not None:
                outline(field, beside[name])

    def _place(self, line) -> tuple:
        """The row an error is about and its field; None and None for one about no one row."""
        at = line.row
        if at is None:
            return None, None
        if line.field in ("equation", "init"):
            row = self.variables[at]
            return row, row.start if line.field == "init" else {"name": row.name, "noise": row.noise}.get(line.part, row.rate)
        if line.field == "expression":
            return self.expressions[at], self.expressions[at].text
        if line.field == "drive":
            return self.drives[at], None
        if line.field == "constant":
            row = self.constants.get(at)
            return row, None if row is None else row.value
        table = self.scales if line.field == "scale" else self.parameters
        row = table.rows.get(at)
        if row is None:
            return None, None
        return row, getattr(row, line.part if line.field == "scale" else line.field.replace("param_", "")
                            .replace("min", "lo").replace("max", "hi"))

    def _missing(self, line) -> "QWidget | None":
        """The field that is still blank, of an error about no one row; None for one that is about none."""
        at_first = {"model": self.name_edit, "ranges": self.ranges_edit, "units": self.unit_boxes[0]}
        if line.field in at_first:
            return at_first[line.field]
        if line.field == "equation":
            return next((field for row in self.variables for field in (row.name, row.rate) if not field.text().strip()),
                        None)
        if line.field == "expression":
            return next((field for row in self.expressions if row.is_typed() for field in (row.name, row.text)
                         if not field.text().strip()), None)
        if line.field == "drive":
            return next((row.name for row in self.drives if not row.name.text().strip()), None)
        return None

    def _dress(self) -> None:
        """What is open and what is closed, as the page stands: all of it, none of it, or the ranges alone."""
        everything, limits = self._mode == "open", self._mode != "closed"
        self.name_edit.setEnabled(everything)
        for box in self.unit_boxes:
            box.setEnabled(everything and not self._units_held)
        self.ranges_edit.setEnabled(limits)
        for table in (self._variables, self._expressions, self._drives):
            table.open_for(everything)
        for row in (*self.parameters.rows.values(), *self.scales.rows.values()):
            row.open_for(value=everything, limits=limits)
        for row in self.constants.values():
            row.setEnabled(everything)
        self.save_button.setEnabled(limits)
        if everything and self._units_held and not self.units_line.says():
            self._say_line(self.units_line, "lock", self._units_held)
        self._units_note.setVisible(everything and not self._units_held)
        self._ranges_note.setText(RANGES_ALONE_NOTE if self._mode == "ranges" else RANGES_NOTE)
        draft = self._draft
        self.used_box.setVisible(not everything)
        if everything:
            return
        if draft.not_shown:
            said = (f"The file of {draft.original} holds something in its {listed(draft.not_shown)} that this page has no "
                    f"field for. A save would drop it, so the model is only shown. Change it in the file, or leave the "
                    f"model as it is.")
        else:
            said = model_draft.used_sentence(draft) + ("" if self._mode == "closed" else f" {RANGES_OPEN}")
        self.used_line.set_sentence(_may_wrap(said))
        for button in (self.copy_button, self.ranges_button):
            button.setVisible(self._mode == "closed" and not draft.not_shown)
        self.used_box.fit()

    def _way(self) -> list:
        """Down the left column, down the right, then the foot."""
        return [self.copy_button, self.ranges_button, self.name_edit, *self.unit_boxes, self.ranges_box, self.ranges_edit,
                *(stop for table in (self._variables, self._expressions, self._drives, self.parameters, self.scales,
                                     *self.constants.values()) for stop in table.stops()),
                self.scroller, self.back_button, self.save_button]

    # ── a model that is there ──
    def _other_ranges(self, _at: int) -> None:
        """The ranges of another of the model's files in place of the ones shown; asked first where a limit was typed. Where
        they cannot be read, or are in other units than the page, that is said at the foot, and the page stays as it was."""
        name, before = self.ranges_box.currentText(), self._draft.opened.ranges
        if name == before:
            return
        typed = self._draft.ranges if self._draft.ranges != before else ""
        try:
            draft = model_draft.with_ranges(self._draft, name)
        except (OSError, ValueError) as error:               # a refusal is a ValueError too
            log.warning("The ranges %s could not be shown.", name, exc_info=error)
            why = model_draft.in_page_words(error.message) if isinstance(error, Refusal) else "Its files cannot be read."
            self.ranges_box.setCurrentIndex(self.ranges_box.findText(before))
            self._say_foot("err", f"The ranges {name} cannot be shown. {why}")
            return
        if self._limits_typed and not ask(self, f"Show the ranges {name}?", "The limits you typed here go.",
                                          "Keep mine", "Show them"):
            self.ranges_box.setCurrentIndex(self.ranges_box.findText(before))
            return
        draft.ranges = typed or draft.ranges
        self._show(draft)
        self.read_now()

    def _copy_pressed(self) -> None:
        """"Save a copy…": its name is asked for, and every field opens under it."""

        def trouble(name: str) -> "str | None":
            try:
                model_store.new_model_name(name)
            except Refusal as refused:
                return refused.message
            return None

        draft = self._draft
        name = ask_text(self, COPY_TITLE, COPY_SENTENCE.format(draft.original), "Its name", "Open the copy", check=trouble,
                        room=(trouble("-"), f"A model named {_WIDEST_NAME} is already there. Choose another name."))
        if name:
            self._go_on("open", self.name_edit, name.upper())

    def _ranges_pressed(self) -> None:
        """"Add ranges…": their name is asked for, and the ranges alone open under it."""
        draft = self._draft
        name = ask_text(self, RANGES_TITLE, RANGES_SENTENCE.format(draft.original), "Their name", "Open the ranges",
                        check=lambda name: model_draft.ranges_trouble(draft.original, name) or None,
                        room=(model_draft.ranges_trouble(draft.original, "/"),))
        if name:
            self._go_on("ranges", self.ranges_edit, name)

    def _go_on(self, mode: str, field: QLineEdit, name: str) -> None:
        """Open what ``mode`` opens, ``field`` holding ``name``, the keyboard at the first thing that can be changed."""
        self._mode = mode
        field.setText(name)
        self.read_now()
        first = self.name_edit if mode == "open" else next(
            (row.lo for row in (*self.parameters.rows.values(), *self.scales.rows.values())), self.ranges_edit)
        first.setFocus(Qt.TabFocusReason)

    # ── the save ──
    def _use_read_again(self) -> None:
        if self._draft.original:
            self._draft.used = used.records_of_model(self._draft.original)

    def _write(self, draft) -> str:
        name, self._wrote = model_draft.saved(draft)
        return name

    def _first_of(self, row, line) -> "QWidget | None":
        return row.name if row is not None else self._missing(line)

    def _go_on_with(self, draft: model_draft.Draft, name: str) -> None:
        """The model just saved, as its files hold it now: a second save changes it. What they hold no place for stays as it
        was typed; the page stays where it was."""
        registry.load_user_models()
        added = self._mode == "ranges"
        fresh, at = model_draft.go_on_with(draft, name), self.scroller.verticalScrollBar().value()
        self._open(fresh)
        self.scroller.verticalScrollBar().setValue(at)
        if not self._wrote:
            self._say_foot("fine", NOTHING_CHANGED)
            return
        listed_now = " It is in every list of models now." if self.parameters.rows else ""   # step 1 lists none without
        self._say_foot("fine", f"Saved the ranges {fresh.ranges} of {name}." if added else f"Saved {name}.{listed_now}")
        if self._on_saved:
            self._on_saved(name)
