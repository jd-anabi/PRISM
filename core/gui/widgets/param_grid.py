"""An editable grid for entering parameter BOUNDS by hand instead of picking a file.

The grid is LOADED FROM a parsed file first and then edited: the parameter NAMES and their ORDER are
not the user's to invent -- they are fixed by the model, and the order is load-bearing (simulators bind
parameter columns positionally via ``torch.unbind``, and build_prior asserts the ND order matches a user
model's compiled signature). So the grid only ever lets you change NUMBERS, never the schema, which
is what makes hand-entry safe.

Validation is explicit because ``FloatField.value()`` silently returns 0.0 on unparseable text -- a blank
"min" box would otherwise become a real bound of 0. ``problems()`` returns human-readable strings and the
callers refuse to build anything while it is non-empty.
"""
import math
from collections import OrderedDict

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QFormLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget)

from .. import design, fonts
from .field_row import LabeledFieldRow
from .labeled_inputs import FloatField
from .forms import make_form

NOT_LOADED_TEXT = "No limits are loaded: choose a bounds file to start them from."
NOT_NUMBERS_TEXT = "The limits of {} must both be numbers."
CROSSED_TEXT = "The lower limit of {}, {:g}, must be less than its upper limit, {:g}."
#: A limit typed that the field itself refuses, a comma for a point: its words, then the field's own.
FIELD_SAYS_TEXT = "The {} limit of {} reads {}. {}"


def limit_problems(limits) -> list:
    """What is wrong with ``limits``, each ``(name, lower, upper)`` in their order, a limit None where it reads as no
    number: one sentence for each parameter whose limits are not two numbers, the lower below the upper. The one rule
    for the limits a bounds file gives and those typed by hand."""
    out = []
    for name, lo, hi in limits:
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (lo, hi)):
            out.append(NOT_NUMBERS_TEXT.format(name))
        elif not lo < hi:
            out.append(CROSSED_TEXT.format(name, lo, hi))
    return out


def two_limits(bounds) -> tuple:
    """A parameter's limits as a file gives them, as two values; (None, None) for limits it does not give as two."""
    return tuple(bounds) if isinstance(bounds, (tuple, list)) and len(bounds) == 2 else (None, None)


def _num(field) -> "float | None":
    """The field's value, or None when it does not parse (FloatField.value() would return 0.0).

    Thin alias for ``FloatField.value_or_none``, which is where the rule now lives so the model
    builder's parameter rows share it instead of re-deriving (or, as they did, omitting) it.
    """
    return field.value_or_none()


class _BoundsRow(LabeledFieldRow):
    """min / max for one parameter."""

    def __init__(self, lo: "float | None", hi: "float | None", parent=None):
        self.lo, self.hi = FloatField(lo), FloatField(hi)
        super().__init__((("min", self.lo), ("max", self.hi)), parent=parent)


class BoundsGrid(QWidget):
    """A (min, max) row per parameter, across the ND / Dimensional / Forcing sections.

    Produces exactly what ``file_manager.parse_bounds_file`` produces -- ``{name: (None, (lo, hi))}``
    per section, in the loaded order -- so downstream code cannot tell the difference.

    The grid stands at its full height, with no scroll area of its own: the page it stands in scrolls as a whole, so
    every field is reached by the page's own scroll, which keeps the room a field's ring needs round what it holds. Its
    fields stand as a rebuilt page's number fields stand: right aligned, their digits of equal width, the look's
    width."""

    changed = Signal()                             # a limit was typed or refused, or the rows were made again

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows = OrderedDict()                 # (section, name) -> _BoundsRow
        self._sections = OrderedDict()             # section -> [names] (preserves file order)
        inner = QWidget()
        self._form = make_form(inner)
        self._form.setContentsMargins(0, 0, 0, 0)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(inner)
        self._placeholder = QLabel("(load a bounds file to edit its values)")
        self._placeholder.setProperty("type", "caption")
        self._form.addRow(self._placeholder)

    def load(self, params: OrderedDict, rescale: OrderedDict, forcing: OrderedDict) -> None:
        """Populate from parsed bounds dicts. Rebuilds the whole grid, preserving section + name order. A parameter
        whose limits the file does not give as two values stands with its two fields blank."""
        while self._form.rowCount():
            self._form.removeRow(0)
        self._rows, self._sections = OrderedDict(), OrderedDict()
        for section, d, title in (("PARAM", params, "Non-dimensional"),
                                  ("RESCALE", rescale, "Dimensional"),
                                  ("FORCING", forcing, "Forcing")):
            if not d:
                continue
            header = QLabel(title)
            header.setProperty("type", "caption")
            self._form.addRow(header)
            self._sections[section] = list(d)
            for name, (_v, bounds) in d.items():
                row = _BoundsRow(*two_limits(bounds))
                self._rows[(section, name)] = row
                self._form.addRow(name, row)
                for field in (row.lo, row.hi):
                    field.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    field.setFont(fonts.inter("body", tabular=True))
                    field.setFixedWidth(design.scaled(design.SIZE["number_w"]))
                    field.textChanged.connect(self.changed)
                    field.error_changed.connect(self.changed)
        self.changed.emit()

    def is_loaded(self) -> bool:
        return bool(self._rows)

    def problems(self) -> list:
        """Each thing wrong with the limits typed, in a sentence, in the rows' order; none when they can be used."""
        if not self.is_loaded():
            return [NOT_LOADED_TEXT]
        out = []
        for (_section, name), row in self._rows.items():
            said = [FIELD_SAYS_TEXT.format(which, name, field.text().strip(), field.error())
                    for which, field in (("lower", row.lo), ("upper", row.hi)) if field.error()]
            out += said[:1] or limit_problems([(name, _num(row.lo), _num(row.hi))])
        return out

    def to_dicts(self) -> tuple:
        """(params, rescale, forcing) in parse_bounds_file's shape. Call only when problems() is empty."""
        out = {s: OrderedDict() for s in ("PARAM", "RESCALE", "FORCING")}
        for section, names in self._sections.items():
            for name in names:
                row = self._rows[(section, name)]
                out[section][name] = (None, (_num(row.lo), _num(row.hi)))
        return out["PARAM"], out["RESCALE"], out["FORCING"]
