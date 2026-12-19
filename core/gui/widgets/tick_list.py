"""A row of a form that holds several things to choose among, each a tick box: the designs a report reads, the points a
map is read at, the variables recorded. The boxes stand one under another, so that however many there are the row stands
inside the window's least width. What is ticked is kept by what each box stands for, so that a list offered again with
one more keeps what a person ticked.
"""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QVBoxLayout, QWidget

from .. import design
from ..step_facts import variables_words


class TickList(QWidget):
    """A tick box for each thing offered (``offer``), kept in ``boxes`` by its key. ``value_or_none`` is the keys of those
    ticked, in the order offered; ``changed`` says a tick was made or taken off, or that other things are offered, and
    ``joined`` that the boxes themselves came or went, whose places in the Tab key's order the page then sets."""

    changed = Signal()
    joined = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._column = QVBoxLayout(self)
        self._column.setContentsMargins(0, 0, 0, 0)
        self._column.setSpacing(design.scaled(design.GAP["field_message"]))
        self._items: tuple = ()
        self.boxes: dict = {}

    def offer(self, items, *, fresh=None, again: bool = False) -> tuple:
        """Offer ``items``, each ``(its key, its words)``: one offered before stays as it was ticked, and one that was not
        is ticked when its key is in ``fresh`` (every one, for None); with ``again`` every one is ticked as if it were
        offered for the first time. Returns the words of those that were ticked and are offered no longer, for the
        page to say: none with ``again``, whose caller says what it put back."""
        items = tuple((key, str(words)) for key, words in items)
        was = {} if again else {key: box.isChecked() for key, box in self.boxes.items()}
        before, offered = (self._items, self.value_or_none()), {key for key, _words in items}
        gone = tuple(words for key, words in self._items if was.get(key) and key not in offered)
        if items != self._items:
            for box in self.boxes.values():
                self._column.removeWidget(box)
                box.hide()
                box.deleteLater()
            self.boxes = {}
            for key, words in items:
                box = QCheckBox(words, self)
                box.toggled.connect(self._toggled)
                self._column.addWidget(box)
                box.setVisible(True)             # a child made after its parent was shown starts hidden
                self.boxes[key] = box
            self._items = items
        for key, box in self.boxes.items():
            box.blockSignals(True)
            box.setChecked(was.get(key, fresh is None or key in fresh))
            box.blockSignals(False)
        if items != before[0]:
            self.joined.emit()
        if (self._items, self.value_or_none()) != before:
            self.changed.emit()
        return gone

    def _toggled(self, _on: bool) -> None:
        self.changed.emit()

    def every_ticked(self) -> bool:
        return all(box.isChecked() for box in self.boxes.values())

    def value_or_none(self) -> tuple:
        return tuple(key for key, box in self.boxes.items() if box.isChecked())

    def text(self) -> str:
        return variables_words([box.text() for box in self.boxes.values() if box.isChecked()])

    def stops(self) -> list:
        return list(self.boxes.values())
