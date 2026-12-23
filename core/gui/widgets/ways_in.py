"""The two ways to give PRISM a model, as Home and the first step of Parameter inference offer them while it holds none:
buttons under one another, each with a sentence beside it."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGridLayout, QPushButton, QWidget

from .. import design, style
from .page import Sentence

#: The two ways, in their order: the button's words, the sentence beside it, and what a press asks the window for.
WAYS_IN = (
    ("Type a model", "Its equations, its parameters and the range of each. PRISM checks them as you type.",
     "type_a_model"),
    ("Import a model…", "A model folder from another computer or an earlier PRISM, with its experiments.",
     "import_a_model"),
)
_BUTTON_W = 250                  # the least width of their buttons


class Ways(QWidget):
    """Buttons under one another, each with a sentence beside it, the first the main one, and none narrower than ``least``
    logical pixels. ``buttons`` are they, in their order, and ``sentences`` what stands beside each."""

    def __init__(self, ways, least: int = 0) -> None:
        super().__init__()
        self.buttons, self.sentences = [], []
        self._words = [words for words, _sentence in ways]
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(design.scaled(design.SIZE["table_col_gap"]))
        grid.setVerticalSpacing(design.scaled(design.SIZE["row_gap"]))
        grid.setColumnMinimumWidth(0, design.scaled(least))
        grid.setColumnStretch(1, 1)
        for row, (words, sentence) in enumerate(ways):
            button = QPushButton(style.access_key(words) if row == 0 else words)
            if row == 0:
                style.set_class(button, cls="primary")
            beside = Sentence(sentence)
            grid.addWidget(button, row, 0)
            grid.addWidget(beside, row, 1, Qt.AlignVCenter)
            self.buttons.append(button)
            self.sentences.append(beside)

    def show_way(self, at: int, on: bool) -> None:
        """The way ``at``, its button and its sentence, shown or left out with the room it takes; and the first way of
        those shown the main one."""
        self.buttons[at].setVisible(on)
        self.sentences[at].setVisible(on)
        first = next((button for button in self.buttons if not button.isHidden()), None)
        for button, words in zip(self.buttons, self._words):
            style.set_class(button, cls="primary" if button is first else None)
            button.setText(style.access_key(words) if button is first else words)


class WaysIn(Ways):
    """The two ways themselves (``WAYS_IN``); ``asked`` says which was pressed, by what it asks the window for."""

    asked = Signal(str)

    def __init__(self) -> None:
        super().__init__([(words, sentence) for words, sentence, _asks in WAYS_IN], _BUTTON_W)
        for button, (_words, _sentence, asks) in zip(self.buttons, WAYS_IN):
            button.clicked.connect(lambda _checked=False, asks=asks: self.asked.emit(asks))
