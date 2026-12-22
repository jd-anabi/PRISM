"""A small circular "?" help badge shown next to a configurable option's name.

Hover shows the description as a tooltip; clicking pins it at the cursor (so a click/touch user, or
anyone who wants to read it without holding the mouse still, gets it too). Styling lives in the global
Fluent stylesheet (design.build_qss) keyed on objectName ``helpBadge``, so it recolours with the theme.
"""
from PySide6.QtCore import Qt
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QHBoxLayout, QToolButton, QToolTip, QWidget
from ..design import scaled

from core.gui import icons


class HelpBadge(QToolButton):
    """A 16 px circled '?' whose tooltip (and click popup) is ``text``."""

    def __init__(self, text: str, parent=None):
        super().__init__(parent)
        self._text = text
        self.setObjectName("helpBadge")         # -> QToolButton#helpBadge in the global Fluent QSS
        icons.apply_icon(self, "help")          # bundled icon font (falls back to "?")
        self.setToolTip(text)
        # Scaled, not a hard 16: at a larger OS text size the glyph used to clip inside a box that
        # never grew with it.
        self.setFixedSize(scaled(16), scaled(16))
        self.setCursor(Qt.WhatsThisCursor)
        self.setFocusPolicy(Qt.NoFocus)         # a help hint must never steal tab focus from the form
        self.clicked.connect(self._pin)

    def _pin(self):
        QToolTip.showText(QCursor.pos(), self._text, self)


def with_badge(widget, help_text: str) -> QWidget:
    """A widget that carries its own label (e.g. a checkbox) followed by a trailing HelpBadge, for use
    as a single spanning ``form.addRow(with_badge(cb, "…"))`` row."""
    holder = QWidget()
    layout = QHBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    layout.addWidget(widget)
    layout.addWidget(HelpBadge(help_text))
    layout.addStretch(1)
    return holder
