"""What the window's suites share: the session a window holds, and the ways a test shows a window where no screen
shows it, brings it to the front, presses a key where a person's key goes, notes the focus given and watches for a
widget shown as a window of its own.

At its head this file imports the standard library and the window's session class, which loads neither the toolkit
nor torch; each toolkit name is imported inside the function that uses it, so that a suite that may not load the
toolkit or the engine at its head can import it, and the look's fresh-interpreter test reads every import in it.
Nothing here builds a window: the builders of tests/_fixtures.py do that, and a test hands the window in.
"""
import contextlib
import warnings
from pathlib import Path

from core.gui.session import SbiSession


def session(**held) -> SbiSession:
    """The window's own session class holding what is named, and nothing in any other field: its five fields are
    ``draft``, ``cfg``, ``inf_prior``, ``posterior`` and ``observation``, and a name it does not have is refused."""
    return SbiSession(**held)


def shown_off_screen(window, width=None, height=None):
    """Show ``window`` where no screen shows it, at a size when one is handed, and let its layouts settle."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    window.setAttribute(Qt.WA_DontShowOnScreen)
    if width is not None:
        window.resize(width, height)
    window.show()
    QApplication.processEvents()


@contextlib.contextmanager
def in_front(widget):
    """``widget`` as the window in front, as the screen makes a window when a person brings it there. Shown where
    no screen shows it, the window is brought there by telling the toolkit so, through a call the toolkit keeps
    though it marks it as old, whose warning is not let through; the focus the window gives is then delivered with
    its reason, as the screen delivers it. At the end no window is in front."""
    from PySide6.QtWidgets import QApplication

    def tell(front):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            QApplication.setActiveWindow(front)
    tell(widget)
    try:
        yield widget
    finally:
        tell(None)


def press(window, sequence):
    """Press the key ``sequence`` ("Ctrl+3", "Shift+F6") where a person's key goes: at the control that holds the
    keyboard in ``window``, or at the window itself when none does."""
    from PySide6.QtGui import QKeySequence
    from PySide6.QtTest import QTest
    combination = QKeySequence(sequence)[0]
    QTest.keyClick(window.focusWidget() or window, combination.key(), combination.keyboardModifiers())


def given(monkeypatch):
    """Every focus given from now on, each as the widget and the reason it was given for, in their order."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QWidget
    given, kept = [], QWidget.setFocus

    def set_focus(widget, *reason):
        given.append((widget, reason[0] if reason else Qt.OtherFocusReason))
        return kept(widget, *reason)

    monkeypatch.setattr(QWidget, "setFocus", set_focus)
    return given


@contextlib.contextmanager
def windows_of_their_own(monkeypatch):
    """Every widget made visible, shown or unhidden inside the block that is a window of its own as it is, but the
    window itself and the questions and message boxes the dialogs' guard records, in the list the block is handed: each
    as its class's name, its words when it has any, and whether it has no parent. A widget made with no parent and
    made visible is a window of its own, shown on the screen at once, a flash in the real program before its page
    takes it in. A widget shown in a state of its own -- normal, maximized, full screen or minimized -- is made visible
    inside the toolkit, where none of the three calls is heard, so those four calls are watched too. The toolkit's
    calls are put back as the block ends."""
    from PySide6.QtWidgets import QMessageBox, QWidget
    from core.gui.main_window import MainWindow
    from core.gui.widgets.ask import Ask
    shown = []
    states = ("showNormal", "showMaximized", "showFullScreen", "showMinimized")
    real = {name: getattr(QWidget, name) for name in ("setVisible", "show", "setHidden", *states)}

    def heard(widget, on: bool) -> None:
        if on and widget.isWindow() and not isinstance(widget, (MainWindow, Ask, QMessageBox)):
            words = getattr(widget, "text", None)
            shown.append((type(widget).__name__, words() if callable(words) else "", widget.parent() is None))

    monkeypatch.setattr(QWidget, "setVisible", lambda widget, on: (heard(widget, on), real["setVisible"](widget, on)))
    monkeypatch.setattr(QWidget, "show", lambda widget: (heard(widget, True), real["show"](widget)))
    monkeypatch.setattr(QWidget, "setHidden", lambda widget, on: (heard(widget, not on), real["setHidden"](widget, on)))
    for name in states:
        monkeypatch.setattr(QWidget, name, lambda widget, _name=name: (heard(widget, True), real[_name](widget)))
    try:
        yield shown
    finally:
        for name, method in real.items():
            monkeypatch.setattr(QWidget, name, method)


def _pick(choice, value) -> None:
    """Choose the item of ``choice`` that holds ``value``."""
    found = choice.findData(value)
    assert found >= 0, value
    choice.setCurrentIndex(found)


def _apply(page) -> None:
    """The main button, pressed: the reading that counts, then the apply."""
    assert page.foot.main_button.isEnabled(), page.foot.reason.text()
    page.foot.main_button.click()


def _line(page, key) -> tuple:
    """What the line under the row ``key`` says: its marker and its words, or two empty strings."""
    line = page.form.rows[key].line
    return (line.kind, line.words) if line.says() else ("", "")


def _units_file(folder, name, data: bytes) -> Path:
    """A file named ``name`` holding ``data`` in ``folder``, a folder of the test's own: its path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(data)
    return path
