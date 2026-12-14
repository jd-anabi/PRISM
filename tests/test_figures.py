"""Figure sinks, pop-out windows, the figure settings and label rendering. Split from test_gui_progress.py; run directly: pytest tests/test_figures.py"""
"""Progress-rendering regression tests for the GUI.

THE BUG THESE LOCK DOWN
    tqdm redraws a bar at pos>0 as three writes -- '\\n'*pos, then '\\r'+frame, then '\\x1b[A'*pos
    (tqdm/std.py:1493-1497). The old stream reader split on terminators, so the frame (which is never
    terminated) stranded in its buffer and was flushed by the NEXT redraw's leading '\\n' -- i.e. as a
    LOG LINE. Every nested-bar redraw appended one row, so a training run buried the log pane under
    hundreds of bar snapshots.

    Today's training nested bars four deep (its rounds, its batches, the simulator's and the solver's),
    so this fired constantly.

Run:  pytest tests/test_figures.py
"""
import ast
import os
import re
import tempfile
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # must precede any PySide6 import
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib                                                 # noqa: E402
matplotlib.use("Agg")                                            # match the app (core/gui/__main__.py forces it)

import torch                                                      # noqa: E402
from tqdm import tqdm                                             # noqa: E402

from core.gui.worker import WorkerSignals                         # noqa: E402
from tests._fixtures import CODE_ROOTS, build_part, qt_app, pump  # noqa: E402
import contextlib                                                  # noqa: E402

# ── interactive "Pop out" for figures ────────────────────────────────────────────────────────────
def _tiny_fig():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 1, 4])
    return fig
def _png_bytes(fig):
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()
@contextlib.contextmanager
def _rcparams_guard():
    """Snapshot + restore matplotlib rcParams (process-global), so a test that writes figure settings
    leaves matplotlib's own for the tests after it."""
    import matplotlib
    saved = dict(matplotlib.rcParams)
    try:
        yield
    finally:
        matplotlib.rcParams.update(saved)
# Dark figure settings, written out by hand: nothing in the window writes dark ones, and three tests
# still need them to show what the engine's helpers and the video export do under them.
_DARK_BY_HAND = {
    "figure.facecolor": "#1C1C1C", "figure.edgecolor": "#1C1C1C",
    "savefig.facecolor": "#1C1C1C", "savefig.edgecolor": "#1C1C1C",
    "axes.facecolor": "#1C1C1C", "axes.edgecolor": "#C8C8C8",
    "axes.labelcolor": "#EDEDED", "axes.titlecolor": "#EDEDED", "text.color": "#EDEDED",
    "xtick.color": "#C8C8C8", "ytick.color": "#C8C8C8",
    "xtick.labelcolor": "#B8B8B8", "ytick.labelcolor": "#B8B8B8",
}
def _fake_appearance(dark):
    """A minimal Appearance stand-in (is_dark alone) so the test of the figure settings never touches
    theming._ACTIVE / the app styleHints wiring a real Appearance installs."""
    from PySide6.QtCore import QObject

    class _FakeAppearance(QObject):
        def __init__(self, d):
            super().__init__()
            self._dark = d

        def is_dark(self):
            return self._dark

    return _FakeAppearance(dark)
def _settings_that_changed(before) -> list:
    """The names of matplotlib's settings whose value is no longer the one in `before`, a plain copy of
    all of them taken earlier. Empty when nothing was written over; a failure names what was."""
    import matplotlib
    return sorted(name for name, value in dict(matplotlib.rcParams).items() if before[name] != value)


def test_fig_sink_emits_png_and_a_reloadable_pickle():
    """The worker sink must emit BOTH the PNG thumbnail and a pickle that reloads to a real Figure on
    the GUI thread -- that pickle is what "Pop out" rebuilds into an interactive window."""
    import pickle
    import matplotlib.pyplot as plt
    from core.gui.panels.base_panel import _png_fig_sink

    qt_app()
    sig = WorkerSignals()
    events = []
    sig.figure.connect(lambda title, png, fp: events.append((title, png, fp)))

    _png_fig_sink(sig.figure)("Corner", _tiny_fig())

    assert len(events) == 1, events
    title, png, fp = events[0]
    assert title == "Corner"
    assert png[:4] == b"\x89PNG", "the PNG thumbnail is missing / not a PNG"
    assert fp is not None, "no pickle was shipped for the pop-out"
    assert len(pickle.loads(fp).axes) == 1, "the pickle did not reload to the figure"
    plt.close("all")

def test_fig_sink_pickle_failure_still_emits_the_png():
    """If a figure will not pickle, the run must not break: emit fig_pickle=None and keep the PNG."""
    import pickle
    import matplotlib.pyplot as plt
    from core.gui.panels.base_panel import _png_fig_sink

    qt_app()
    sig = WorkerSignals()
    events = []
    sig.figure.connect(lambda title, png, fp: events.append((title, png, fp)))

    real = pickle.dumps
    pickle.dumps = lambda *a, **k: (_ for _ in ()).throw(TypeError("cannot pickle this"))
    try:
        _png_fig_sink(sig.figure)("X", _tiny_fig())
    finally:
        pickle.dumps = real

    assert len(events) == 1
    _title, png, fp = events[0]
    assert fp is None, "a pickle failure should degrade to None, not raise or drop the event"
    assert png[:4] == b"\x89PNG", "the PNG must still be emitted when pickling fails"
    plt.close("all")

def test_add_figure_creates_an_interactive_capable_tab():
    import pickle
    import matplotlib.pyplot as plt
    from PySide6.QtWidgets import QPushButton
    from core.gui.widgets.figure_stack import FigureStack

    qt_app()
    fs = FigureStack()
    fig = _tiny_fig()
    fs.add_figure("Corner", _png_bytes(fig), fig_pickle=pickle.dumps(fig))
    plt.close("all")

    assert fs.count() == 1
    container = fs.widget(0)
    assert getattr(container, "_fig_pickle", None) is not None, "the pickle was not stored on the tab"
    assert any(b.text() == "Pop out" for b in container.findChildren(QPushButton)), "no Pop out button"

def test_pop_out_of_a_pickle_builds_a_qtagg_canvas_and_keeps_pyplot_clean():
    """Popping a pickled figure builds a live FigureCanvasQTAgg on the GUI thread, and -- the linchpin
    -- must NOT leave the reconstructed figure registered in pyplot's Gcf (else the worker's
    plt.close("all") would later close it out from under the user)."""
    import pickle
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from core.gui.widgets.figure_stack import FigureStack

    app = qt_app()
    fs = FigureStack()
    fig = _tiny_fig()
    fs.add_figure("Corner", _png_bytes(fig), fig_pickle=pickle.dumps(fig))
    plt.close("all")

    before = plt.get_fignums()
    fs._pop_out(fs.widget(0))
    assert len(fs._windows) == 1
    win = next(iter(fs._windows))
    assert isinstance(win.canvas, FigureCanvasQTAgg)
    assert plt.get_fignums() == before, "the unpickled figure leaked into pyplot's Gcf"

    win.close()
    pump(app, 0.1)
    assert len(fs._windows) == 0, "the window ref was not dropped on close"
    plt.close("all")

def test_pop_out_without_a_pickle_uses_the_image_viewer():
    import matplotlib.pyplot as plt
    from PySide6.QtWidgets import QGraphicsView
    from core.gui.widgets.figure_stack import FigureStack
    from core.gui.widgets.figure_window import ImageZoomWindow

    app = qt_app()
    fs = FigureStack()
    fig = _tiny_fig()
    fs.add_figure("NoPickle", _png_bytes(fig), fig_pickle=None)
    plt.close("all")

    fs._pop_out(fs.widget(0))
    win = next(iter(fs._windows))
    assert isinstance(win, ImageZoomWindow), "a pickle-less figure should open the image viewer"
    assert isinstance(win.view, QGraphicsView)
    win.close()
    pump(app, 0.1)


def test_a_popped_out_figure_survives_a_worker_plt_close_all():
    """Worker.run runs plt.close("all") after every run and every cancel. A figure the user has popped
    out must NOT be torn down by it -- the Gcf detach in build_interactive_window is the guarantee."""
    import pickle
    import matplotlib.pyplot as plt
    from core.gui.widgets.figure_stack import FigureStack

    app = qt_app()
    fs = FigureStack()
    fig = _tiny_fig()
    fs.add_figure("Corner", _png_bytes(fig), fig_pickle=pickle.dumps(fig))
    plt.close("all")

    fs._pop_out(fs.widget(0))
    win = next(iter(fs._windows))
    assert len(win._fig.axes) == 1

    plt.close("all")     # the worker's teardown, fired process-wide
    assert len(win._fig.axes) == 1, "plt.close('all') destroyed a figure being viewed in a pop-out"

    win.close()
    pump(app, 0.1)
    plt.close("all")

# ── a popped-out figure's toolbar across a change of theme ───────────────────────────────────────
@contextlib.contextmanager
def _appearance_over():
    """A real Appearance, as PRISM builds one, over a stand-in of the application. The palette and the sheet it sets
    are passed on to the real application, so that a figure window's toolbar sees the theme as it does in PRISM; the
    rest is the stand-in's own: the fonts it sets for widget classes are only kept, Windows' scheme is ``windows``
    on the hints it hands out (a change of it told by their ``colorSchemeChanged``), and the application's windows
    are the list handed out, never asked of Windows or of the real application. Yields ``(appearance, windows,
    hints)``. Afterwards, however the block ended, every window in the list is closed and deleted, a window that raises
    as it is closed deleted all the same and its error raised once the rest are let go, and the list is emptied; the
    palette, the sheet, the look's theme flag and the module's active Appearance are put back; and the fonts the real
    application keeps for widget classes are PRISM's again if they were PRISM's before, as the first sheet an
    application is given and the last one taken from it each give those classes the toolkit's font."""
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent, QObject, Qt, Signal
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QApplication
    from core.gui import design, fonts, theming

    real = qt_app()

    class Hints(QObject):                                   # what styleHints() hands out
        colorSchemeChanged = Signal(Qt.ColorScheme)

        def __init__(self):
            super().__init__()
            self.windows, self.asked = Qt.ColorScheme.Light, Qt.ColorScheme.Unknown

        def setColorScheme(self, scheme):
            self.asked = scheme

        def colorScheme(self):
            return self.windows if self.asked == Qt.ColorScheme.Unknown else self.asked

    class Application(QObject):
        def __init__(self):
            super().__init__()
            self.hints, self.windows, self.fonts = Hints(), [], {}

        def styleHints(self):
            return self.hints

        def setPalette(self, palette):
            real.setPalette(palette)

        def setStyleSheet(self, sheet):
            real.setStyleSheet(sheet)

        def setFont(self, font, name=None):
            self.fonts[name] = font

        def topLevelWidgets(self):
            return list(self.windows)

    class Given(dict):                                      # the font PRISM gives each widget class, by its name
        def setFont(self, font, name):
            self[name] = font

    given = Given()
    fonts.apply_class_fonts(given)
    prisms = all(QApplication.font(name) == font for name, font in given.items())
    found = (real.styleSheet(), QPalette(real.palette()), design.is_dark(), theming._ACTIVE)
    stand_in = Application()
    try:
        yield theming.Appearance(stand_in), stand_in.windows, stand_in.hints
    finally:
        failed = []
        try:
            for window in stand_in.windows:
                try:
                    if shiboken6.isValid(window):
                        try:
                            window.close()
                        finally:                            # one that would not close is deleted all the same
                            window.deleteLater()
                            QCoreApplication.sendPostedEvents(window, QEvent.DeferredDelete)
                except Exception as error:                  # noqa: BLE001 -- the next windows are let go too
                    failed.append(error)
            if failed:
                raise failed[0]
        finally:                                            # a window that raised as it closed: the look all the same
            del stand_in.windows[:]
            real.setStyleSheet(found[0])
            if prisms:
                fonts.apply_class_fonts(real)
            real.setPalette(found[1])
            design.set_dark(found[2])
            theming._ACTIVE = found[3]

def _toolbar_icons(window):
    """How the toolbar of the figure window ``window`` draws its icons: whether its ground is dark (a lightness under
    a half, read where the toolbar is painted with no tool), and the tools whose icon does not stand at least half the
    scale of lightness away from that ground (the mean lightness of the icon's drawn pixels, read off the icon itself
    at the toolbar's size of icons). Read alike whether the toolbar is in sight or hidden while the window is held.
    Every tool the library names is found on the toolbar by its name."""
    toolbar = window.toolbar
    painted = toolbar.grab().toImage()
    ground = painted.pixelColor(painted.width() - 3, painted.height() // 2).lightnessF()
    named = [text for text, *_rest in toolbar.toolitems if text is not None]
    found, faint = [], []
    for action in toolbar.actions():
        if action.text() not in named:
            continue
        found.append(action.text())
        icon = action.icon().pixmap(toolbar.iconSize()).toImage()
        drawn = [icon.pixelColor(x, y).lightnessF() for y in range(icon.height()) for x in range(icon.width())
                 if icon.pixelColor(x, y).alpha() > 127]
        if not drawn or abs(sum(drawn) / len(drawn) - ground) < 0.5:
            faint.append(action.text())
    assert found == named, ("a tool the figure library names is not on its toolbar by that name", found, named)
    return ground < 0.5, faint

def test_a_figure_windows_toolbar_draws_its_icons_for_each_theme_it_is_switched_to():
    """The figure library draws the icons of a popped-out figure's toolbar once, as it builds them: dark on a light
    ground, light on a dark one. A change of theme, which goes through every window of the application, a figure
    window among them, draws them again for the new ground, at once: Light to Dark, Dark to Light, and Windows
    changing its scheme while PRISM follows it; on a window in sight, and on one held while a run is live, its
    toolbar hidden, which shows the new icons when it is let go. Read off the icons themselves, against the
    toolbar's ground as it is painted. A held window stays held through the change: its toolbar and its canvas
    hidden, its figure's picture in their place, and its figure neither drawn nor laid out. The icons are drawn by
    the library's own call, which is not its public interface: the call must be there, or a window's icons would
    keep the colours of the theme it was built in."""
    import pickle
    import matplotlib.pyplot as plt
    from PySide6.QtCore import Qt
    from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
    from core.gui.widgets.figure_window import build_interactive_window
    from tests._look_helpers import _settle
    from tests._runs import turn_until
    assert callable(getattr(NavigationToolbar2QT, "_icon", None)), (
        "the figure library's toolbar no longer has its own call that draws an icon for the ground it sees "
        "(_icon): a figure window's icons cannot follow the theme until the call that took its place is used")
    app = qt_app()
    figure = pickle.dumps(_tiny_fig())
    plt.close("all")
    seen, drawn, held = {}, [], set()

    def watched(window, name):
        """Record each drawing of ``window``'s figure and each laying out of it, and whether the test held the window
        then: a drawing, and a laying out that makes no picture, go through the figure's own call to draw, and a
        drawing and every laying out of the figure's text -- a tight layout, a text's extent -- ask the window's canvas
        for its renderer."""
        real, renderer = window._fig.draw, window.canvas.get_renderer
        window._fig.draw = lambda *args, **kwargs: drawn.append((name, name in held)) or real(*args, **kwargs)
        window.canvas.get_renderer = (lambda *args, **kwargs: drawn.append((name, name in held))
                                      or renderer(*args, **kwargs))

    def still_held(window):
        """Whether ``window`` is held as a run holds it: so by its own account, its toolbar and its canvas hidden, and
        its figure's picture in sight in their place."""
        return window._held, window.toolbar.isHidden(), window.canvas.isHidden(), window.picture.isVisible()

    with _appearance_over() as (appearance, windows, hints):
        appearance.set_mode("light")
        early = build_interactive_window(figure, "built in the light theme")
        windows.append(early)
        watched(early, "early")
        early.show()
        seen["built light"] = _toolbar_icons(early)
        appearance.set_mode("dark")
        seen["light to dark"] = _toolbar_icons(early)
        late = build_interactive_window(figure, "built in the dark theme")
        windows.append(late)
        watched(late, "late")
        late.show()
        assert early in app.topLevelWidgets() and late in app.topLevelWidgets(), (
            "a figure window is not one of the application's own windows, which a change of theme goes through")
        turn_until(app, lambda: {"early", "late"} <= {name for name, _held in drawn})   # each drawn as it opens
        held.add("late")                                       # a run has started
        late.hold(True)
        seen["built dark, held"] = _toolbar_icons(late)
        appearance.set_mode("light")
        _settle()                                              # whatever the change asked has had its turn
        seen["dark to light"] = (_toolbar_icons(early), _toolbar_icons(late))
        seen["held through dark to light"] = still_held(late)
        late.hold(False)                                       # the run has ended
        held.discard("late")
        seen["let go"] = _toolbar_icons(late)
        held.add("early")
        early.hold(True)
        appearance.set_mode("system")                          # Windows is light: nothing is drawn again
        hints.windows = Qt.ColorScheme.Dark
        hints.colorSchemeChanged.emit(Qt.ColorScheme.Dark)
        _settle()
        seen["windows to dark"] = (_toolbar_icons(early), _toolbar_icons(late))
        seen["held through windows to dark"] = still_held(early)
        early.hold(False)
        held.discard("early")
        seen["let go, dark"] = _toolbar_icons(early)
        hints.windows = Qt.ColorScheme.Light
        hints.colorSchemeChanged.emit(Qt.ColorScheme.Light)
        seen["windows to light"] = (_toolbar_icons(early), _toolbar_icons(late))
    dark, light, kept = (True, []), (False, []), (True, True, True, True)
    assert seen == {"built light": light, "light to dark": dark, "built dark, held": dark,
                    "dark to light": (light, light), "held through dark to light": kept, "let go": light,
                    "windows to dark": (dark, dark), "held through windows to dark": kept, "let go, dark": dark,
                    "windows to light": (light, light)}, (
        "a change of theme left a figure window's toolbar icons in the colours of another theme, or a held window "
        "no longer held", seen)
    assert [name for name, was_held in drawn if was_held] == [], (
        "a change of theme drew or laid out the figure of a window held while a run is live", drawn)

def test_a_change_of_theme_keeps_a_figure_windows_view_mode_history_size_and_place():
    """A change of theme changes nothing of a popped-out figure but its toolbar's icons: the figure keeps its view
    (where it was zoomed to), the toolbar its mode (zoom, here) and its history both ways, and the window its size
    and its place. The history is read by going back and forward through it after the change."""
    import pickle
    import matplotlib.pyplot as plt
    from core.gui.widgets.figure_window import build_interactive_window
    from tests._look_helpers import _settle
    app = qt_app()
    figure = pickle.dumps(_tiny_fig())
    plt.close("all")
    with _appearance_over() as (appearance, windows, hints):
        appearance.set_mode("light")
        window = build_interactive_window(figure, "a figure")
        windows.append(window)
        window.show()
        window.resize(700, 480)
        window.move(40, 50)
        axes = window._fig.axes[0]
        first = tuple(axes.get_xlim())
        window.toolbar.push_current()                          # the views a person went through, kept by the toolbar
        axes.set_xlim(0.5, 1.5)
        window.toolbar.push_current()
        axes.set_xlim(0.8, 1.2)
        window.toolbar.push_current()
        window.toolbar.back()                                  # one step back: both ways open
        window.toolbar.zoom()                                  # the zoom tool on
        _settle()

        def state():
            """The view, the toolbar's mode as it holds it and as its two tools show it, whether it can go back and
            forward, and the window's size and place: read off the window's toolbar as it is now."""
            toolbar = window.toolbar
            tools = {action.text(): action for action in toolbar.actions()}
            return (tuple(axes.get_xlim()), toolbar.mode.name, tools["Zoom"].isChecked(), tools["Pan"].isChecked(),
                    tools["Back"].isEnabled(), tools["Forward"].isEnabled(), (window.width(), window.height()),
                    (window.x(), window.y()))

        before = state()
        assert before == ((0.5, 1.5), "ZOOM", True, False, True, True, (700, 480), (40, 50)), (
            "the window is not where the test put it: nothing is tested", before)
        appearance.set_mode("dark")
        _settle()
        icons, after = _toolbar_icons(window), state()
        window.toolbar.back()
        went_back = tuple(axes.get_xlim())
        window.toolbar.forward()
        window.toolbar.forward()
        went_forward = tuple(axes.get_xlim())
    assert icons == (True, []), ("the change of theme did not draw the toolbar's icons again", icons)
    assert (after, went_back, went_forward) == (before, first, (0.8, 1.2)), (
        "a change of theme changed the figure's view, the toolbar's mode or its history, or the window's size or "
        "place", after, went_back, went_forward)

def test_a_change_of_theme_passes_over_a_figure_window_that_is_closed():
    """A figure window a person closed is still one of the application's windows until its deletion comes round,
    its canvas and its toolbar already let go. A change of theme passes over it without an error and goes on to the
    windows after it, whose icons it draws again; asked of it once it is deleted, its canvas gone with it, it does
    nothing either."""
    import pickle
    import matplotlib.pyplot as plt
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent
    from core.gui.widgets.figure_window import build_interactive_window
    app = qt_app()
    figure = pickle.dumps(_tiny_fig())
    plt.close("all")
    with _appearance_over() as (appearance, windows, hints):
        appearance.set_mode("light")
        closed = build_interactive_window(figure, "closed")
        windows.append(closed)                                 # the closed one first: an error there stops the rest
        kept = build_interactive_window(figure, "kept open")
        windows.append(kept)
        for window in windows:
            window.show()
        closed.close()
        assert (shiboken6.isValid(closed), closed.canvas, closed.toolbar) == (True, None, None), (
            "the closed window is not waiting for its deletion with its canvas let go: nothing is tested")
        appearance.set_mode("dark")
        icons = _toolbar_icons(kept)
        QCoreApplication.sendPostedEvents(closed, QEvent.DeferredDelete)
        gone = not shiboken6.isValid(closed)
    assert (icons, gone) == ((True, []), True), (
        "the change of theme did not go on past a closed figure window to draw the icons of the next", icons, gone)
    closed.retheme()                                           # deleted, its canvas gone with it: nothing is done

def test_the_look_stand_in_puts_the_look_back_when_a_window_will_not_close():
    """The stand-in of the application that the figure windows' tests change the theme over puts back the look it
    found -- the sheet, the palette, the look's theme flag and the module's active Appearance -- however its block
    ends, a window that raises as it is closed included: the window's error goes on, and the next test does not start
    from a look half changed. The windows are let go all the same: the one that would not close and the one after it
    are each deleted, and the stand-in holds neither. Read on the application as it stands after the block, then put
    back here too, should the stand-in not have put it back."""
    import pytest
    import shiboken6
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QWidget
    from core.gui import design, theming
    from tests._look_helpers import _gone
    app = qt_app()
    found = (app.styleSheet(), QPalette(app.palette()), design.is_dark(), theming._ACTIVE)

    class WillNotClose(QWidget):
        """A window whose closing raises."""

        def close(self):
            raise RuntimeError("the window would not close")

    stuck, after_it = WillNotClose(), QWidget()
    try:
        with pytest.raises(RuntimeError, match="would not close"):
            with _appearance_over() as (appearance, windows, _hints):
                appearance.set_mode("dark")
                assert design.is_dark() and app.styleSheet() != found[0], (
                    "nothing of the look changed: nothing is tested")
                windows += [stuck, after_it]
        after = (app.styleSheet() == found[0], app.palette() == found[1], design.is_dark(), theming._ACTIVE)
        let_go = (shiboken6.isValid(stuck), shiboken6.isValid(after_it), len(windows))
    finally:
        if app.styleSheet() != found[0]:
            app.setStyleSheet(found[0])
        if app.palette() != found[1]:
            app.setPalette(found[1])
        design.set_dark(found[2])
        theming._ACTIVE = found[3]
        for window in (stuck, after_it):
            if shiboken6.isValid(window):
                _gone(window)
    assert after == (True, True, found[2], found[3]), (
        "the look was not put back after a window raised as it was closed", after)
    assert let_go == (False, False, 0), (
        f"a window the stand-in was handed outlived its block, or the stand-in still holds one: {let_go}")

def test_the_look_stand_in_lets_go_of_its_windows_however_its_block_ends():
    """A figure window handed to the stand-in of the application is closed and deleted as the block ends, a block that
    raises included, so that no window of a test that failed outlives it."""
    import pickle
    import matplotlib.pyplot as plt
    import pytest
    import shiboken6
    from core.gui.widgets.figure_window import build_interactive_window
    qt_app()
    figure = pickle.dumps(_tiny_fig())
    plt.close("all")
    with pytest.raises(RuntimeError, match="the block failed"):
        with _appearance_over() as (_appearance, windows, _hints):
            window = build_interactive_window(figure, "left behind")
            windows.append(window)
            window.show()
            raise RuntimeError("the block failed")
    assert not shiboken6.isValid(window), "a figure window outlived the block that raised"

def _grounds(holder, buttons):
    """The colour ``holder`` is painted with most over each of ``buttons``, as it is painted now: a button's ground,
    which its thin icon leaves mostly bare."""
    from collections import Counter
    from PySide6.QtCore import QPoint
    painted = holder.grab().toImage()
    ratio = painted.devicePixelRatio()
    grounds = []
    for button in buttons:
        corner = button.mapTo(holder, QPoint(0, 0))
        left, top = round(corner.x() * ratio), round(corner.y() * ratio)
        width, height = round(button.width() * ratio), round(button.height() * ratio)
        counted = Counter(painted.pixelColor(x, y).name().upper()
                          for y in range(top, top + height) for x in range(left, left + width))
        grounds.append(counted.most_common(1)[0][0])
    return grounds

def test_a_figure_windows_zoom_and_pan_show_while_they_are_on_and_no_other_tool_button_changes():
    """The figure library draws the Zoom and the Pan of a popped-out figure's toolbar with one icon each, on or off.
    The tool that is on takes the ground of a button held down, in either theme, and the toolbar's own ground again
    once it is off: Zoom on, then Pan on (which puts Zoom off), then Pan off. The mark is that toolbar's alone: a
    tool button that is on anywhere else, by itself or on a tool bar of its own, keeps the ground under it."""
    import pickle
    import matplotlib.pyplot as plt
    from PySide6.QtWidgets import QHBoxLayout, QToolBar, QToolButton, QWidget
    from core.gui import design
    from core.gui.widgets.figure_window import build_interactive_window
    from tests._look_helpers import _settle
    qt_app()
    figure = pickle.dumps(_tiny_fig())
    plt.close("all")
    seen, wanted = {}, {}
    with _appearance_over() as (appearance, windows, hints):
        for mode in ("light", "dark"):
            appearance.set_mode(mode)
            window = build_interactive_window(figure, f"built in the {mode} theme")
            windows.append(window)
            elsewhere = QWidget()
            windows.append(elsewhere)
            alone, bar = QToolButton(), QToolBar()
            on = bar.addAction("on")
            for checkable in (alone, on):
                checkable.setCheckable(True)
                checkable.setChecked(True)
            row = QHBoxLayout(elsewhere)
            row.addWidget(alone)
            row.addWidget(bar)
            window.show()
            elsewhere.show()
            _settle()
            toolbar = window.toolbar
            tools = {action.text(): toolbar.widgetForAction(action) for action in toolbar.actions()}
            steps = []
            for tool in ("Zoom", "Pan", "Pan"):
                tools[tool].click()
                steps.append(_grounds(toolbar, (tools["Zoom"], tools["Pan"])))
            seen[mode] = (steps, _grounds(elsewhere, (alone, bar.widgetForAction(on))))
            ground, down = (design.hex_colour(name, mode == "dark") for name in ("paper", "press_fill"))
            wanted[mode] = ([[down, ground], [ground, down], [ground, ground]], [ground, ground])
    assert seen == wanted, (
        "a figure window's Zoom or Pan is not marked while on, a tool that is off is, or a tool button that is on "
        "elsewhere is marked too", seen)

# ── Labels + units ───────────────────────────────────────────────────────────────────────────────
def test_labels_axis_and_rescale_render_latex_with_units():
    from core.Helpers import labels as L
    assert "ms/ND" in L.rescale_axis_label("t_scale", time_unit="ms")
    assert "nm/ND" in L.rescale_axis_label("x_scale", length_unit="nm")
    assert "pN/ND" in L.rescale_axis_label("f_scale", force_unit="pN")
    assert L.rescale_axis_label("x_offset", length_unit="nm") == r"$x_{\mathrm{off}}$ (nm)"
    assert L.rescale_axis_label("t_scale") == r"$t_{\mathrm{scale}}$"       # missing token -> bare symbol

def test_labels_pretty_gui(monkeypatch):
    from core.Helpers import labels as L
    # no label a page passes has a rich form today, so the table is handed one of its own here
    monkeypatch.setitem(L.GUI_HTML, "F0 (ND forcing amplitude)", "F<sub>0</sub> (ND forcing amplitude)")
    assert L.pretty_gui("F0 (ND forcing amplitude)") == "F<sub>0</sub> (ND forcing amplitude)"
    assert L.pretty_gui("Model") == "Model"                                # passthrough for non-math

def test_simconfig_units_and_inferred_labels_are_latex():
    from pathlib import Path
    from core import cli
    from core.config import bounds_folder, cells_folder, VALID_LABELS, VALID_MODELS

    cell = cells_folder("nadrowski") / "master_weak.txt"
    bounds = bounds_folder("nadrowski") / "master.txt"
    if not (cell.exists() and bounds.exists()):
        return                                                             # environment without Resources: skip
    cfg = cli.make_sim_config("NADROWSKI", VALID_LABELS[VALID_MODELS.index("NADROWSKI")], True, str(bounds))
    cli.load_and_validate_gt(cfg, str(cell))
    # freq is declared kHz, NOT Hz: drive frequency is consumed as INVERSE CELL TIME (1/ms = kHz), so a
    # declared "Hz" against an `ms` cell is a 1000x lie. See SimConfig.freq_si_to_cell.
    assert (cfg.length_unit, cfg.time_unit, cfg.force_unit, cfg.freq_unit) == ("nm", "ms", "pN", "kHz")
    assert cfg.check_unit_consistency() == [], "nadrowski units must be self-consistent"
    assert abs(30.0 * cfg.freq_si_to_cell - 0.03) < 1e-12, "30 Hz must be 0.03 cycles/ms in an ms cell"
    labels = cfg.inferred_labels
    assert all(l.startswith("$") for l in labels), labels
    assert any("nm/ND" in l for l in labels), "x_scale should carry nm/ND"

    bp_bounds = bounds_folder("bp") / "cell_1.txt"
    if bp_bounds.exists():                                                 # BP declares no force/freq unit
        bp = cli.make_sim_config("BP", VALID_LABELS[VALID_MODELS.index("BP")], False, str(bp_bounds))
        assert bp.force_unit is None and bp.length_unit == "nm"

def test_gui_form_labels_are_prettified(monkeypatch):
    from PySide6.QtWidgets import QLabel
    from core.Helpers import labels
    from core.gui.widgets.help_badge import help_label

    qt_app()
    # no label a page passes has a rich form today, so the table is handed one of its own here
    monkeypatch.setitem(labels.GUI_HTML, "F0 (ND forcing amplitude)", "F<sub>0</sub> (ND forcing amplitude)")
    holder = help_label("F0 (ND forcing amplitude)", "help text")
    lbl = holder.findChild(QLabel)
    assert lbl is not None and "F<sub>0</sub>" in lbl.text()
    # a panel still builds with the prettify hook in place
    from core.gui.panels.inference_tabs import InferPanel
    build_part(InferPanel, screen=None)

def test_a_theme_flip_between_build_and_save_cannot_split_a_figure():
    """THE 2026-08-25 RENDERING FAILURE, pinned, with its own counterfactual.

    matplotlib bakes artist colours at BUILD time but reads `savefig.facecolor` at SAVE time. The
    window used to rewrite the process-wide settings at every change of appearance, so a multi-day
    run straddling one saved dark axes onto a light page with `text.color` still light -- every tick
    label, axis label, title and table cell at ~1.06:1 contrast, i.e. invisible. 14 of 15 figures.
    The window writes its figure settings once now; `save_figure` still guards a figure against
    anything that changes them between its build and its save, and this test is that guard's.
    """
    import io as _io
    import matplotlib
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    from core.gui import mpl_theme
    from core.Helpers import visualizers

    qt_app()
    with _rcparams_guard():
        matplotlib.rcParams.update(_DARK_BY_HAND)   # build under dark settings
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        ax.set_xlabel("x")
        try:
            mpl_theme.apply_mpl_theme()   # ...then the settings turn light before the save

            def corner_luminance(save):
                buf = _io.BytesIO()
                save(buf)
                buf.seek(0)
                return float(np.array(Image.open(buf).convert("RGB")).astype(int)[:6, :6].mean())

            pinned = corner_luminance(
                lambda b: visualizers.save_figure(fig, b, format="png", dpi=50))
            unpinned = corner_luminance(
                lambda b: fig.savefig(b, format="png", dpi=50))
        finally:
            plt.close(fig)

    assert pinned < 120, \
        f"save_figure put dark artists on a light page after a theme flip (corner {pinned:.0f})"
    assert unpinned > 200, \
        f"the counterfactual did not reproduce the bug (corner {unpinned:.0f}); this test proves nothing"

def test_apply_mpl_theme_writes_the_light_settings():
    """apply_mpl_theme() writes the light side of the look's table into matplotlib's settings."""
    import matplotlib
    from core.gui import design, mpl_theme
    with _rcparams_guard():
        mpl_theme.apply_mpl_theme()
        light = design.tokens(False)
        assert matplotlib.rcParams["figure.facecolor"] == light["paper"] == "#FFFFFF"
        assert matplotlib.rcParams["axes.facecolor"] == light["paper"]
        assert matplotlib.rcParams["savefig.facecolor"] == light["paper"]
        assert matplotlib.rcParams["text.color"] == light["ink"] == "#1A1A1A"
        assert all(matplotlib.rcParams[name] == value for name, value in mpl_theme._rc().items())

def test_mpl_theme_install_none_is_a_noop():
    """No Appearance (the test path) -> rcParams untouched, so figures keep matplotlib's default white."""
    import matplotlib
    from core.gui import mpl_theme
    with _rcparams_guard():
        matplotlib.rcdefaults()     # matplotlib's own in force, so the window's would show if they were written
        before = dict(matplotlib.rcParams)
        mpl_theme.install(None)
        written = _settings_that_changed(before)
        assert not written, f"install(None) wrote these figure settings: {written}"

def test_install_writes_the_light_figure_settings_under_a_dark_appearance():
    """install(appearance) writes the light settings, under a dark appearance too."""
    import matplotlib
    from core.gui import mpl_theme
    qt_app()
    with _rcparams_guard():
        mpl_theme.install(_fake_appearance(True))
        assert matplotlib.rcParams["figure.facecolor"] == "#FFFFFF"
        assert matplotlib.rcParams["text.color"] == "#1A1A1A"

# ── the figure library across threads ────────────────────────────────────────────────────────────
_FIGURE_LIBRARY_WORDS = frozenset({"matplotlib", "pyplot", "plt", "mpl", "Figure", "savefig"})
# The modules that build figures, the engine's own and the libraries' it draws with, each as a part of a
# dotted path, so that an import reaches one by its full path, a relative one or its short name alike.
_FIGURE_BUILDING_MODULES = ("visualizers", "figure_window", "corner", "seaborn", "mpl_toolkits", "sbi.analysis")

def _figure_library_names(tree) -> list:
    """``(line, word)``, in order, for every word of ``tree`` that names the figure library: ``matplotlib``,
    ``pyplot``, ``plt``, ``mpl``, ``Figure``, ``savefig`` or a name that begins ``FigureCanvas``, met as a
    name, an attribute, a module or a name imported (an import inside a function included), a name defined,
    a parameter or a keyword, or a word of a string, docstrings among them; and ``(line, path)`` for every
    import of a module that builds figures, the path as the import spells it. Comments are not in the tree
    and are not read."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            module = getattr(node, "module", None)
            start = "." * getattr(node, "level", 0) + (f"{module}." if module else "")
            for path in (start + alias.name for alias in node.names):
                if any(f".{builder}." in f".{path.lstrip('.')}." for builder in _FIGURE_BUILDING_MODULES):
                    found.append((node.lineno, path))
        if isinstance(node, ast.Name):
            words = [node.id]
        elif isinstance(node, ast.Attribute):
            words = [node.attr]
        elif isinstance(node, ast.ImportFrom):
            words = (node.module or "").split(".")
        elif isinstance(node, ast.alias):
            words = node.name.split(".") + [node.asname or ""]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            words = [node.name]
        elif isinstance(node, (ast.arg, ast.keyword)):
            words = [node.arg or ""]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            words = re.findall(r"\w+", node.value)
        else:
            continue
        found += [(node.lineno, word) for word in words
                  if word in _FIGURE_LIBRARY_WORDS or word.startswith("FigureCanvas")]
    return sorted(found)

def test_the_run_page_draws_with_no_figure_library():
    """The run's page, and every module under core/gui/run, draws with the toolkit's own painting and never
    with the figure library. That library keeps one parser of math-style text for the whole process, with
    no lock, so two threads laying out such text at once (a label between dollar signs, the tick labels of
    a log axis) both fail: the window's draw raises or draws wrong pixels, and the figure that fails on the
    other thread can be the one a run is saving inside its record (the prior's corner plot, whose labels
    are math-style text, is saved inside the prior's). A run builds its figures on its own thread, so the
    window's thread must never lay one out while a run is live.

    What is read is the package's own source, off its syntax tree: the names it writes and what it imports
    to draw. No module there names matplotlib, pyplot, plt, mpl, Figure, savefig or a name that begins
    FigureCanvas, in an import (a late one inside a function included), a name, an attribute or a string,
    its docstrings among them (they say "the figure library"). And none imports a module that builds
    figures: the engine's plotting module (core/Helpers/visualizers.py), the window's pop-out figure window
    (core/gui/widgets/figure_window.py), corner, seaborn, mpl_toolkits or sbi's analysis, by its full path,
    a relative one or its short name. Those are read on the imports only, so a sentence or a name there may
    still say "corner"; and the window's figure stack, which shows pictures, may be imported. What importing
    the package loads is not read here: the run's controller, its history and its retry reach the engine,
    whose imports load the figure library anyway; the package's modules that must load neither the toolkit
    nor the engine are held to it by a test of their own, in a fresh interpreter. The package must exist
    and hold a module, and the scanner is checked on a snippet first, so the walk cannot pass by reading
    nothing."""
    snippet = ast.parse("\n".join([
        "def draw(self):",
        "    from matplotlib.figure import Figure",                       # 2: a late import, its module and name
        "    canvas = FigureCanvasAgg(Figure())",                         # 3: two names
        "    self.figure.canvas.draw()",                                  #    attributes, not the library's
        '    library = importlib.import_module("matplotlib.pyplot")',     # 5: a string that names it
        "    return pyplot.gcf()",                                        # 6: a name
        "import matplotlib.pyplot as plt",                                # 7: an import and the name it binds
        "from ..widgets.figure_stack import FigureStack",                 #    a module of the window's own
        '"""Drawn by PRISM itself, with no figure library; the figures stay the page\'s."""',
        "chart = backend.FigureCanvasBase",                               # 10: an attribute
        "def fit(Figure=None): return dict(pyplot=1)",                    # 11: a parameter and a keyword
        "import numpy as pyplot",                                         # 12: the name an import binds
        "class Figure: pass",                                             # 13: a name defined
        "import matplotlib as mpl; chart.savefig(buffer); plt.close()",   # 14: the short names and the save
        "import corner",                                                  # 15: a library that builds figures
        "import seaborn as sns",                                          # 16
        "from mpl_toolkits.mplot3d import Axes3D",                        # 17
        "from sbi import analysis",                                       # 18
        "from core.Helpers.visualizers import plt",                       # 19: the engine's, and its pyplot
        "from ...Helpers import visualizers",                             # 20: by a relative path
        "from ..widgets.figure_window import build_interactive_window",   # 21: the window's pop-out
        "from . import visualizers",                                      # 22: by its short name
        "from core.SBI import set_training",                              #    the engine: what it loads is not read
        "corner = self.rect().topRight()",                                #    a name, not an import
        '"""The two choices sit in the empty top-right corner."""',       #    a sentence
    ]))
    assert _figure_library_names(snippet) == [
        (2, "Figure"), (2, "matplotlib"), (3, "Figure"), (3, "FigureCanvasAgg"), (5, "matplotlib"),
        (5, "pyplot"), (6, "pyplot"), (7, "matplotlib"), (7, "plt"), (7, "pyplot"), (10, "FigureCanvasBase"),
        (11, "Figure"), (11, "pyplot"), (12, "pyplot"), (13, "Figure"), (14, "matplotlib"), (14, "mpl"),
        (14, "plt"), (14, "savefig"), (15, "corner"), (16, "seaborn"), (17, "mpl_toolkits.mplot3d.Axes3D"),
        (18, "sbi.analysis"), (19, "core.Helpers.visualizers.plt"), (19, "plt"), (20, "...Helpers.visualizers"),
        (21, "..widgets.figure_window.build_interactive_window"), (22, ".visualizers")], _figure_library_names(snippet)

    repo = Path(__file__).resolve().parents[1]
    package = repo / "core" / "gui" / "run"
    modules = sorted(package.rglob("*.py"))
    assert modules, f"the run's package {package} holds no module, so the scan would read nothing"
    found = {}
    for py in modules:
        names = _figure_library_names(ast.parse(py.read_text(encoding="utf-8")))
        if names:
            found[py.relative_to(repo).as_posix()] = names
    assert not found, (
        "the run's package names the figure library, which would let the window's thread lay out a figure "
        f"while a run builds one; draw with the toolkit's own painting instead: {found}")

# How the library and its pyplot are spelled where one of their functions is named.
_LIBRARY_OWNERS = frozenset({"matplotlib", "mpl", "pyplot", "plt"})
# The methods of rcParams that only read it.
_RCPARAMS_READS = frozenset({"get", "_get", "copy", "keys", "values", "items", "find_all"})
# The library's own functions that write its settings, read off its source: the first set under any
# spelling, the second only as the library's (plt.rc, matplotlib.use, plt.ion), since names as short as rc,
# use or ion are common elsewhere. pyplot's colour-map shortcuts (plt.gray() and the rest) set the default
# colour map.
_WRITES_BY_ANY_SPELLING = frozenset({"rc_context", "rcdefaults", "rc_file", "rc_file_defaults", "switch_backend",
                                     "xkcd"})
_WRITES_OF_THE_LIBRARY = frozenset({"rc", "use", "interactive", "ion", "ioff", "set_cmap", "autumn", "bone",
                                    "cool", "copper", "flag", "gray", "hot", "hsv", "jet", "pink", "prism",
                                    "spring", "summer", "winter", "magma", "inferno", "plasma", "viridis",
                                    "nipy_spectral"})

def _last_name(node):
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else None

def _figure_library_spellings(tree):
    """The names a module binds to the figure library, read off its imports and its assignments: the
    owners (the library and its pyplot, under their own names or others), the style modules, the names of
    the settings table (``rcParams``, and a name it is imported as or assigned to from ``….rcParams``), and
    the writers: for each name a function that writes the settings under any spelling is known by, the
    function's own name (the window's ``apply_mpl_theme`` among them)."""
    owners, styles, tables = set(_LIBRARY_OWNERS), {"style"}, {"rcParams"}
    writers = {name: name for name in _WRITES_BY_ANY_SPELLING | {"apply_mpl_theme"}}
    kinds = {"matplotlib": owners, "matplotlib.pyplot": owners, "matplotlib.style": styles,
             "matplotlib.rcParams": tables}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if isinstance(node, ast.ImportFrom):
                    path, bound = f"{node.module or ''}.{alias.name}", alias.asname or alias.name
                else:
                    path = alias.name if alias.asname else alias.name.split(".")[0]
                    bound = alias.asname or path
                parent = path.rpartition(".")[0]
                if path in kinds:
                    kinds[path].add(bound)
                elif parent in ("matplotlib", "matplotlib.pyplot") and alias.name in _WRITES_BY_ANY_SPELLING:
                    writers[bound] = alias.name
        elif isinstance(node, ast.Assign) and _last_name(node.value) == "rcParams":
            tables.update(target.id for target in node.targets if isinstance(target, ast.Name))
    return owners, styles, tables, writers

def _figure_setting_writes(tree) -> list:
    """``(line, what)``, in order, for every write in ``tree`` to the figure library's process-wide settings
    and every reference to the window's theme, which writes them: an assignment into ``rcParams``, a
    deletion from it or a merge into it (``rcParams |= …``), a rebinding of ``rcParams`` itself, a method of
    ``rcParams`` that does more than read, one of the library's own functions that write them, an import of
    one of those under its short name, and ``apply_mpl_theme`` or the theme module's ``install``. A method
    or a function counts where it is named, called or not, since one handed to a signal, a timer or the
    process's exit is called later; and a name the module gives the library, its pyplot, its style module,
    ``rcParams`` or one of those functions counts as the name it stands for. A read is none of these."""
    owners, styles, tables, writers = _figure_library_spellings(tree)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Subscript, ast.Attribute)) and isinstance(node.ctx, (ast.Store, ast.Del)):
            gone = isinstance(node.ctx, ast.Del)
            if isinstance(node, ast.Subscript) and _last_name(node.value) in tables:
                found.append((node.lineno, "del rcParams[...]" if gone else "rcParams[...] ="))
            elif isinstance(node, ast.Attribute) and node.attr == "rcParams":
                found.append((node.lineno, "del rcParams" if gone else "rcParams ="))
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id in tables:
            found.append((node.lineno, "rcParams |="))
        elif isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".")[-1]
            shorts = (("use", "context") if module == "style" else ("install", "apply_mpl_theme")
                      if module == "mpl_theme" else _WRITES_OF_THE_LIBRARY if module in _LIBRARY_OWNERS else ())
            found += [(node.lineno, f"{module}.{alias.name}") for alias in node.names if alias.name in shorts]
        elif isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
            name = _last_name(node)
            owner = _last_name(node.value) if isinstance(node, ast.Attribute) else None
            if owner in tables and name not in _RCPARAMS_READS:
                found.append((node.lineno, f"rcParams.{name}"))
            elif name in writers:
                found.append((node.lineno, writers[name]))
            elif owner in owners and name in _WRITES_OF_THE_LIBRARY:
                found.append((node.lineno, f"{owner}.{name}"))
            elif owner in styles and name in ("use", "context"):
                found.append((node.lineno, f"style.{name}"))
            elif owner == "mpl_theme" and name == "install":
                found.append((node.lineno, "mpl_theme.install"))
    return sorted(found)

def test_nothing_changes_the_figure_settings_but_the_windows_theme_as_it_starts():
    """The figure library's settings are one table for the whole process, read by every figure as it is
    built and as it is saved, so one thread's change to them reaches every other thread's figure: a figure
    a run saves in its record would take colours, widths or a face it never asked for, and the window's
    own figures likewise. So they are written in three places only, each before any run can start: the
    window's theme, once, as the application is built (core/gui/app.py hands it the appearance and
    core/gui/mpl_theme.py writes), and the drawing backend, which each entry module, core/__main__.py and
    core/gui/__main__.py, chooses before any figure is made and before any module that draws is imported.

    Read off the syntax tree of every module under the code roots: an assignment into rcParams, a deletion
    from it or a merge into it, a method of rcParams but those that only read, one of the library's own
    functions that write the settings (rc_context, rcdefaults, switch_backend, rc, use, ion, style.use,
    style.context and the others it has), an import of one of them under its short name, and the window's
    theme. Each counts where it is named, called or not, since a function handed to a signal, a timer or
    the process's exit is called later; and the names a module gives the library, its pyplot, its style
    module, rcParams or one of those functions, by an import under another name or by an assignment from
    rcParams, count as the names they stand for. A read, plt.rcParams["axes.edgecolor"], is none of these;
    the engine reads the settings in many places. The scanner is checked on a snippet first, and the tree
    must hold these places and no other, so a walk that read nothing fails too."""
    snippet = ast.parse("\n".join([
        "import matplotlib",
        "import matplotlib.pyplot as plt",
        "from matplotlib import colors, rcParams",                                 #    names that only read
        'edge = plt.rcParams["axes.edgecolor"]',                                   #    a read
        'cycle = rcParams["axes.prop_cycle"].by_key()',                           #    a read, then a call on it
        'width, every = matplotlib.rcParams.get("lines.linewidth"), dict(matplotlib.rcParams)',
        'matplotlib.rcParams.update({"axes.edgecolor": "red"})',                   # 7
        'plt.rcParams["axes.edgecolor"] = "red"',                                  # 8
        'rcParams["lines.linewidth"] += 1',                                        # 9
        'del plt.rcParams["axes.edgecolor"]',                                      # 10
        'with matplotlib.rc_context({"axes.edgecolor": "red"}): pass',             # 11
        'plt.rc("lines", linewidth=2)',                                            # 12
        'plt.style.use("dark_background")',                                        # 13
        'with plt.style.context("ggplot"): pass',                                  # 14
        'plt.rcdefaults(); plt.switch_backend("QtAgg"); plt.ion(); plt.gray()',    # 15
        'matplotlib.use("Agg")',                                                   # 16
        "from matplotlib import rc",                                               # 17
        "self.rc(1); tool.use(2); sheet.style.update(3); style.install(app); image.set_cmap('gray')",
        "mpl_theme.apply_mpl_theme(); mpl_theme.install(appearance)",              # 19
        "appearance.theme_changed.connect(mpl_theme.apply_mpl_theme)",             # 20: named, called later
        "QTimer.singleShot(0, mpl_theme.apply_mpl_theme)",                         # 21
        "atexit.register(matplotlib.rcdefaults)",                                  # 22
        "from .mpl_theme import apply_mpl_theme as refresh",                       # 23
        'import matplotlib.style as mplstyle; mplstyle.use("fast")',               # 24: under names of its own
        "from matplotlib import rcParams; rcParams |= {}",                         # 25
        "from matplotlib import rc_context as figure_settings; figure_settings({})",  # 26
        'rc =matplotlib.rcParams; rc["axes.edgecolor"] = "k"',                    # 27
        "matplotlib.rcParams = {}",                                                # 28
        "from matplotlib.style import use",                                        # 29
        "from .mpl_theme import install",                                          # 30
        'backend = plt.rcParams._get("backend"); channel.ion(); channel.ioff()',   #    a read; a model's own
        "import matplotlib as mt; mt.interactive(True)",                           # 32
        "from matplotlib import pyplot as pp; pp.set_cmap('gray')",                # 33
        "from matplotlib import rcParams as table; table.update({})",              # 34
    ]))
    assert _figure_setting_writes(snippet) == [
        (7, "rcParams.update"), (8, "rcParams[...] ="), (9, "rcParams[...] ="), (10, "del rcParams[...]"),
        (11, "rc_context"), (12, "plt.rc"), (13, "style.use"), (14, "style.context"), (15, "plt.gray"),
        (15, "plt.ion"), (15, "rcdefaults"), (15, "switch_backend"), (16, "matplotlib.use"),
        (17, "matplotlib.rc"), (19, "apply_mpl_theme"), (19, "mpl_theme.install"), (20, "apply_mpl_theme"),
        (21, "apply_mpl_theme"), (22, "rcdefaults"), (23, "mpl_theme.apply_mpl_theme"), (24, "style.use"),
        (25, "rcParams |="), (26, "rc_context"), (27, "rcParams[...] ="), (28, "rcParams ="), (29, "style.use"),
        (30, "mpl_theme.install"), (32, "mt.interactive"), (33, "pp.set_cmap"),
        (34, "rcParams.update")], _figure_setting_writes(snippet)

    repo = Path(__file__).resolve().parents[1]
    found = {}
    for py in sorted(p for root in CODE_ROOTS for p in (repo / root).rglob("*.py")):
        writes = _figure_setting_writes(ast.parse(py.read_text(encoding="utf-8")))
        if writes:
            found[py.relative_to(repo).as_posix()] = [what for _line, what in writes]
    assert found == {
        "core/__main__.py": ["matplotlib.use"],                           # before any module that draws
        "core/gui/__main__.py": ["matplotlib.use"],
        "core/gui/app.py": ["mpl_theme.install"],                         # once, as the application is built
        "core/gui/mpl_theme.py": ["rcParams.update", "apply_mpl_theme"],
    }, ("the figure settings are written, or the window's theme is reached, somewhere else than where the "
        f"window or the tool starts; one thread's change reaches every other thread's figure: {found}")
