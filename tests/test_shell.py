"""The window's places -- the rail, ``go_to`` and the run's foot -- and Home.

Home is built as the window builds it, through the builders of tests/_fixtures.py, and handed what it states by a
function each test makes: a session is the window's own session class (tests/_window_helpers.py), and the
steps' states are the rules' own. The window's reading of its session, its run and the record store in use, and
what each of Home's places opens in the window, are tested on a whole window.
"""
import contextlib
import functools
import sys
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QKeySequence, QTextLayout
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from core.gui import chain, design, keys, record_words, this_computer
from core.gui.main_window import MainWindow
from core.gui.run.controller import controller
from core.gui.screens.home_screen import HomeFacts, HomeScreen, RecordRow
from core.gui.widgets.page import Columns, PageHead, Sentence
from core.gui.widgets.rule_table import StateCell, TextCell
from tests._fixtures import (build_part, build_run_host, build_step_page, build_window,
                             card_and_programs as _card_and_programs, install_config, out_of_memory, qt_app)
from tests._dialogs import all_asked, asked, choose
from tests._runs import (BUDGET as _BUDGET, ROTATED as _ROTATED, ROTATING as _ROTATING, RunText, StandIn,
                         a_worker_that_cannot_be_made, at as _at, epoch_line as _epoch, running, start_run,
                         training_spec as _training_spec, turn_until, writing as _writing)
from tests._window_helpers import (given as _given, in_front as _in_front, press as _press, session as _session,
                                   shown_off_screen as _shown_off_screen)
from tests._fixtures import hopf_listed

HEAD = ("Home", "What to do next, where your work stands, and what each part is for.")
FIRST_HEAD = ("What do you want to do?",
              "PRISM simulates models of the hair bundle, the motion sensor of the inner ear's hair cells, and infers "
              "a cell's model parameters from recordings. Nothing has been made yet.")
CHOICES = [("&Begin parameter inference", "Six steps, each needing the one before. It starts with choosing a model.",
            ("inference", "model")),
           ("Read what each part is for", "A short section per part.", ("help", None))]
PARTS = [(place.name, place.line) for place in keys.PARTS[1:]]
# The window's own way to the front, read as this file is loaded: in a test not marked for the real screen a guard
# stands in for it.
COME_TO_FRONT = MainWindow.come_to_front
# The taskbar's flash as its module defines it, read the same way: the guard of the requests made of Windows stands in
# for it.
FLASH = this_computer.flash


def _under_way():
    """A model chosen and a prior in use: the training is the step in hand."""
    return _session(draft=SimpleNamespace(model="NADROWSKI"), inf_prior=SimpleNamespace(name="retrain_prior"))


def _facts(session=None, records=(), run=None, has_runs=False, runs=()):
    """What Home is handed: the steps' states worked out from the session as the rules work them out, the run's
    status among them."""
    session = _session() if session is None else session
    place = run.place if run is not None and run.live else None
    live = place[1] if place is not None and place[0] == "inference" else None
    return HomeFacts(session, chain.step_states(session, live=live), run, tuple(records), has_runs, tuple(runs))


def _live(word="Training", name="", place=("inference", "training"), **more):
    """The status of a run live at ``place``, as the run's controller publishes it."""
    from core.gui.run.model import RunStatus
    return RunStatus(state="running", word=word, name=name, place=place, **more)


def _records():
    """Seven records of six kinds, made over two years, and one whose moment is not known."""
    at = lambda *when: datetime(*when, tzinfo=timezone.utc)
    return [RecordRow("prior", "p1", "retrain_prior", "prior", at(2025, 3, 1, 15, 29)),
            RecordRow("diagnostic", "d1", "retrain_band", "check", at(2025, 3, 1, 15, 30)),
            RecordRow("simulation", "s1", "Simulation set for retrain_prior", "simulation set", at(2025, 3, 2, 18, 46)),
            RecordRow("posterior", "q1", "an_old_posterior", "posterior", at(2024, 1, 5, 9, 0)),
            RecordRow("inference", "i1", "infer_7", "inference result", at(2025, 3, 3, 11, 2)),
            RecordRow("calibration", "c1", "Unnamed calibration, 3 Mar 2025, 14:02", "calibration", None),
            RecordRow("observation", "o1", "cell_7", "observation", at(2025, 2, 20, 8, 5))]


def _home(facts):
    """Home, handed ``facts`` each time it reads."""
    return build_part(HomeScreen, read=lambda: facts)


def _cells(table):
    """A table's rows as its cells hold them: a text's words, a state's marker and word."""
    model = table.view.model()
    return [[(cell.kind, cell.word) if isinstance(cell, StateCell) else cell.text
             for cell in (model.index(row, column).data(Qt.UserRole) for column in range(model.columnCount()))]
            for row in range(model.rowCount())]


def _titles(table):
    model = table.view.model()
    return [model.headerData(column, Qt.Horizontal) for column in range(model.columnCount())]


def _shown(home, widget):
    return widget.isVisibleTo(home)


def _laid_out(home, width=1080, height=820):
    """Home at a size, laid out and drawn once, as a page of the window is."""
    home.resize(width, height)
    home.grab()


def _drawn_lines(monkeypatch, table):
    """What a table draws in lines, read from its painting: for each cell set in lines, the words of each of its
    lines as they were handed in, and the widest line's width."""
    drawn, kept = [], QTextLayout.draw

    def draw(layout, painter, *told):
        laid, found = layout.text(), [layout.lineAt(n) for n in range(layout.lineCount())]
        drawn.append(([laid[line.textStart():line.textStart() + line.textLength()].replace(chr(0x200B), "")
                       for line in found], max(line.naturalTextWidth() for line in found)))
        return kept(layout, painter, *told)

    with monkeypatch.context() as patch:
        patch.setattr(QTextLayout, "draw", draw)
        table.grab()
    return drawn


def _summary(kind, ident, name, created, parents=None):
    """One record as the store's listing gives it, with what the window reads of it."""
    return SimpleNamespace(kind=kind, id=ident, name=name, created=created, reason=None, parents=parents or {},
                           study=None)


def _stand_in_store(listed):
    """A store whose listing gives the records handed in for each kind, and none of any other kind."""
    return SimpleNamespace(list=lambda kind: list(listed.get(kind, ())))


_LIVE = ("and no other run can start until it ends. You can still move around and read results. Keep PRISM open; "
         "you can minimise it.")


def _on_the_runs_clock(tmp_path, start=None):
    """The process's run controller, its clock (from Thu 8 Oct, 19:02:11, unless ``start`` is handed) and its folder
    of runs this test's own; the end of the test puts both back. The controller and the clock."""
    from tests._runs import Clock
    clock = Clock(start or _at(8, 19, 2, 11))
    held = controller()
    held.use_clock(clock)
    held.use_folder(tmp_path / "runs")
    return held, clock


def _foot(window):
    """What the window's foot shows: its marker, its title, its words, and whether it is a button."""
    foot = window.shell.rail.foot
    return foot._marker, foot._title, foot._words, foot.is_button()


def _clocks_started(monkeypatch) -> list:
    """Every timer started from the window's own files -- the window, the shell and the rail -- from now to the
    test's end, each a timer of the toolkit (whatever its parent) or an object whose own timer was started: the start
    is noted where it is made, as the launch test notes the starts it watches."""
    import sys
    from pathlib import Path
    from PySide6.QtCore import QObject, QTimer
    own = ("core/gui/main_window.py", "core/gui/screens/shell.py", "core/gui/widgets/rail.py")
    started, start, start_timer = [], QTimer.start, QObject.startTimer

    def by_the_window() -> bool:
        return Path(sys._getframe(2).f_code.co_filename).as_posix().endswith(own)

    def started_timer(timer, *args):
        if by_the_window():
            started.append(timer)
        return start(timer, *args)

    def started_by(timed, *args, **kwargs):
        if by_the_window():
            started.append(timed)
        return start_timer(timed, *args, **kwargs)

    monkeypatch.setattr(QTimer, "start", started_timer)
    monkeypatch.setattr(QObject, "startTimer", started_by)
    return started


def _repeating(started) -> list:
    """Of the timers ``_clocks_started`` noted, those that repeat: every one but a timer of a single shot."""
    from PySide6.QtCore import QTimer
    return [timer for timer in started if not isinstance(timer, QTimer) or not timer.isSingleShot()]


def _ended_history(folder, run, records_root, **changed):
    """A training's history file in ``folder``, as the window wrote it at the training's end: stopped on Sun 11 Oct
    at 12:31 during its fit, its 20,480,000 simulations kept and its training kept up to epoch 62, its end not yet
    seen; ``changed`` sets any field. The file's path."""
    from core.gui.panels.inference.base import TRAINING_STAGES
    from core.gui.run import history
    ended = _at(11, 12, 31)
    record = {"id": run, "word": "Training", "name": "retrain_3", "place": ["inference", "training"],
              "records_root": str(records_root), "started": _at(8, 19, 2, 11), "ended": ended, "outcome": "stopped",
              "stage": "Fitting", "acknowledged": False,
              "stages": [[stage.name, list(stage.begins), stage.counts] for stage in TRAINING_STAGES],
              "tries": [{"started": _at(8, 19, 2, 11), "ended": ended, "outcome": "stopped", "batches_after": 10_000}],
              "simulation_set": {"folder": "eda5c2a1e468", "batches": 10_000, "at_end": 10_000, "per_batch": 2_048},
              "fit": {"epochs": 62, "best_epoch": 60, "simulations": 20_480_000, "kept_id": "k1", "passes": 62}}
    record.update(changed)
    return history.write(folder, record)


def test_home_with_nothing_on_disk_opens_on_what_do_you_want_to_do():
    """On a computer where nothing has been made yet (no record, no run, no model chosen) Home opens on what a
    person may do first. Its head asks the question and says what PRISM is; two buttons stand in their order,
    each with its sentence beside it, the first the main one; the parts of PRISM are listed, each with its line,
    and the latest records say there are none, with no way to all records. There is no next step and no table of
    the steps."""
    home = _home(_facts())
    for button in home.choices:              # as tall as the look's sheet makes a button, which no suite applies
        button.setMinimumHeight(design.scaled(design.SIZE["button_h"]))
    _laid_out(home)
    head = home.findChild(PageHead)
    assert home.is_first_time()
    assert (head.title.text(), head.sentence.plain_text()) == FIRST_HEAD and _shown(home, head.sentence)
    assert [button.text() for button in home.choices] == [words for words, _sentence, _place in CHOICES]
    assert [_shown(home, button) for button in home.choices] == [True] * 2
    assert [button.property("cls") for button in home.choices] == ["primary", None]
    tops = [button.mapTo(home, button.rect().topLeft()).y() for button in home.choices]
    assert tops == sorted(tops) and len(set(tops)) == 2, "the two buttons stand one under another, in their order"
    sentences = {label.plain_text(): label for label in home.findChildren(Sentence) if _shown(home, label)}
    for button, (_words, sentence, _place) in zip(home.choices, CHOICES):
        beside = sentences[sentence]
        middle = lambda widget: widget.mapTo(home, widget.rect().center()).y()
        assert abs(middle(beside) - middle(button)) <= 1, sentence
        assert beside.mapTo(home, beside.rect().topLeft()).x() > button.mapTo(home, button.rect().topRight()).x()
    assert _titles(home.parts_table) == ["Part", "What it is for"] and _cells(home.parts_table) == [
        [name, line] for name, line in PARTS]
    assert _shown(home, home.parts_table)
    assert _shown(home, sentences["No records yet."]) and not _shown(home, home.records_table)
    assert [button.text() for button in home.findChildren(QPushButton) if _shown(home, button)
            and button not in home.choices] == [], "a way to all records, or another button, stands on the page"
    assert not _shown(home, home.steps_table) and not _shown(home, home.next_heading)


def test_home_mid_project_states_the_one_next_step_and_where_each_step_stands(monkeypatch):
    """With work under way Home states, under its head, the one next step: its heading, its sentence when it has
    one, and the main button that opens it. The table of the six steps gives each step's number and name, its
    marker and state word, and what it holds or waits for, in full. The parts are listed as on the first opening,
    and the five newest records of every kind, newest first, each with its label, its kind and when it was made;
    one whose moment is not known comes last. All records are a link away. While a run is live the next step is
    to let it end, and its button goes to the place the run is in."""
    home = _home(_facts(_under_way(), _records()))
    _laid_out(home)
    head = home.findChild(PageHead)
    assert not home.is_first_time()
    assert (head.title.text(), head.sentence.plain_text()) == HEAD
    assert not any(_shown(home, button) for button in home.choices)
    assert home.next_heading.label.text() == "Next: start a training"
    sentences = {label.plain_text(): label for label in home.findChildren(Sentence) if _shown(home, label)}
    assert "The Training page says what it will cost before it starts." in sentences
    assert (home.next_button.text(), home.next_button.property("cls")) == ("&Set up training", "primary")
    assert _shown(home, home.next_button) and _shown(home, home.steps_table)
    assert _titles(home.steps_table) == ["Step", "State", "Holds or waits for"]
    assert _cells(home.steps_table) == [
        ["1 Model and options", ("done", "Done"), "Nadrowski"],
        ["2 Prior", ("done", "Done"), "retrain_prior"],
        ["3 Training", ("now", "Now"), "Setting up"],
        ["4 Checks", ("later", "To come"), "Needs a posterior"],
        ["5 Inference", ("later", "To come"), "Needs a posterior"],
        ["6 Narrowing round", ("later", "To come"), "Needs a posterior"]]
    model = home.steps_table.view.model()
    assert all(model.index(row, 2).data(Qt.UserRole).wrap for row in range(6)), "a step's detail is cut"
    assert _cells(home.parts_table) == [[name, line] for name, line in PARTS]
    assert _titles(home.records_table) == ["Name", "Kind", "Made"]
    assert _cells(home.records_table) == [
        ["infer_7", "Inference result", "3 Mar 2025, 11:02"],
        ["Simulation set for retrain_prior", "Simulation set", "2 Mar 2025, 18:46"],
        ["retrain_band", "Check", "1 Mar 2025, 15:30"],
        ["retrain_prior", "Prior", "1 Mar 2025, 15:29"],
        ["cell_7", "Observation", "20 Feb 2025, 08:05"]]
    assert _shown(home, home.records_table) and "No records yet." not in sentences
    links = [button for button in home.findChildren(QPushButton) if button.text() == "All records"]
    assert len(links) == 1 and _shown(home, links[0]) and links[0].property("cls") == "link"
    recent = datetime.now(timezone.utc) - timedelta(days=1)
    home = _home(_facts(_under_way(), [RecordRow("prior", "p2", "today_prior", "prior", recent)]))
    assert _cells(home.records_table) == [["today_prior", "Prior", design.date_text(recent, datetime.now(timezone.utc))]]
    assert _cells(home.records_table)[0][2].split(" ")[0] in design.WEEKDAYS, "a record of yesterday has its weekday"
    home = _home(_facts(_session(draft=SimpleNamespace(model="HOPF"))))
    assert (home.next_heading.label.text(), home.next_button.text()) == ("Next: build or load a prior", "&Open Prior")
    assert not [label for label in home.findChildren(Sentence) if _shown(home, label)
                and label.plain_text() not in (HEAD[1], "No records yet.")], "a next step with no sentence shows one"
    home = _home(_facts(_under_way(), run=_live("Check", "calibration_a", ("inference", "checks"))))
    assert home.next_heading.label.text() == "Next: nothing until the check ends"
    sentences = [label.plain_text() for label in home.findChildren(Sentence) if _shown(home, label)]
    assert ("Check calibration_a is running, and no other run can start until it ends. You can still move around and "
            "read results. Keep PRISM open; you can minimise it.") in sentences
    assert home.next_button.text() == "&Go to the run"
    long_name = "nadrowski_master_tier1_prior_2026_10_05"           # a record's name: one word, however long
    home = _home(_facts(_session(draft=SimpleNamespace(model="BP"), inf_prior=SimpleNamespace(name=long_name))))
    _laid_out(home)
    view = home.steps_table.view
    (laid, widest), = [(lines, widest) for lines, widest in _drawn_lines(monkeypatch, home.steps_table)
                       if "".join(lines) == long_name]
    assert _cells(home.steps_table)[1][2] == long_name, "a step's detail is not in full"
    assert len(laid) > 1 and widest <= view.columnWidth(2) and view.rowHeight(1) > view.rowHeight(0), (
        "a step's detail is cut where it is drawn", laid, widest, view.columnWidth(2))
    measured = _home(_facts(_under_way(), [RecordRow("fit", "k2", "kept_round", "unfinished narrowing-round training",
                                                     datetime(2025, 3, 3, 11, 2, tzinfo=timezone.utc))]))
    _laid_out(measured)
    drawn = _drawn_lines(monkeypatch, measured.records_table)
    assert ([lines for lines, _widest in drawn], measured.records_table.view.rowHeight(0)) == (
        [["Unfinished narrowing-", "round training"]], 50), "a record's kind word is cut"


def test_a_row_of_home_opens_its_place_on_a_click_enter_or_space():
    """A row of each of Home's three tables opens its place: a step of parameter inference, a part, or the records
    of a record's kind. It opens on one click, on Enter and on Space, the pointer is a pointing hand over the
    rows and not over their titles, and the row is not left selected behind it. A key with no row under the
    keyboard opens nothing, and the keys that move along a table still move along it. The main button opens the
    next step's place, the link all records, and each of the first opening's buttons its own."""
    home = _home(_facts(_under_way(), _records()))
    _laid_out(home)
    heard = []
    home.navigate.connect(lambda part, page: heard.append((part, page)))
    view = home.steps_table.view
    for key in (Qt.Key_Return, Qt.Key_Space):
        QTest.keyClick(view, key)
    assert heard == [], "a key opened a row though the keyboard is on none"
    for table, row, place in ((home.steps_table, 2, ("inference", "training")),
                              (home.parts_table, 1, ("records", None)),
                              (home.parts_table, 4, ("help", None)),
                              (home.records_table, 1, ("records", "simulation"))):
        view = table.view
        assert view.viewport().cursor().shape() == Qt.PointingHandCursor
        QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier,
                         view.visualRect(view.model().index(row, 0)).center())
        assert heard == [place] and table.selected_row() is None, (row, place)
        view.setCurrentIndex(view.model().index(row, 1))
        for key in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            QTest.keyClick(view, key)
        assert heard == [place] * 4 and table.selected_row() is None, (row, place)
        heard.clear()
    home.next_button.click()
    link, = [button for button in home.findChildren(QPushButton) if button.text() == "All records"]
    link.click()
    assert heard == [("inference", "training"), ("records", None)]
    assert link.cursor().shape() == Qt.PointingHandCursor
    heard.clear()
    for table in (home.steps_table, home.parts_table, home.records_table):
        view = table.view
        view.setCurrentIndex(view.model().index(0, 0))
        QTest.keyClick(view, Qt.Key_Down)
        QTest.keyClick(view, Qt.Key_Down)
        assert (view.currentIndex().row(), heard) == (2, []), "a key that moves along a table was taken by Home"
        assert view.horizontalHeader().cursor().shape() != Qt.PointingHandCursor, "a hand over the titles"
    first = _home(_facts())
    first.navigate.connect(lambda part, page: heard.append((part, page)))
    for button in first.choices:
        button.click()
    assert heard == [place for _words, _sentence, place in CHOICES]


def test_home_reads_again_when_shown_and_only_then():
    """Home reads what it states once when it is built. Marked to read again, or told to while it is hidden, it
    reads nothing until it is next shown, and then once; shown again with nothing marked, it reads nothing. Told to
    while it is shown, it reads at once. What it shows is what it read last."""
    told = [_facts(), _facts(_under_way())]
    reads = []

    def read():
        reads.append(len(reads))
        return told[min(len(reads), len(told)) - 1]

    home = build_part(HomeScreen, read=read)
    assert len(reads) == 1 and home.is_first_time()
    home.mark_stale()
    home.refresh()
    assert len(reads) == 1 and home.is_first_time(), "Home read while it was hidden"
    home.setAttribute(Qt.WA_DontShowOnScreen)
    try:
        home.show()
        assert len(reads) == 2 and not home.is_first_time()
        home.hide()
        home.show()
        assert len(reads) == 2, "Home read again at a show with nothing marked"
        home.refresh()
        assert len(reads) == 3
        home.mark_stale()
        assert len(reads) == 3, "marked while shown, Home read at once"
        home.hide()
        home.show()
        assert len(reads) == 4
    finally:
        home.hide()


def test_a_refresh_that_changes_nothing_keeps_the_keyboards_row():
    """A table of Home is filled again only when its rows have changed. A person moving down a table with the keys
    keeps their row, and its selection, through every reading that changes nothing in that table; a table whose
    rows change is filled again, and nothing in it is then selected."""
    told = [_facts(_under_way(), _records())]
    home = build_part(HomeScreen, read=lambda: told[0])
    home.setAttribute(Qt.WA_DontShowOnScreen)
    try:
        home.show()
        home.steps_table.select_row(3)
        home.parts_table.select_row(4)
        home.records_table.select_row(2)
        home.refresh()
        assert [table.selected_row() for table in (home.steps_table, home.parts_table, home.records_table)] == [3, 4, 2]
        assert home.steps_table.view.currentIndex().row() == 3
        held = _under_way()
        told[0] = _facts(_session(draft=held.draft, inf_prior=held.inf_prior, posterior=SimpleNamespace(name="q")),
                         _records())
        home.refresh()
        assert home.steps_table.selected_row() is None and home.steps_table.view.currentIndex().row() == -1
        assert [home.parts_table.selected_row(), home.records_table.selected_row()] == [4, 2]
    finally:
        home.hide()


def test_homes_columns_stack_on_a_narrow_page():
    """The table of the steps stands beside the parts and the records while the page has room for two columns,
    and above them when it has not: the middle of the page hands its width on to the two columns. The page's
    padding, the room the middle keeps for a focus ring, its scroll bar and the gap beside it are taken off the
    page's width first."""
    home = _home(_facts(_under_way(), _records()))
    columns = home.findChild(Columns)
    left, _top, right, _bottom = design.SIZE["page_pad"]     # the ring's room comes off the padding and is kept
    edge = design.scaled(left) + design.scaled(right) + design.SIZE["scroll_bar"] + design.SIZE["scroll_gap"]
    _laid_out(home, 940 + edge, 800)
    assert not columns.stacked()
    left = home.steps_table.mapTo(home, home.steps_table.rect().topLeft())
    right = home.parts_table.mapTo(home, home.parts_table.rect().topLeft())
    assert left.x() < right.x() and left.y() == right.y(), "the steps are not beside the parts"
    _laid_out(home, 940 + edge - 1, 800)
    assert columns.stacked()
    left = home.steps_table.mapTo(home, home.steps_table.rect().topLeft())
    right = home.parts_table.mapTo(home, home.parts_table.rect().topLeft())
    assert left.x() == right.x() and left.y() < right.y(), "the steps are not above the parts"


def test_home_takes_the_form_of_a_low_window_and_gives_it_back():
    """Told that the window is low, Home takes the page's small form and its head drops its sentence; told that it
    is not, Home takes its usual form again."""
    home = _home(_facts(_under_way(), _records()))
    head = home.findChild(PageHead)
    home.set_small(True)
    assert home.page.is_small() and head.sentence.isHidden(), "Home kept its usual form in a low window"
    home.set_small(False)
    assert not home.page.is_small() and not head.sentence.isHidden()


def test_home_keeps_one_main_button_and_its_access_key():
    """On each of Home's pages one button is the main one, of the main button's class, and it has an access key on
    its first letter; no other button on the page has one. It is where the keyboard starts on the page, and it
    opens a place and starts nothing."""
    for facts, words, key in ((_facts(), "&Begin parameter inference", "Alt+B"),
                              (_facts(_under_way(), _records()), "&Set up training", "Alt+S"),
                              (_facts(_under_way(), run=_live("Check", place=("inference", "checks"))),
                               "&Go to the run", "Alt+G")):
        home = _home(facts)
        shown = [button for button in home.findChildren(QPushButton) if _shown(home, button)]
        main = [button for button in shown if button.property("cls") == "primary"]
        assert [button.text() for button in main] == [words] and home.first_focus() is main[0]
        assert QKeySequence.mnemonic(main[0].text()).toString() == key
        assert [button.text() for button in shown if "&" in button.text()] == [words]


def test_the_window_reads_for_home_its_session_its_run_and_every_record_of_the_store_in_use(tmp_path):
    """What the window hands Home: the inference screen's session and its six steps, once the screen is built, the
    run's status, live with its place while a run is live (the step whose run it is then reads "Now"), and every
    record of the store in use that has a manifest, of every kind, each with its label, the word for its kind and
    the moment it was made, in local time. A simulation set is called by the prior it was simulated for, or said to
    have lost it. A folder with no manifest is no record. A store with no record and nothing chosen opens Home on
    its first opening."""
    from core.artifacts import KIND_DIRS, ArtifactStore, use_store, write_simulation_manifest
    from core.SBI.training_checkpoint import identity_digest
    from tests._fixtures import build_browse_store
    qt_app()
    with use_store(ArtifactStore(tmp_path / "empty")):
        assert build_window().part("home").is_first_time()
    ids = build_browse_store(tmp_path / "Artifacts")
    store = ArtifactStore(tmp_path / "Artifacts")
    identity = {"format": "training-rows/2", "prior_fingerprint": "e" * 16, "n_runs": 2, "truncation": None}
    held = write_simulation_manifest(store.kind_dir("simulation") / identity_digest(identity), identity,
                                     parents={"prior": ids["prior"]}, batches_done=1)
    with use_store(store):
        window = build_window()
        inference = window.part("inference")
        facts = window._home_facts()
        assert facts.session is inference.session and facts.run == controller().status and not facts.run.live
        assert facts.states == chain.step_states(inference.session) and not facts.has_runs
        rows = {(row.kind, row.id): row for row in facts.records}
        wanted = {(kind, ids[kind]) for kind in KIND_DIRS} | {("simulation", held.id)}
        assert set(rows) == wanted and len(facts.records) == len(wanted)
        for kind in KIND_DIRS:
            summary, = [one for one in store.list(kind) if one.id == ids[kind]]
            made = datetime.fromisoformat(summary.created).astimezone()
            row = rows[(kind, ids[kind])]
            label = ("Simulation set for a prior that is no longer here" if kind == "simulation" else
                     record_words.record_label("fit", "", made) if kind == "fit" else f"browse_{kind}")
            assert (row.label, row.kind_word, row.made, row.made.utcoffset()) == (
                label, record_words.kind_word(kind), made, made.utcoffset())
        assert rows[("simulation", held.id)].label == "Simulation set for browse_prior"
        assert not window.part("home").is_first_time()
        with running(window.part("inference").posterior_panel):
            live = window._home_facts()
            assert (live.run.place, live.run.live) == (("inference", "training"), True)
            assert (live.states[2].marker, live.states[2].word, live.states[2].detail) == ("now", "Now", "Running")
        assert not window._home_facts().run.live


def test_a_simulation_set_for_an_unnamed_prior_names_it_in_small_letters():
    """A simulation set is called by the prior it was simulated for. A prior with no name is called by its kind and
    the moment it was made, and inside the set's label those words begin with a small letter; a prior's name is
    kept as it was written."""
    from core.gui import main_window
    priors = [_summary("prior", "p1", "", "2026-10-03T14:02:00+05:45"),
              _summary("prior", "p2", "Retrain_prior", "2026-10-03T14:02:00+05:45")]
    made = datetime.fromisoformat(priors[0].created).astimezone()
    rows = main_window._home_records(_stand_in_store({"prior": priors, "simulation": [
        _summary("simulation", "s1", "", "2026-10-03T15:00:00+05:45", {"prior": "p1"}),
        _summary("simulation", "s2", "", "2026-10-03T15:00:00+05:45", {"prior": "p2"})]}))
    labels = {row.id: row.label for row in rows}
    assert (labels["s1"], labels["s2"]) == (f"Simulation set for unnamed prior, {design.date_text(made)}",
                                            "Simulation set for Retrain_prior")


def test_homes_records_name_an_unnamed_record_in_local_time_and_leave_out_what_cannot_be_read():
    """The window lists for Home what it can read of the store in use, and nothing it cannot read keeps the window
    from opening: an unnamed record is labelled with the moment it was made in local time, as the Made column
    writes it, whatever zone its manifest was written in; a moment that cannot be read leaves the date out; a kind
    whose folder cannot be listed is left out. Home lists a record whose moment is not known last, with no date."""
    from core.artifacts import StoreError
    from core.gui import main_window
    dated = _summary("calibration", "c1", "", "2026-10-03T14:02:00+05:45")
    made = datetime.fromisoformat(dated.created).astimezone()
    named = ("c1", f"Unnamed calibration, {design.date_text(made)}", made)
    rows = main_window._home_records(_stand_in_store({"calibration": [dated]}))
    assert [(row.id, row.label, row.made) for row in rows] == [named], "an unnamed record dated in another zone"

    def listed(kind):
        if kind == "posterior":
            raise PermissionError("Access is denied")
        if kind == "prior":
            raise StoreError("unreadable")
        return {"calibration": [dated, _summary("calibration", "c2", "", "not a date")]}.get(kind, [])

    rows = main_window._home_records(SimpleNamespace(list=listed))
    assert [(row.id, row.label, row.made) for row in rows] == [named, ("c2", "Unnamed calibration", None)]
    home = _home(_facts(_under_way(), [RecordRow("calibration", "c2", "Unnamed calibration", "calibration", None),
                                       _records()[0]]))
    assert _cells(home.records_table) == [["retrain_prior", "Prior", "1 Mar 2025, 15:29"],
                                          ["Unnamed calibration", "Calibration", ""]]


def test_home_opens_each_part_step_and_kind_through_go_to(tmp_path):
    """Each place Home asks for is opened by ``go_to``: a part its own page (Help the help, Your own models their
    list), a step its page, one that cannot start yet too, and a record's kind the records at that kind. Home reads again each time it is opened,
    and while it is shown when the steps' states are worked out again, when a run starts or ends and when its end is
    seen; never on its own."""
    from core.artifacts import ArtifactStore, use_store
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.session import SbiSession
    qt_app()
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        window = build_window()
        home, stack = window.part("home"), window.shell.stack
        for part in ("inference", "records", "settings", "help", "models"):
            home.navigate.emit(part, None)
            assert stack.currentWidget() is window.part(part), part
            home.navigate.emit("home", None)
            assert stack.currentWidget() is home
        assert window.part("models").current_page() == "list"
        home.navigate.emit("records", "posterior")
        assert (window.current_place(), window.part("records").kind()) == (("records", None), "posterior")
        home.navigate.emit("inference", "infer")
        assert window.current_place() == ("inference", "infer"), "a step that cannot start yet did not open"
        window.part("inference").session = SbiSession(draft=object(), cfg=object(), inf_prior=object(),
                                                     posterior=object())
        window.part("inference").refresh_gates()
        for step in keys.STEPS:
            home.navigate.emit("inference", step.key)
            assert window.current_place() == ("inference", step.key)
        window.part("inference").session = SbiSession()
        window.part("inference").refresh_gates()
        home.navigate.emit("home", None)
        window.setAttribute(Qt.WA_DontShowOnScreen)
        try:
            window.show()
            assert home.is_first_time()
            window.part("inference").session = SbiSession(draft=SimpleNamespace(model="NADROWSKI"))
            assert home.is_first_time(), "Home read while it was shown and nothing told it to"
            window.part("inference").refresh_gates()
            assert not home.is_first_time() and home.next_heading.label.text() == "Next: build or load a prior"
            home.navigate.emit("records", None)
            window.part("inference").session = SbiSession(draft=SimpleNamespace(model="NADROWSKI"),
                                                         inf_prior=SimpleNamespace(name="p"))
            window.part("inference").refresh_gates()
            assert home.next_heading.label.text() == "Next: build or load a prior", "Home read while hidden"
            home.navigate.emit("home", None)
            assert home.next_heading.label.text() == "Next: start a training", (
                "Home stated what it read when it was left")
            with running(window.panel(InferPanel)):
                assert home.next_heading.label.text() == "Next: nothing until the training ends"
            assert home.next_heading.label.text() == "Next: see the training", "Home did not read as the run ended"
            controller().acknowledge(controller().status.run)
            assert home.next_heading.label.text() == "Next: start a training", "Home did not read as the end was seen"
        finally:
            window.hide()


def test_in_the_window_home_reads_nothing_while_another_place_is_shown(tmp_path, monkeypatch):
    """In the window Home reads nothing while the window is not shown, nothing as another place is opened, nothing
    while another place is shown and a run starts or ends, and nothing at a move between two other places; opened
    again, it reads once."""
    from core.artifacts import ArtifactStore, use_store
    from core.gui import main_window
    from core.gui.panels.inference_tabs import InferPanel
    qt_app()
    reads, read = [], main_window._home_records
    monkeypatch.setattr(main_window, "_home_records", lambda store: (reads.append(store), read(store))[1])

    def run_starts_and_ends():
        """The number of readings as a run starts, and when it has ended."""
        with running(panel):
            started = len(reads)
        return started, len(reads)

    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        window = build_window()
        home, panel = window.part("home"), window.panel(InferPanel)
        assert len(reads) == 1, "Home did not read as it was built"
        assert run_starts_and_ends() == (1, 1), "Home read while the window was not shown"
        window.setAttribute(Qt.WA_DontShowOnScreen)
        try:
            window.show()
            assert len(reads) == 2, "Home marked to read again did not read when it was shown"
            home.navigate.emit("settings", None)
            assert len(reads) == 2, "Home read as another place was opened"
            assert run_starts_and_ends() == (2, 2), "Home read while another place was shown"
            home.navigate.emit("help", None)
            assert len(reads) == 2, "Home read at a move between two other places"
            home.navigate.emit("home", None)
            assert len(reads) == 3, "Home opened again did not read once"
        finally:
            window.hide()


def test_homes_next_step_follows_the_run():
    """Home's next step follows the run's status, the first that holds: a live run that needs someone (its reason,
    and "See why" goes to it); a live run (nothing until it ends, while it runs, stops or waits to be tried again, and
    "Go to the run" goes to it); an end nobody has seen (how and when it ended and what it kept, and the button opens
    the run's page: "See the result" for a finished run, "Go to the run" for a stopped one, "See what happened" for a
    failure or a run not seen to end); then the ordinary next step, once that end has been seen. Home never offers
    to continue a run from its batch."""
    from dataclasses import replace
    from core.gui.run.model import IDLE, RunStatus
    place, run = ("inference", "training"), "20261008T190211-training"
    live = _live(name="retrain_3")
    said = "Training was stopped on Sun 11 Oct, 12:31, during simulation. Nothing was simulated."
    ended = RunStatus(state="ended", word="Training", name="retrain_3", run=run, place=place, outcome="stopped",
                      sentence=said)
    ordinary = ("Next: start a training", "The Training page says what it will cost before it starts.",
                "&Set up training", ("navigate", place))
    cases = [
        (replace(live, needs_you="Nothing has been heard from the run for 10 minutes."), (
            "Next: look at the training", "Nothing has been heard from the run for 10 minutes.", "&See why",
            ("navigate", place))),
        (live, ("Next: nothing until the training ends", f"Training retrain_3 is running, {_LIVE}", "&Go to the run",
                ("navigate", place))),
        (replace(live, state="stopping", stop_requested=True), (
            "Next: nothing until the training ends", f"Training retrain_3 is stopping, {_LIVE}", "&Go to the run",
            ("navigate", place))),
        (replace(live, state="retrying"), (
            "Next: nothing until the training ends", f"Training retrain_3 is waiting to try again, {_LIVE}",
            "&Go to the run", ("navigate", place))),
        (replace(ended, outcome="finished"), ("Next: see the training", said, "&See the result", ("open_run", run))),
        (ended, ("Next: see what happened to the training", said, "&Go to the run", ("open_run", run))),
        (replace(ended, outcome="failed"), (
            "Next: see what happened to the training", said, "&See what happened", ("open_run", run))),
        (replace(ended, state="not_seen", outcome="not seen to end"), (
            "Next: see what happened to the training", said, "&See what happened", ("open_run", run))),
        (replace(ended, acknowledged=True), ordinary),
        (IDLE, ordinary),
    ]
    for status, (heading, sentence, button, opened) in cases:
        home = _home(_facts(_under_way(), run=status))
        heard = []
        home.navigate.connect(lambda part, page: heard.append(("navigate", (part, page))))
        home.open_run.connect(lambda ran: heard.append(("open_run", ran)))
        sentences = [label.plain_text() for label in home.findChildren(Sentence) if _shown(home, label)]
        assert (home.next_heading.label.text(), sentence in sentences, home.next_button.text()) == (
            heading, True, button), (status, sentences)
        home.next_button.click()
        assert heard == [opened], (status, heard)
        offers = [shown.text() for shown in home.findChildren(QPushButton) if _shown(home, shown)]
        assert not [words for words in offers if "Continue" in words or "Resume" in words], offers


def test_home_lists_the_last_runs_and_opens_one_in_its_past_view(tmp_path):
    """Home lists the three latest runs of the records folder in use, newest first: the run's word and name, when it
    started and when it ended, as a date is written, and how it ended, by its marker and its word. A row opens the
    run's place, its page drawn in its past view from the run's two files alone: its stages as its history names
    them, read again from its text, its sentence how and when it ended and what it kept, and its full text the
    file's."""
    from core.artifacts import ArtifactStore, use_store
    from core.gui.run import history
    qt_app()
    held, _clock = _on_the_runs_clock(tmp_path, _at(12, 9, 0))
    root, folder = tmp_path / "Artifacts", tmp_path / "runs"
    with use_store(ArtifactStore(root)):
        _ended_history(folder, "20261001T120000-training", root, outcome="finished", acknowledged=True,
                       started=_at(1, 12, 0), ended=_at(2, 12, 0))
        history.write(folder, {"id": "20261002T120000-measurement", "word": "Measurement", "name": "cell_a",
                               "place": ["temperature", "one_cell"], "records_root": str(root),
                               "started": _at(2, 12, 0), "ended": _at(2, 13, 0), "outcome": "stopped",
                               "acknowledged": True})
        _ended_history(folder, "20261003T120000-training", root, outcome="failed", acknowledged=True,
                       started=_at(3, 12, 0), ended=_at(3, 14, 0), failure={"type": "RuntimeError",
                                                                             "message": "the run broke"})
        newest = "20261004T120000-training"
        _ended_history(folder, newest, root, acknowledged=True, started=_at(4, 12, 0), ended=_at(11, 12, 31),
                       stage="Simulation", fit=None, tries=[{"ended": _at(11, 12, 31), "batches_after": 6_150}])
        lines = ["2026-10-04 12:00:00 info " + _BUDGET, "2026-10-04 12:00:01 info " + _ROTATING,
                 "2026-10-04 12:00:02 info " + _ROTATED, "2026-10-04 12:00:03 info " + _writing(folder)]
        (folder / f"{newest}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        _ended_history(folder, "20261005T120000-training", tmp_path / "elsewhere", acknowledged=True,
                       started=_at(5, 12, 0))
        window = build_window()
        home = window.part("home")

        def now(moment):
            return design.date_text(moment.astimezone(), datetime.now(timezone.utc).astimezone())

        assert _titles(home.runs_table) == ["Run", "Started", "Ended", "How it ended"]
        assert _cells(home.runs_table) == [
            ["Training retrain_3", now(_at(4, 12, 0)), now(_at(11, 12, 31)), ("half", "Stopped")],
            ["Training retrain_3", now(_at(3, 12, 0)), now(_at(3, 14, 0)), ("err", "Failed")],
            ["Measurement cell_a", now(_at(2, 12, 0)), now(_at(2, 13, 0)), ("half", "Stopped")]]
        view = home.runs_table.view
        QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier,
                         view.visualRect(view.model().index(0, 0)).center())
        host = window.part("inference").posterior_panel
        page = host.past_view
        assert (window.current_place(), host.results.currentWidget() is page, page.mode) == (
            ("inference", "training"), True, "past")
        assert page.sentence.text() == ("Training was stopped on Sun 11 Oct, 12:31, during simulation. The 6,150 "
                                        "batches simulated so far are kept; you can continue from batch 6,150.")
        assert [(name, marker) for name, marker, _words in page.stage_line.words()] == [
            ("Rotation", "done"), ("Simulation", "half"), ("Fitting", "later"), ("Saving", "later")]
        assert page.full_text.lines()[-len(lines):] == [line[20:].partition(" ")[2] for line in lines]


def test_an_old_run_of_a_place_this_window_no_longer_has_is_listed_and_opens_nothing(tmp_path, monkeypatch, caplog):
    """A run an earlier PRISM made at a place this window no longer has -- a measurement of the effective
    temperature, a sweep study, the reduction map, a live simulation -- stays in Home's "Last runs" in the words its
    history holds. A press of its row raises nothing and moves nothing: the window's log says that the run's page no
    longer exists, and an end of it nobody had seen is taken as seen, so that it is not said again."""
    import logging
    from core.artifacts import ArtifactStore, use_store
    from core.gui import main_window
    from core.gui.run import history
    from core.gui.screens import home_screen
    qt_app()
    raised = []
    monkeypatch.setattr(sys, "excepthook", lambda kind, error, trace: raised.append(f"{kind.__name__}: {error}"))
    monkeypatch.setattr(main_window, "LAST_RUNS", 4)                # all four in the list at once
    monkeypatch.setattr(home_screen, "LAST_RUNS", 4)
    held, _clock = _on_the_runs_clock(tmp_path, _at(12, 9, 0))
    root, folder = tmp_path / "Artifacts", tmp_path / "runs"
    gone = (("20261001T120000-measurement", "Measurement", "cell_a", ["temperature", "one_cell"]),
            ("20261002T120000-sweep-study", "Sweep study", "study_a", ["temperature", "sweep"]),
            ("20261003T120000-reduction-map", "Reduction map", "", ["reduction", None]),
            ("20261004T120000-live-simulation", "Live simulation", "", ["live", None]))
    with use_store(ArtifactStore(root)):
        for number, (run, word, name, place) in enumerate(gone, 1):
            history.write(folder, {"id": run, "word": word, "name": name, "place": place, "records_root": str(root),
                                   "started": _at(number, 12, 0), "ended": _at(number, 13, 0), "outcome": "finished",
                                   "acknowledged": number != len(gone)})
        window = build_window()
        home = window.part("home")
        assert [row[0] for row in _cells(home.runs_table)] == [
            "Live simulation", "Reduction map", "Sweep study study_a", "Measurement cell_a"], _cells(home.runs_table)
        view = home.runs_table.view
        with caplog.at_level(logging.WARNING, logger="core.gui.main_window"):
            for row in range(len(gone)):
                QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier,
                                 view.visualRect(view.model().index(row, 0)).center())
                assert window.current_place() == ("home", None), f"row {row} moved the window"
        assert raised == [], raised
        said = [record.getMessage() for record in caplog.records if "no longer exists" in record.getMessage()]
        assert len(said) == len(gone) and all(
            f"The page of the run {run} no longer exists in this PRISM ({'/'.join(part for part in place if part)})"
            in words for (run, _word, _name, place), words in zip(reversed(gone), said)), said
        assert history.read(folder / f"{gone[-1][0]}.json")["acknowledged"] is True, "an unseen end was not seen"


def test_a_live_run_ends_the_first_time_page(tmp_path):
    """On a computer where nothing has been made, Home opens on its first-time page. A run started from the window
    ends that page at once, while Home is in sight, and Home does not go back to it once the run has ended: the run
    is then in the history of the records folder in use."""
    from core.artifacts import ArtifactStore, use_store
    from core.gui.panels.inference_tabs import InferPanel
    qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        window = build_window()
        home = window.part("home")
        try:
            _shown_off_screen(window)
            assert home.is_first_time()
            with running(window.panel(InferPanel)):
                assert not home.is_first_time(), "a live run left the first-time page"
            assert not home.is_first_time()
            held.acknowledge(held.status.run)
            window.go_to("home")
            assert not home.is_first_time(), "a run in the history left Home on its first-time page"
        finally:
            window.hide()


def test_home_reads_the_store_only_when_a_run_ends_or_home_is_shown(tmp_path, monkeypatch):
    """While Home is shown it states the run's status at every change of it, but reads the store's records and the
    run history only as it is built, when a run has ended, as it is opened and when the store changes: a training's
    status changes at each of its stages, every save of its simulation set and every epoch, and none of those reads
    the store."""
    from core.artifacts import ArtifactStore, use_store
    from core.gui import main_window
    from core.gui.run import history
    from core.gui.run.model import SIMULATION_ROW
    app = qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    reads, records, latest = [], main_window._home_records, history.latest
    monkeypatch.setattr(main_window, "_home_records", lambda store: (reads.append("records"), records(store))[1])
    monkeypatch.setattr(history, "latest", lambda *args, **kwargs: (reads.append("runs"), latest(*args, **kwargs))[1])
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        window = build_window()
        home = window.part("home")
        try:
            _shown_off_screen(window)
            assert reads == ["records", "runs"], reads
            del reads[:]
            text, stand_in = RunText(held), StandIn()
            start_run(window.part("inference").posterior_panel, stand_in, spec=_training_spec())
            for line in (_BUDGET, _ROTATING, _ROTATED, _writing(tmp_path / "simulations" / "_unnamed__set")):
                stand_in.say(line)
            for done in (50, 100, 150):
                stand_in.row(SIMULATION_ROW, done, 10_000)
                turn_until(app, lambda: held.model.batches_done() == done)
            assert len(text.statuses) > 4 and home.next_heading.label.text() == (
                "Next: nothing until the training ends"), [status.state for status in text.statuses]
            assert reads == [], f"Home read the store at a change of the run's status: {reads}"
            stand_in.release()
            turn_until(app, lambda: not held.is_live())
            assert (reads, home.next_heading.label.text()) == (["records", "runs"], "Next: see the training"), reads
        finally:
            window.hide()


def _marked(rail):
    """The keys of the rail's rows that carry the mark of the place in sight: a row marked keeps its focus ring
    clear of the bar it then wears."""
    return [key for key in [place.key for place in keys.PARTS] + [step.key for step in keys.STEPS]
            if rail.row(key).property("ring_left")]


def _button(widget, words):
    """The push button of ``widget`` that reads ``words``."""
    return next(button for button in widget.findChildren(QPushButton) if button.text() == words)


def _in_view(rail, row):
    """Whether ``row`` stands whole inside the part of the rail's list that is in sight."""
    view = rail._scroll.viewport()
    top = row.mapTo(view, QPoint(0, 0)).y()
    return row.isVisible() and top >= 0 and top + row.height() <= view.height()


def test_the_rails_places_are_the_parts_in_order_read_off_the_built_window():
    """The rail lists the window's six parts in their order, each by its name; a click on a row shows that part's
    own page, built at its first opening and none the error page of a part that could not be built, and ``part``
    gives the same page by the same key, so that the parts opened in the rail's order stand in the stack in that
    order. The six steps are rows of Parameter inference, in sight only while it is open."""
    from core.gui.screens.shell import PartError
    from core.gui.widgets.rail import PartRow, StepRow
    qt_app()
    window = build_window()
    rail, stack = window.shell.rail, window.shell.stack
    assert [row.place.key for row in rail.visible_rows() if isinstance(row, PartRow)] == [
        place.key for place in keys.PARTS]
    assert [rail.row(place.key).text() for place in keys.PARTS] == [place.name for place in keys.PARTS]
    for place in keys.PARTS:
        rail.row(place.key).click()
        page = window.part(place.key)
        assert not isinstance(page, PartError), (place.key, "the part could not be built")
        assert stack.currentWidget() is page and window.current_place()[0] == place.key, place.key
        steps = [row for row in rail.visible_rows() if isinstance(row, StepRow)]
        assert steps == ([rail.row(step.key) for step in keys.STEPS] if place.key == "inference" else []), place.key
    assert [stack.widget(n) for n in range(stack.count())] == [window.part(place.key) for place in keys.PARTS]
    with pytest.raises(KeyError):
        window.part("nowhere")


def test_the_window_opens_on_home_whatever_was_open():
    """The window opens on Home, its row marked in the rail, whatever an older build left in the settings file."""
    from core.gui import settings as st
    qt_app()
    remembered = st.settings()
    remembered.setValue("window/tab", 2)          # a stale key from the old flat-tab layout
    remembered.sync()
    window = build_window()
    assert window.shell.stack.currentWidget() is window.part("home")
    assert window.current_place() == ("home", None) and _marked(window.shell.rail) == ["home"]


def test_go_to_shows_the_part_marks_the_rail_and_says_so_before_it_returns():
    """``go_to`` shows the part and its page, marks the row of what is shown and says where the window is, all
    before it returns, once a call, the same place too. Parameter inference opened with no step shows the step in
    hand the first time and the step last shown after that; a step that cannot start yet opens too, and the rail
    marks it. A part the window does not have, or a page its part does not have, is a mistake of the caller's,
    refused before anything moves. The gates move no step and say nothing. A page of Your own models opened by
    ``go_to`` is said, the part's row marked; a page shown out of sight by anything but ``go_to`` is not said. A
    click on the rail's row of a step that cannot start opens that step too."""
    from core.gui.session import SbiSession
    qt_app()
    window = build_window()
    rail, inference = window.shell.rail, window.part("inference")
    said = []
    window.place_changed.connect(
        lambda part, page: said.append((part, page, window.shell.stack.currentWidget() is window.part(part),
                                        _marked(rail))))
    inference.session = SbiSession(draft=SimpleNamespace(model="NADROWSKI"))
    inference.refresh_gates()
    window.go_to("inference")
    assert said == [("inference", "prior", True, ["prior"])], "the first opening is not at the step in hand"
    window.go_to("inference", "model")
    window.go_to("records")
    window.go_to("inference")
    assert said[1:] == [("inference", "model", True, ["model"]), ("records", None, True, ["records"]),
                        ("inference", "model", True, ["model"])], "a later opening is not at the step last shown"
    window.go_to("inference", "infer")
    assert said[-1] == ("inference", "infer", True, ["infer"]), "a step that cannot start yet did not open"
    window.go_to("models", "builder")
    window.go_to("models", "builder")
    assert said[-2:] == [("models", "builder", True, ["models"])] * 2
    assert window.part("models").current_page() == "builder" and len(said) == 7
    with pytest.raises(KeyError):
        window.go_to("nowhere")
    assert (window.current_place(), _marked(rail), len(said)) == (("models", "builder"), ["models"], 7), (
        "a part the window does not have moved the window")
    window.go_to("inference", "prior")
    inference.session = SbiSession()
    inference.refresh_gates()                                     # the step can no longer start: it stays shown
    assert (said[-1], len(said), window.current_place()) == (("inference", "prior", True, ["prior"]), 8,
                                                             ("inference", "prior"))
    window.go_to("records")
    window.part("models").show_page("list")                       # out of sight: nothing is said or marked
    assert len(said) == 9 and _marked(rail) == ["records"]
    for part in ("inference", "models"):
        with pytest.raises(KeyError):
            window.go_to(part, "nowhere")
    assert (window.current_place(), _marked(rail), len(said)) == (("records", None), ["records"], 9), (
        "a page its part does not have moved the window")
    window.go_to("inference", "model")
    rail.row("infer").click()                                     # the session is empty: Inference cannot start
    assert (window.current_place(), _marked(rail), inference.step_states()[4].can_start) == (
        ("inference", "infer"), ["infer"], False), "a click on the row of a step that cannot start did not open it"


def test_go_to_gives_the_page_the_keyboard_and_escape_in_the_rail_gives_it_back():
    """After a move the keyboard is on the page's first setting: the control a page names to start at (Home's
    main button, Help's text, the button of Your own models' list that opens the builder, which has no setting),
    or else its first control that is not a button that does something, nor a tab bar, nor an area that only
    shows or scrolls (each step and each page's first setting, the records' kind, the
    first appearance). Escape in the rail, and Enter on a row of the rail, give the page the keyboard the same
    way."""
    from PySide6.QtWidgets import QComboBox
    qt_app()
    window = build_window()
    rail = window.shell.rail
    first = {"home": window.part("home").first_focus(), "inference": window.part("inference").config_panel.model_combo,
             "records": window.part("records").kind_combo,
             "models": _button(window.part("models"), "Open model builder"),
             "settings": window.part("settings")._radios["system"], "help": window.part("help").viewer}
    for place in keys.PARTS:
        window.go_to(place.key)
        held = window.focusWidget()
        assert held is first[place.key], (place.key, held)
    window.go_to("records")
    rail.take_keyboard()
    assert rail.isAncestorOf(window.focusWidget())
    QTest.keyClick(window.focusWidget(), Qt.Key_Escape)
    assert window.focusWidget() is first["records"], "Escape in the rail did not give the page the keyboard"
    rail.take_keyboard()
    QTest.keyClick(window.focusWidget(), Qt.Key_Down)                 # to Your own models, the next row
    QTest.keyClick(window.focusWidget(), Qt.Key_Return)
    assert window.current_place() == ("models", "list") and window.focusWidget() is first["models"]


def test_a_mouse_click_on_a_rail_row_puts_no_ring_on_the_page():
    """With the keyboard's turn on a page's first setting, a click on another part's row takes the keyboard off
    the page it leaves and gives it to nothing: no control of the page it opens wears the focus ring, not even the
    field one types in that the page held the keyboard in before. The window is not shown on a screen, so the
    focus that would arrive there is handed to the ring's follower as the screen would hand it."""
    from core.gui import style
    from tests._look_helpers import _arrive, _moved_on
    app = qt_app()
    window = build_window()                             # first: a window that cannot be built leaves no follower
    follower = style.FocusFollower(app)
    try:
        _shown_off_screen(window)
        for (start, page), target in ((("inference", "model"), "models"), (("models", "builder"), "records"),
                                      (("records", None), "settings"), (("models", "builder"), "inference")):
            window.go_to(start, page)
            field = window.focusWidget()
            _arrive(field, Qt.TabFocusReason)                         # a press of Tab, then the focus
            assert follower.target() is field, start
            row = window.shell.rail.row(target)
            QTest.mouseClick(row, Qt.LeftButton, Qt.NoModifier, row.rect().center())
            held = window.focusWidget()
            if held is not None:
                _moved_on(held, Qt.OtherFocusReason)                  # what the screen would deliver
            assert window.current_place()[0] == target, target
            assert follower.target() is None, (start, target, follower.target())
            assert held is None or not window.part(target).isAncestorOf(held), (target, held)
    finally:
        window.hide()
        follower.stop()


def test_a_click_on_a_rail_row_gives_the_page_no_keyboard_whatever_held_it_and_a_key_does(monkeypatch):
    """With the keyboard in the rail -- on its first row, as the window coming to the front leaves it, or brought
    there by a key -- a click on a part's row opens the part and gives its page neither the keyboard nor the ring:
    the keyboard stays in the rail, on the row the click marked, and no ring shows, not even on a field one types
    in. Enter and Space on a row give the page its first setting, ringed as after a key. The window is not shown
    on a screen, so each focus the window gives is handed to the ring's follower as the screen would hand it."""
    from PySide6.QtWidgets import QWidget
    from core.gui import style
    app = qt_app()
    window = build_window()                             # first: a window that cannot be built leaves no follower
    rail = window.shell.rail
    follower = style.FocusFollower(app)
    kept = QWidget.setFocus

    def set_focus(widget, reason=Qt.OtherFocusReason):
        kept(widget, reason)
        follower.arrived(widget, reason)

    monkeypatch.setattr(QWidget, "setFocus", set_focus)

    def click(key):
        """A click on the row of the part ``key``; the row the rail marks then."""
        row = rail.row(key)
        QTest.mouseClick(row, Qt.LeftButton, Qt.NoModifier, row.rect().center())
        part, page = window.current_place()
        assert part == key, key
        return rail.row(page if part == "inference" else part)

    try:
        _shown_off_screen(window)
        rail.row("home").setFocus(Qt.ActiveWindowFocusReason)          # the window comes to the front
        for key in ("models", "inference", "records", "settings", "help", "home"):
            click(key)
            held = window.focusWidget()
            assert rail.isAncestorOf(held) and follower.target() is None, (key, held, follower.target())
        rail.take_keyboard()                                             # a key brings it there: the ring shows
        assert follower.target() is rail.row("home")
        marked = click("records")
        assert (window.focusWidget(), follower.target()) == (marked, None), "a ring was left in the rail"
        QTest.keyClick(window.focusWidget(), Qt.Key_Return)
        first = window.part("records").kind_combo
        assert (window.current_place(), window.focusWidget(), follower.target()) == (("records", None), first, first)
        rail.take_keyboard()
        marked = click("models")
        assert (window.focusWidget(), follower.target()) == (marked, None), "a key's opening outlived its key"
        QTest.keyClick(window.focusWidget(), Qt.Key_Space)
        first = _button(window.part("models"), "Open model builder")
        assert (window.current_place(), window.focusWidget(), follower.target()) == (("models", "list"), first, first)
    finally:
        window.hide()
        follower.stop()


def test_a_page_named_by_go_to_takes_the_keyboard_on_its_own_first_setting():
    """A move to a page of a part that has several -- the builder of Your own models, a step of Parameter
    inference -- puts the keyboard on a setting of that page, never on one of a page not shown."""
    from core.gui.session import SbiSession
    qt_app()
    window = build_window()
    window.part("inference").session = SbiSession(draft=SimpleNamespace(model="NADROWSKI"))
    window.part("inference").refresh_gates()
    held = {}
    for part, page, panel in (("models", "builder", window.part("models").builder),
                              ("inference", "prior", window.part("inference").prior_panel)):
        window.go_to(part, page)
        held[page] = (window.current_place(), panel.isAncestorOf(window.focusWidget()))
    assert held == {"builder": (("models", "builder"), True), "prior": (("inference", "prior"), True)}, held


def test_go_to_gives_the_keyboard_as_a_move_does(monkeypatch):
    """``go_to`` gives the page the keyboard as a move, not as a key of the map, so that the ring shows only while
    the keyboard has the turn: a mouse click on Home's main button puts no ring on the page it opens. Escape in
    the rail gives the page the keyboard as a key does."""
    from PySide6.QtWidgets import QWidget
    qt_app()
    window = build_window()
    given, kept = [], QWidget.setFocus

    def set_focus(widget, *reason):
        given.append((widget, reason))
        return kept(widget, *reason)

    monkeypatch.setattr(QWidget, "setFocus", set_focus)
    for place in ("records", "models", "help", "home"):
        window.go_to(place)
    assert [reason for _widget, reason in given] == [(Qt.OtherFocusReason,)] * 4, given
    window.go_to("models", "builder")
    window.shell.rail.take_keyboard()
    given.clear()
    QTest.keyClick(window.focusWidget(), Qt.Key_Escape)
    assert given == [(window.part("models").builder.name_edit, (Qt.ShortcutFocusReason,))], given


def test_a_greyed_control_is_passed_over_for_the_next_setting():
    """A page whose first setting is greyed gives the keyboard to its next setting, not to nothing."""
    qt_app()
    window = build_window()
    panel = window.part("records")
    panel.kind_combo.setEnabled(False)
    window.go_to("records")
    held = window.focusWidget()
    assert held is not None and held is not panel.kind_combo and panel.isAncestorOf(held) and held.isEnabled(), held


def test_a_part_with_no_setting_keeps_the_keyboard_inside_it():
    """The search for a part's first setting stays inside the part: for a part with no setting of its own it finds
    nothing, never a control outside it."""
    from core.gui import main_window
    qt_app()
    window = build_window()
    try:
        _shown_off_screen(window)             # shown: a hidden window hides the walk's way out of the part
        assert main_window._first_control(window.part("help")) is None
    finally:
        window.hide()


def test_the_chain_follows_the_session_and_the_run(tmp_path):
    """The rail's six step rows read what the rules give for the session in use, with the narrowing round's
    observation on offer when its list holds one and each held record by its label: at the window's start, after
    a config is installed, after a prior with no name is held, after a posterior is held (the narrowing round can
    then start, the store holding an observation), while a step's run is live (that step reads Now) and after it
    ends, which reads the checks: Checks then reads its count. ``step_states`` is what was last worked out, and the
    rail shows it."""
    from core import config
    from core.artifacts import ArtifactStore, use_store
    from core.gui.session import SbiSession
    from tests._fixtures import build_browse_store
    qt_app()
    build_browse_store(tmp_path / "Artifacts")
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        window = build_window()
        inference, rail = window.part("inference"), window.shell.rail
        offered = inference.tsnpe_panel.observation_on_offer()
        assert offered, "the store's observation is not on offer"

        def rules(live=None):
            return chain.step_states(inference.session, live=live, observation_on_offer=offered,
                                     label=record_words.label_of, checks=inference.checks_summary())

        def spoken():
            return [rail.row(step.key).accessibleName() for step in keys.STEPS]

        assert inference.step_states() == rules() and spoken() == [state.spoken for state in rules()]
        inference.session = SbiSession(draft=SimpleNamespace(model="NADROWSKI"))
        install_config(inference, SimpleNamespace(model="NADROWSKI", params_dict={}, rescale_params={},
                                                  force_params_dict={}, has_forcing=False, chi_mode=False,
                                                  chi_k_pad=config.CHI_K_PAD, observation_mode="spontaneous"))
        assert inference.step_states() == rules() and spoken() == [state.spoken for state in rules()]
        prior = SimpleNamespace(kind="prior", id="p1", name="",
                                manifest=SimpleNamespace(created="2026-10-03T14:02:00+00:00"))
        inference.session.inf_prior = prior
        inference.refresh_gates()
        made = datetime.fromisoformat(prior.manifest.created).astimezone()
        assert rules()[1].detail == f"Unnamed prior, {design.date_text(made)}"
        assert spoken() == [state.spoken for state in rules()]
        inference.session.posterior = SimpleNamespace(kind="posterior", id="q1", name="retrain", manifest=prior.manifest,
                                                      posterior=SimpleNamespace(truncation=None))
        inference.refresh_gates()
        assert spoken()[5] == "Step 6, Narrowing round. To come" and spoken() == [state.spoken for state in rules()]
        with running(inference.posterior_panel):
            assert inference.step_states() == rules(live="training")
            assert spoken()[2] == "Step 3, Training. Now: running"
        assert inference.step_states() == rules() and spoken() == [state.spoken for state in rules()]
        assert inference.checks_summary() is not None and spoken()[3] == (
            "Step 4, Checks. Now: 0 of 3 deciding checks passed; 3 do not apply to this posterior (1 not run yet)"), (
            spoken()[3])


def test_the_narrowing_round_reads_an_observation_written_after_the_window_opened(tmp_path):
    """The steps' states are worked out after the pages' own gates, from what the round's own reading found: once an
    observation is in the store and the round reads again (as it does when it is shown, and at a run's end while it is
    in sight), the narrowing round no longer waits for an observation, in the rail."""
    from core.artifacts import ArtifactStore, use_store
    from core.gui.session import SbiSession
    from tests._fixtures import build_browse_store
    qt_app()
    build_browse_store(tmp_path / "full")
    made = SimpleNamespace(created="2026-10-03T14:02:00+00:00")
    session = SbiSession(draft=SimpleNamespace(model="NADROWSKI"), cfg=object(),
                         inf_prior=SimpleNamespace(kind="prior", id="p1", name="p", manifest=made),
                         posterior=SimpleNamespace(kind="posterior", id="q1", name="q", manifest=made,
                                                   posterior=SimpleNamespace(truncation=None)))

    def spoken(on_offer):
        return chain.step_states(session, observation_on_offer=on_offer, label=record_words.label_of)[5].spoken

    with use_store(ArtifactStore(tmp_path / "empty")):
        window = build_window()
        window.part("inference").session = session
        window.part("inference").refresh_gates()
        assert window.shell.rail.row("narrowing").accessibleName() == spoken(False)
    with use_store(ArtifactStore(tmp_path / "full")):
        window.part("inference").refresh_gates()
        assert window.shell.rail.row("narrowing").accessibleName() == spoken(False), "the rail read the store itself"
        window.part("inference").tsnpe_panel.read_facts()
        window.part("inference").refresh_gates()
        assert window.shell.rail.row("narrowing").accessibleName() == spoken(True) != spoken(False)


def test_the_foot_reads_nothing_is_running_at_start_and_follows_each_run_to_its_end(tmp_path, monkeypatch):
    """At the window's start the foot says nothing is running and is no control, and the window keeps no clock.
    While a panel's run is live the foot says the run's word, the stage it is in, in a few words, and that settings
    are locked; it is a button then. When the run ends the foot says how and when, and stays a button, until the end
    is seen; then it says nothing is running again, and a foot that held the keyboard hands it to the rail. At no
    moment does the window keep a clock: what the foot says is the run's status alone, and no timer that repeats is
    started by the window, the shell or the rail, whatever its parent."""
    from PySide6.QtCore import QTimer
    from core.gui.panels.inference_tabs import InferPanel
    qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    window = build_window()
    idle = ("none", "Nothing is running", "Only one run at a time.", False)
    started = _clocks_started(monkeypatch)

    def foot():
        clocks = [timer for timer in window.findChildren(QTimer, options=Qt.FindDirectChildrenOnly)
                  if timer.isActive()]
        assert clocks == [], f"the window keeps a clock: {clocks}"
        assert _repeating(started) == [], f"the window keeps a clock: {started}"
        return _foot(window)

    assert foot() == idle and not hasattr(window, "_run_timer")
    for panel in (window.panel(InferPanel), window.part("inference").posterior_panel):
        with running(panel):
            assert foot() == ("now", "Training is running", "Running. Settings are locked.", True)
        assert foot() == ("done", "Training finished", "Thu 8 Oct, 19:02.", True), "the run's end is not said"
        window.shell.rail.foot.setFocus(Qt.TabFocusReason)
        held.acknowledge(held.status.run)
        assert foot() == idle
        assert window.focusWidget() is window.shell.rail.row("home"), "the end was seen and the keyboard went nowhere"


def test_the_foots_words_are_written_in_digits_of_equal_width(tmp_path):
    """The foot's words are laid out in the small lettering with digits of equal width, so that a count among them
    keeps its width as it moves: the batch a training's simulation is at, counted on, keeps the words' width.
    Without the feature the same font gives two widths."""
    from PySide6.QtGui import QFont, QFontMetricsF
    from core.gui import fonts
    from core.gui.run.model import SIMULATION_ROW
    app = qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    window = build_window()
    text, stand_in = RunText(held), StandIn()
    start_run(window.part("inference").posterior_panel, stand_in, spec=_training_spec())
    for line in (_BUDGET, _ROTATING, _ROTATED, _writing(tmp_path / "simulations" / "_unnamed__20261008T190211")):
        stand_in.say(line)
    laid_out = []
    for done in (6_111, 6_888):
        stand_in.row(SIMULATION_ROW, done, 10_000)
        turn_until(app, lambda: held.model.batches_done() == done)
        laid_out.append(_foot(window)[2])
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    assert laid_out == ["Simulating, batch 6,111 of 10,000. Settings are locked.",
                        "Simulating, batch 6,888 of 10,000. Settings are locked."], laid_out
    font, equal, small = fonts.inter("small", tabular=True), QFont.Tag.fromString("tnum"), fonts.inter("small")
    assert font.isFeatureSet(equal)
    assert (font.family(), font.pixelSize(), font.weight()) == (small.family(), small.pixelSize(), small.weight())
    widths = [QFontMetricsF(font).horizontalAdvance(words) for words in laid_out]
    assert widths[0] == widths[1], widths
    without = QFont(font)
    without.unsetFeature(equal)
    one, other = (QFontMetricsF(without).horizontalAdvance(words) for words in laid_out)
    assert one != other, "the digits have one width without the feature as well: the lines above prove nothing"


def test_clicking_the_foot_opens_the_running_place_and_a_bare_run_host_goes_nowhere(monkeypatch):
    """While a run is live the foot is a button that goes to the run's place, its page or step too, as
    ``go_to_run`` does, a step that cannot start among them, the place taking the keyboard as after a click. Once the
    run has ended the foot is a button still, until its end is seen: a click goes to the run's place and sees it. A
    run of a panel the window has no place for -- the bare run host a test builds -- is named by its word in the
    foot's title and its accessible name; the foot is no button, live or ended, and the window stays where it is."""
    from core.gui.panels.inference_tabs import InferPanel
    qt_app()
    given = _given(monkeypatch)
    window = build_window()
    foot, held = window.shell.rail.foot, controller()
    for panel, place in ((window.panel(InferPanel), ("inference", "infer")),
                         (window.part("inference").validate_panel, ("inference", "checks"))):
        window.go_to("home")
        with running(panel):
            del given[:]
            QTest.mouseClick(foot, Qt.LeftButton, Qt.NoModifier, foot.rect().center())
            assert window.current_place() == place
            assert given[-1:] == [(window.focusWidget(), Qt.OtherFocusReason)], (
                f"{place}: a click on the foot gave the keyboard otherwise than as a click gives it")
        window.go_to("home")
        assert (held.status.unacknowledged_end, foot.is_button()) == (True, True), place
        QTest.mouseClick(foot, Qt.LeftButton, Qt.NoModifier, foot.rect().center())
        assert (window.current_place(), held.status.state, foot.is_button()) == (place, "idle", False), (
            f"{place}: a click on the foot of an ended run did not go to it and see its end")
    orphan = build_run_host()
    window.go_to("records")
    with running(orphan):
        assert (foot._title, foot.is_button()) == ("Training is running", False)
        assert (foot.accessibleName(), foot.toolTip()) == ("Training is running. Running. Settings are locked.", "")
        QTest.mouseClick(foot, Qt.LeftButton, Qt.NoModifier, foot.rect().center())
        window.go_to_run()
        assert window.current_place() == ("records", None), "a panel with no place moved the window"
    assert (foot._title, foot.is_button(), held.status.unacknowledged_end) == ("Training finished", False, True)
    QTest.mouseClick(foot, Qt.LeftButton, Qt.NoModifier, foot.rect().center())
    window.go_to_run()
    assert window.current_place() == ("records", None), "an ended run with no place moved the window"


def test_no_row_carries_a_mark_for_a_live_run_and_nothing_is_disabled():
    """A live run is said at the foot alone: no row of the rail is marked for it or carries a mark of it, no page
    name does, and no row of Home's three tables, which Home reads in sight as the run starts. Nothing is disabled by
    it: Home's main button goes to the run, every part and every step still opens and no part is disabled as a whole,
    so that every list and page stays usable, and the builder of Your own models still opens."""
    from core.gui.panels.inference_tabs import InferPanel
    qt_app()
    window = build_window()
    rail, home = window.shell.rail, window.part("home")
    rows = [place.key for place in keys.PARTS] + [step.key for step in keys.STEPS]

    def seen():
        return (_marked(rail), [rail.row(key).text() for key in rows],
                [_cells(table) for table in (home.parts_table, home.records_table)],
                [row[0] for row in _cells(home.steps_table)])

    def during(panel, where):
        """A run of ``panel`` live, started while Home is in sight; ``where`` is the run's place."""
        window.go_to("home")
        with running(panel):
            assert home.next_heading.label.text() == "Next: nothing until the training ends", "Home did not read"
            assert seen() == before, "a row carries a mark of the run"
            home.next_button.click()
            assert window.current_place() == where, (
                f"Home's main button did not go to the run: {window.current_place()}")
            for place in keys.PARTS:
                window.go_to(place.key)
                assert window.current_place()[0] == place.key and rail.row(place.key).isEnabled()
                assert window.part(place.key).isEnabled(), f"{place.key} is disabled by a live run"
            for step in keys.STEPS:
                window.go_to("inference", step.key)
                assert window.current_place() == ("inference", step.key) and rail.row(step.key).isEnabled()
            window.go_to("models", "builder")
            assert window.current_place() == ("models", "builder")

    try:
        _shown_off_screen(window)
        before = seen()
        for panel, where in ((window.panel(InferPanel), ("inference", "infer")),
                             (window.part("inference").posterior_panel, ("inference", "training"))):
            during(panel, where)
    finally:
        window.hide()


def test_the_foot_says_each_state_of_a_run_in_its_words(tmp_path, monkeypatch):
    """The foot says each state of a run from the run's status alone, with no clock: nothing running, and no
    control; a run live, titled by its word, with the stage it is in, in a few words, and that settings are locked;
    a run with no stages that counts itself, with its count as its page's sentence says it after "is running: ", and
    "Running" while that sentence says no more than that the run is starting or running; a run that needs someone,
    with why; a run stopping, with when its stop is taken; a run that only loads a record;
    and an end nobody has seen: finished with its date, stopped and failed with the date and what was kept, and a
    run PRISM did not see end, as a failure dated when it was last heard. A date within seven days carries its
    weekday. Every state but the first is a button. No word the window writes there holds a hyphen, which the
    words' digits of equal width would widen. No timer that repeats is started by the window, the shell or the
    rail at any moment, whatever its parent."""
    from PySide6.QtCore import QTimer
    from core.artifacts import default_store
    from core.gui.run.model import SILENCE_NEEDS_YOU_S, SIMULATION_ROW, RunModel, RunSpec
    from core.SBI.fit_state import KeptNote
    from tests._fixtures import choose
    app = qt_app()
    held, clock = _on_the_runs_clock(tmp_path)
    window = build_window()
    host, text = window.part("inference").posterior_panel, RunText(held)
    folder = tmp_path / "simulations" / "_unnamed__20261008T190211"
    written, started = [], _clocks_started(monkeypatch)

    def foot():
        clocks = [timer for timer in window.findChildren(QTimer, options=Qt.FindDirectChildrenOnly)
                  if timer.isActive()]
        assert clocks == [], f"the window keeps a clock: {clocks}"
        assert _repeating(started) == [], f"the window keeps a clock: {started}"
        written.append(_foot(window)[2])
        return _foot(window)

    def said(stand_in, *lines):
        before = text.texts().count(lines[-1])
        for line in lines:
            stand_in.say(line)
        turn_until(app, lambda: text.texts().count(lines[-1]) > before)

    def seen():
        held.acknowledge(held.status.run)
        assert foot() == ("none", "Nothing is running", "Only one run at a time.", False)

    def running_words(words):
        return "now", "Training is running", f"{words}. Settings are locked.", True

    assert foot() == ("none", "Nothing is running", "Only one run at a time.", False)
    choose(monkeypatch, words="Stop training")
    stand_in = StandIn(takes_stops=False)
    stand_in.kept_fit = KeptNote("k1", 3, False, True, 1)
    start_run(host, stand_in, spec=_training_spec())
    assert foot() == running_words("Running")
    said(stand_in, _BUDGET, _ROTATING)
    assert foot() == running_words("Computing the rotation")
    said(stand_in, _ROTATED, _writing(folder))
    stand_in.row(SIMULATION_ROW, 6_150, 10_000)
    turn_until(app, lambda: held.model.batches_done() == 6_150)
    assert foot() == running_words("Simulating, batch 6,150 of 10,000")
    clock.advance(SILENCE_NEEDS_YOU_S + 1)
    held.tick()
    assert held.status.needs_you and foot() == ("warn", "Training needs you", held.status.needs_you, True)
    said(stand_in, f"[checkpoint] complete: 10000 batches in {folder}. Safe to delete once the posterior is saved; "
                   f"keeping it lets you retrain the flow without re-simulating.")
    clock.advance(3780)
    said(stand_in, _epoch(1, 0), _epoch(2, 1), _epoch(3, 2))
    assert foot() == running_words("Fitting, epoch 3")
    estimated = RunModel(_training_spec(), clock=clock, expected=(130, "about 130 epochs"))
    for line in (_BUDGET, _ROTATING, _ROTATED, _writing(folder), _epoch(1, 0)):
        estimated.feed([(line, "info")])
    estimated.feed([(f"[checkpoint] complete: 10000 batches in {folder}. Safe to delete once the posterior is "
                     f"saved; keeping it lets you retrain the flow without re-simulating.", "info"),
                    (_epoch(2, 0), "info")])
    assert estimated.doing() == "Fitting, epoch 2 of about 130", estimated.doing()
    host.run_view.stop_button.click()
    assert foot() == ("now", "Training is stopping", "Stopping: takes effect when this epoch ends, up to about 63 "
                                                     "minutes.", True)
    stand_in.say(_epoch(4, 3))
    turn_until(app, lambda: not held.is_live())
    stopped = ("Thu 8 Oct, 20:15. The 20,480,000 simulations are kept; the training is kept up to epoch 3, so you can "
               "resume it.")
    assert foot() == ("half", "Training stopped", stopped, True)
    seen()
    stand_in = StandIn()
    start_run(host, stand_in, spec=_training_spec())
    stand_in.release()
    turn_until(app, lambda: not held.is_live())
    assert foot() == ("done", "Training finished", "Thu 8 Oct, 20:15.", True)
    seen()
    stand_in = StandIn()
    start_run(host, stand_in, spec=_training_spec())
    said(stand_in, _BUDGET, _ROTATING, _ROTATED, _writing(folder))
    stand_in.fail(RuntimeError("the run broke"))
    turn_until(app, lambda: not held.is_live())
    assert foot() == ("err", "Training failed", "Thu 8 Oct, 20:15. No simulation was saved.", True)
    seen()
    prior = window.part("inference").prior_panel
    builds = StandIn(word="Prior build")
    start_run(prior, builds, spec=RunSpec("Prior build", ("inference", "prior"), name="prior_oct",
                                          stop_button="Stop the prior build…", kinds=("prior",)))
    counting = ("now", "Prior build is running", "Running. Settings are locked.", True)
    assert (prior.run_view.sentence.text(), foot()) == ("Prior build prior_oct is starting.", counting)
    said(builds, "Sweeping the box for accepted parameters.")
    assert (prior.run_view.sentence.text(), foot()) == ("Prior build prior_oct is running.", counting)
    builds.row("Added 37 sets to accepted parameters during global sweep", 12, 25)
    turn_until(app, lambda: prior.run_view.sentence.text() == "Prior build prior_oct is running: 12 of 25.")
    assert foot() == ("now", "Prior build is running", "12 of 25. Settings are locked.", True), (
        "the foot of a run with no stages does not say the count its page says")
    builds.release()
    turn_until(app, lambda: not held.is_live())
    seen()
    loads = StandIn(word="Prior load")
    start_run(host, loads, spec=RunSpec("Prior load", ("inference", "prior"), loads_only=True, keeps_files=False,
                                        stop_asks=False))
    assert foot() == ("now", "Loading…", "", True)
    loads.release()
    turn_until(app, lambda: not held.is_live())
    assert foot() == ("none", "Nothing is running", "Only one run at a time.", False), "a load left an end to see"
    _ended_history(tmp_path / "runs", "20261003T010000-training", default_store().root, outcome="not seen to end",
                   stage="Simulation", ended=None, last_heard=_at(3, 3, 12), tries=[], fit=None,
                   simulation_set={"folder": "eda5c2a1e468", "batches": 10_000, "at_end": 6_150})
    held.recall(str(default_store().root))
    assert foot() == ("err", "Training failed", "Sat 3 Oct, 03:12. What it had saved by then is kept.", True)
    seen()
    assert [words for words in written if "-" in words] == [], "a hyphen in the foot's own words"


def test_an_end_is_acknowledged_once_its_page_has_been_seen_in_the_active_window(tmp_path):
    """An end is seen, and said at the foot no more, once its run's page has been in sight while the window was the
    one in front: looked at as the run ends, at every move and when the window comes to the front. Its history then
    says it was seen. The run's page in sight in a window not in front, or another page in sight in the window in
    front, sees nothing. A run started while an end waits to be seen sets that end aside: the window says the new
    run, and the end is written seen, so that the next launch does not say it."""
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.run import history
    qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    window = build_window()
    panel, place = window.panel(InferPanel), ("inference", "infer")

    def end_of_a_run():
        """A run of the sweep study, ended; its id."""
        with running(panel):
            run = held.status.run
        return run

    def seen(run):
        record = history.read(tmp_path / "runs" / f"{run}.json")
        return record["acknowledged"], held.status.unacknowledged_end, window.shell.rail.foot._title

    try:
        _shown_off_screen(window)
        window.go_to(*place)
        run = end_of_a_run()
        assert seen(run) == (False, True, "Training finished"), "seen in a window not in front"
        with _in_front(window):
            assert seen(run) == (True, False, "Nothing is running"), "not seen as the window came to the front"
            window.go_to("home")
            run = end_of_a_run()
            assert seen(run) == (False, True, "Training finished"), "seen with another page in sight"
            window.go_to(*place)
            assert seen(run) == (True, False, "Nothing is running"), "not seen as its page came into sight"
            run = end_of_a_run()
            assert seen(run) == (True, False, "Nothing is running"), "not seen as it ended in sight"
            window.go_to("home")
            run = end_of_a_run()
            assert seen(run) == (False, True, "Training finished")
            later = end_of_a_run()
            assert (seen(run)[0], seen(later)) == (True, (False, True, "Training finished")), (
                "an end set aside by the next run was not written seen")
    finally:
        window.hide()


def test_ctrl_r_opens_the_run_whenever_the_foot_is_a_button(tmp_path):
    """Ctrl+R goes where the foot goes, whenever the foot is a button: to the live run's place; to the page of a run
    whose end nobody has seen, which it then sees, a finished run's figures in sight, its result; and to the page
    of an end an earlier PRISM left unseen, drawn in its past view from the run's files. While nothing runs and no
    end waits to be seen, it does nothing."""
    from core.artifacts import default_store
    from core.gui.panels.inference_tabs import InferPanel
    qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    window = build_window()
    foot = window.shell.rail.foot
    try:
        _shown_off_screen(window)
        with _in_front(window):
            _press(window, "Ctrl+R")
            assert (window.current_place(), foot.is_button()) == (("home", None), False)
            with running(window.panel(InferPanel)):
                _press(window, "Ctrl+R")
                assert window.current_place() == ("inference", "infer"), "Ctrl+R did not go to the live run"
                window.go_to("home")
            assert (held.status.unacknowledged_end, foot.is_button()) == (True, True)
            _press(window, "Ctrl+R")
            sweep = window.panel(InferPanel)
            assert (window.current_place(), held.status.state, sweep.results.currentWidget() is sweep.figures) == (
                ("inference", "infer"), "idle", True), "Ctrl+R did not go to the finished run's result and see it"
            window.go_to("home")
            _press(window, "Ctrl+R")
            assert window.current_place() == ("home", None), "Ctrl+R moved the window with no run to go to"
            run = "20261003T010000-training"
            _ended_history(tmp_path / "runs", run, default_store().root)
            held.recall(str(default_store().root))
            assert (held.status.run, foot.is_button()) == (run, True)
            _press(window, "Ctrl+R")
            view = window.part("inference").posterior_panel.past_view
            assert (window.current_place(), view.mode, held.status.state) == (("inference", "training"), "past",
                                                                              "idle")
    finally:
        window.hide()


def test_during_a_run_every_setting_is_locked_but_appearance_and_every_page_reads(tmp_path, monkeypatch):
    """From a run's start to its end every setting of every page that starts runs is locked, and in Settings the memory
    limit and the reading of the free memory; Records' note, its delete and its clearing of leftovers, and Your own
    models' validate, save and delete, are refused after the click, each with its own sentence, as they are today, and
    change nothing; while the rail, every part and every step, Home, Help, Records' lists, the choice of appearance and
    the keep-awake switch stay usable. At the run's end every setting is free again."""
    from core.artifacts import ArtifactStore, use_store
    from core.gui.panels.inference_tabs import InferPanel
    from tests._fixtures import all_asked, build_browse_store, forget_asked
    qt_app()
    _on_the_runs_clock(tmp_path)
    ids = build_browse_store(tmp_path / "Artifacts")
    monkeypatch.setattr(this_computer, "on_windows", lambda: True)
    store = ArtifactStore(tmp_path / "Artifacts")
    with use_store(store):
        window = build_window()
        for place in keys.PARTS:
            window.part(place.key)
        panels = window._all_panels()
        records, models = window.part("records"), window.part("models")
        records.note_edit.setText("written during a run")
        note = store.get("prior", ids["prior"]).note
        leftover = store.kind_dir("prior") / "_unnamed__20260917T090000"
        leftover.mkdir(parents=True, exist_ok=True)
        assert all(panel.controls.isEnabled() for panel in panels)
        forget_asked()
        with running(window.panel(InferPanel)):
            assert [panel for panel in panels if panel.controls.isEnabled()] == [], "a setting is not locked"
            refused = []
            for action, doing in ((records._set_note, "setting a note"), (records._delete, "deleting an artifact"),
                                  (lambda: records._sweep(all_kinds=False), "removing leftovers")):
                records._set_status("")
                action()
                refused.append(records.status.text())
            assert [f"A task is running -- wait for it to finish before {doing}." in said for said, doing in zip(
                refused, ("setting a note", "deleting an artifact", "removing leftovers"))] == [True] * 3, refused
            assert (store.get("prior", ids["prior"]).note, leftover.is_dir()) == (note, True), (
                "a refused action changed the store")
            builder = models.builder
            builder._validate()
            validating = builder.status.text()
            builder._save()
            assert (validating, builder.status.text()) == (
                "⚠ A task is running -- wait for it to finish before validating.",
                "⚠ A task is running -- wait for it to finish before saving.")
            models._delete_user_model("BROKEN")
            assert [(told.title, told.sentence) for told in all_asked()] == [
                ("A task is running", "Wait for the running task to finish before deleting a model.")]
            for place in keys.PARTS:
                window.go_to(place.key)
                assert window.current_place()[0] == place.key and window.shell.rail.row(place.key).isEnabled()
                assert window.part(place.key).isEnabled(), place.key
            for step in keys.STEPS:
                window.go_to("inference", step.key)
                assert window.current_place() == ("inference", step.key)
            home = window.part("home")
            assert all(table.isEnabled() for table in (home.steps_table, home.parts_table, home.records_table))
            assert (records.table.isEnabled(), records.kind_combo.isEnabled()) == (True, True)
            records.kind_combo.setCurrentIndex(records.kind_combo.findData("posterior"))
            assert records.kind() == "posterior", "Records' list could not be changed"
            settings = window.part("settings")
            radios = settings._radios
            assert radios and all(radio.isEnabled() for radio in radios.values()), "appearance was locked"
            assert settings.awake_box.isEnabled(), "the switch was locked"
            locked = (settings.no_limit, settings.limited, settings.limit_field, settings.read_button)
            assert not any(part.isEnabled() for part in locked), "the memory limit was left free"
        assert all(panel.controls.isEnabled() for panel in panels), "a setting stayed locked after the run"
        assert all(part.isEnabled() for part in (settings.no_limit, settings.limited, settings.read_button)), (
            "the memory limit stayed locked after the run")


def test_the_chain_says_stopping_and_the_batch_a_stopped_training_kept(tmp_path, monkeypatch):
    """The steps read the run's status. A run live on a step other than the step in hand reads "Now: running" on
    that step, and the step in hand keeps its own "Now". A training stopping reads "Now: stopping" on its step; once
    stopped with batches saved in its simulation set, the training's step says the batch it can be continued from,
    in the rail and in Home's table, after its end has been seen too."""
    import torch
    from core.gui.session import SbiSession
    from tests._fixtures import choose
    app = qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    window = build_window()
    inference, rail, home = window.part("inference"), window.shell.rail, window.part("home")
    inference.session = SbiSession(draft=SimpleNamespace(model="NADROWSKI"),
                                   inf_prior=SimpleNamespace(name="retrain_prior"))
    inference.refresh_gates()
    _shown_off_screen(window)                       # shown: Home reads as it is opened

    def spoken(*steps):
        return [rail.row(step).accessibleName() for step in steps]

    assert spoken("training", "checks") == ["Step 3, Training. Now: setting up",
                                                "Step 4, Checks. To come: needs a posterior"]
    with running(inference.validate_panel):
        assert spoken("training", "checks") == ["Step 3, Training. Now: setting up", "Step 4, Checks. Now: running"]
    held.acknowledge(held.status.run)
    folder = tmp_path / "simulations" / "_unnamed__20261003T030211"
    folder.mkdir(parents=True)
    torch.save({"batches_done": 6_150, "complete": False}, folder / "state.pt")
    text, stand_in = RunText(held), StandIn(takes_stops=False)
    start_run(inference.posterior_panel, stand_in, spec=_training_spec())
    for line in (_BUDGET, _ROTATING, _ROTATED, _writing(folder)):
        stand_in.say(line)
    turn_until(app, lambda: _writing(folder) in text.texts())
    assert spoken("training") == ["Step 3, Training. Now: running"]
    choose(monkeypatch, words="Stop and keep the simulations")
    inference.posterior_panel.run_view.stop_button.click()
    assert spoken("training") == ["Step 3, Training. Now: stopping"]
    stand_in.say("a line of the run")
    turn_until(app, lambda: not held.is_live())
    kept = ["Step 3, Training. Unfinished: simulations saved to batch 6,150"]
    assert (held.status.continue_from, spoken("training")) == (6_150, kept)
    held.acknowledge(held.status.run)
    window.go_to("home")
    assert spoken("training") == kept and _cells(home.steps_table)[2] == [
        "3 Training", ("half", "Unfinished"), "Simulations saved to batch 6,150"]
    held.forget_offers()                              # as the end of every test does
    inference.read_offers()
    assert spoken("training") == kept, "the batch is the history's and the set's, not the page's offer"
    window.hide()


def test_the_keyboard_leaves_a_foot_that_stops_being_a_button(tmp_path):
    """The foot holds the keyboard while it is a button, for a live run and for an end nobody has seen; when it stops
    being one -- the end is seen, or a run that only loads a record ends into nothing -- the rail takes the
    keyboard, on the row of the place in sight."""
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.run.model import RunSpec
    qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    window = build_window()
    foot, rail = window.shell.rail.foot, window.shell.rail
    with running(window.panel(InferPanel)):
        pass
    foot.setFocus(Qt.TabFocusReason)
    assert (foot.is_button(), window.focusWidget() is foot) == (True, True)
    held.acknowledge(held.status.run)
    assert (foot.is_button(), window.focusWidget() is rail.row("home")) == (False, True), (
        "the end was seen and the foot kept the keyboard")
    loads = StandIn(word="Prior load")
    start_run(window.part("inference").prior_panel, loads, spec=RunSpec(
        "Prior load", ("inference", "prior"), loads_only=True, keeps_files=False, stop_asks=False))
    foot.setFocus(Qt.TabFocusReason)
    loads.release()
    turn_until(qt_app(), lambda: not held.is_live())
    assert (foot.is_button(), window.focusWidget() is rail.row("home")) == (False, True), (
        "a load ended and the foot kept the keyboard")


def test_the_foots_tool_tip_follows_its_own_rule(tmp_path):
    """With no clock, the foot's tool tip is the foot's own: none while its words stand whole, and its title and its
    words when they are cut; its accessible name is always its title and its words."""
    from core.artifacts import default_store
    from core.gui.panels.inference_tabs import InferPanel
    qt_app()
    held, _clock = _on_the_runs_clock(tmp_path, _at(12, 9, 0))
    window = build_window()
    foot = window.shell.rail.foot
    whole = "Training is running. Running. Settings are locked."
    with running(window.panel(InferPanel)):
        assert (foot.accessibleName(), foot.toolTip()) == (whole, ""), (foot.accessibleName(), foot.toolTip())
    held.acknowledge(held.status.run)
    _ended_history(tmp_path / "runs", "20261003T010000-training", default_store().root)
    held.recall(str(default_store().root))
    said = ("Training stopped. Sun 11 Oct, 12:31. The 20,480,000 simulations are kept; the training is kept up to "
            "epoch 62, so you can resume it.")
    assert (foot.accessibleName(), foot.toolTip()) == (said, said), (foot.accessibleName(), foot.toolTip())


def _open_last_run(window, run):
    """Home opened, and its "Last runs" row of the run ``run`` clicked."""
    window.go_to("home")
    rows = [row.run for row in window._home_facts().runs]
    view = window.part("home").runs_table.view
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier,
                     view.visualRect(view.model().index(rows.index(run), 0)).center())


def test_a_row_of_last_runs_for_the_live_run_opens_its_page_and_leaves_its_end_to_come(tmp_path):
    """During a run, Home's "Last runs" lists it, running, and its row opens its page; the run is not seen by it, nor
    by the run's controller asked to see it, since its end is still to come: its history still says that nobody has
    seen its end, so that a PRISM that closed then would say it at the next launch. At its end, its page in sight in
    the window in front sees it."""
    import shutil
    from core.artifacts import ArtifactStore, use_store
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.run import history
    app = qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    folder, root = tmp_path / "runs", tmp_path / "Artifacts"
    with use_store(ArtifactStore(root)):
        window = build_window()
        try:
            _shown_off_screen(window)
            with _in_front(window):
                stand_in = StandIn()
                start_run(window.panel(InferPanel), stand_in)
                run = held.status.run
                _open_last_run(window, run)
                during = history.read(folder / f"{run}.json")
                assert (window.current_place(), held.is_live(), during["outcome"], during["acknowledged"]) == (
                    ("inference", "infer"), True, "running", False), "a row of Last runs wrote the live run seen"
                held.acknowledge(run)                     # asked of the run's controller itself, the window aside
                assert (held.is_live(), history.read(folder / f"{run}.json")["acknowledged"]) == (True, False), (
                    "the run's controller wrote the live run seen")
                crashed = tmp_path / "crashed"            # the file as a PRISM that closed now would leave it
                crashed.mkdir()
                shutil.copy(folder / f"{run}.json", crashed / f"{run}.json")
                assert (history.close_unseen(crashed),
                        history.newest_unseen(crashed, records_root=str(root))["id"]) == ((run,), run), (
                    "a PRISM that closed during the run would not say it at the next launch")
                stand_in.release()
                turn_until(app, lambda: not held.is_live())
                assert (history.read(folder / f"{run}.json")["acknowledged"], held.status.state) == (True, "idle"), (
                    "the run's end, its page in sight in the window in front, was not seen")
        finally:
            window.hide()


def test_a_past_view_stands_beside_the_pages_own_run_and_holds_none_of_its_figures(tmp_path):
    """A run that is over, opened from Home's "Last runs", is drawn in its page's past view, beside the run page and
    never in its place, and holds no figures. A training that finished with a figure leaves the figure on its page;
    an older training's past view opened then shows none, the figure staying the page's own, and the finished run's
    page is as it was: "Back to the form" gives the figures back, "How the run went" above them opening the finished
    run's page. A training that then stops with batches kept keeps its page: an older run's past opened over it,
    "Back to the form" and "How the run went" bring the stopped run's page back as it was at its end, with its
    "Continue from batch N", and so does the stopped run's row, also once a run of another page has ended since,
    while the stopped run's page still offers to continue it."""
    import torch
    from core.artifacts import ArtifactStore, use_store
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.run.model import SIMULATION_ROW
    app = qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    folder, root = tmp_path / "runs", tmp_path / "Artifacts"
    older = "20261001T120000-training"
    with use_store(ArtifactStore(root)):
        _ended_history(folder, older, root, outcome="finished", acknowledged=True, started=_at(1, 12, 0),
                       ended=_at(2, 12, 0), stage="Saving", fit=None)
        window = build_window()
        host = window.part("inference").posterior_panel
        try:
            _shown_off_screen(window)
            text, finished = RunText(held), StandIn()
            start_run(host, finished, spec=_training_spec(), provide_fig_sink=True)
            finished.figure("the loss by epoch")
            turn_until(app, lambda: host.figure_stack.count() == 1)
            finished.release()
            turn_until(app, lambda: not held.is_live())
            own = host.run_view.sentence.text()
            _open_last_run(window, older)
            assert (host.run_view.mode, host.run_view.sentence.text()) == ("ended", own), (
                "an older run's past was drawn on the finished run's page")
            past = host.past_view
            assert (window.current_place(), host.results.currentWidget() is past, past.mode, past.sentence.text()) == (
                ("inference", "training"), True, "past", "Training finished on Fri 2 Oct, 12:00, after 1 day."), (
                past.sentence.text())
            assert (past.isAncestorOf(host.figure_stack), past.figures.isVisibleTo(past),
                    host.figure_stack.count()) == (False, False, 1), "the past view shows the page's own figures"
            past.back_button.click()
            assert (host.results.currentWidget() is host.figures, host.run_view.how_link.isVisibleTo(host)) == (
                True, True), "Back to the form left the page's own run out of reach"
            host.run_view.how_link.click()
            assert (host.results.currentWidget() is host.run_view, host.run_view.sentence.text()) == (
                True, own), "How the run went did not open the page's own run"

            sets = tmp_path / "simulations" / "_unnamed__20261008T190211"
            sets.mkdir(parents=True)
            torch.save({"batches_done": 6_150, "complete": False}, sets / "state.pt")
            stopped = StandIn()
            start_run(host, stopped, spec=_training_spec())
            for line in (_BUDGET, _ROTATING, _ROTATED, _writing(sets)):
                stopped.say(line)
            stopped.row(SIMULATION_ROW, 6_150, 10_000)
            turn_until(app, lambda: held.model.batches_done() == 6_150)
            held.request_stop()
            turn_until(app, lambda: not held.is_live())
            run, page = held.status.run, host.run_view

            def offered():
                return (host.results.currentWidget() is page, page.mode, page.continue_button.isVisibleTo(page),
                        page.continue_button.text())

            assert offered() == (True, "ended", True, "Continue from batch 6,150"), offered()
            _open_last_run(window, older)
            assert host.results.currentWidget() is host.past_view
            host.past_view.back_button.click()
            assert (host.results.currentWidget() is host.figures, host.run_view.how_link.isVisibleTo(host)) == (
                True, True), "Back to the form left the stopped run's page out of reach"
            host.run_view.how_link.click()
            assert offered() == (True, "ended", True, "Continue from batch 6,150"), (
                "How the run went did not bring back the stopped run's page and its offer", offered())
            _open_last_run(window, older)
            _open_last_run(window, run)
            assert offered() == (True, "ended", True, "Continue from batch 6,150"), (
                "the stopped run's row did not bring back its page and its offer", offered())
            with running(window.panel(InferPanel)):
                pass
            _open_last_run(window, run)
            assert offered() == (True, "ended", True, "Continue from batch 6,150"), (
                "once another page's run had ended, the stopped run's row lost its page and its offer", offered())
        finally:
            window.hide()


def test_during_a_training_a_row_of_an_earlier_training_leaves_the_live_page_in_sight(tmp_path):
    """While a training is live, the row of an earlier training in Home's "Last runs" opens the training's page,
    which shows the live run as it was: nothing of the past is drawn over it, and the earlier run is not seen by
    it."""
    from core.artifacts import ArtifactStore, use_store
    from core.gui.run import history
    qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    folder, root = tmp_path / "runs", tmp_path / "Artifacts"
    earlier = "20261001T120000-training"
    with use_store(ArtifactStore(root)):
        window = build_window()
        host = window.part("inference").posterior_panel
        _ended_history(folder, earlier, root, started=_at(1, 12, 0))
        try:
            _shown_off_screen(window)
            with running(host, spec=_training_spec()):
                run = held.status.run
                _open_last_run(window, earlier)
                assert (window.current_place(), host.results.currentWidget() is host.run_view, host.run_view.mode,
                        held.is_live(), held.status.run) == (("inference", "training"), True, "live", True, run), (
                    "the live training's page did not stay in sight")
                assert history.read(folder / f"{earlier}.json")["acknowledged"] is False, (
                    "the earlier run was seen though nothing of it was shown")
        finally:
            window.hide()


def test_an_end_during_windows_end_of_the_session_is_not_seen_until_it_is_cancelled(tmp_path):
    """From Windows' question to end the session until it is cancelled, nothing is seen: a run that "shut down
    anyway" stopped in that time, its page in sight in the window in front, is said at the foot and in its history
    as an end nobody has seen, so that the next launch says it. Once Windows' end is cancelled, a look sees it."""
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.run import history
    qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    window = build_window()
    try:
        _shown_off_screen(window)
        window.go_to("inference", "infer")
        with _in_front(window):
            start_run(window.panel(InferPanel), StandIn())
            run = held.status.run
            window.session_asked(SimpleNamespace(cancel=lambda: None))
            window.session_ending(True)           # "shut down anyway": the run is stopped, and the window waits
            record = history.read(tmp_path / "runs" / f"{run}.json")
            assert (held.is_live(), record["outcome"], record["stop_reason"], record["acknowledged"],
                    held.status.unacknowledged_end, window.current_place()) == (
                False, "stopped", "Windows shut down", False, True, ("inference", "infer")), (
                "an end during Windows' end of the session was seen")
            window.session_ending(False)          # cancelled after all
            window.go_to("home")
            window.go_to("inference", "infer")
            assert (history.read(tmp_path / "runs" / f"{run}.json")["acknowledged"], held.status.state) == (
                True, "idle"), "the end was not seen once Windows' end of the session was cancelled"
    finally:
        window.hide()


def test_an_end_whose_page_this_prism_does_not_have_is_seen_when_its_page_is_asked_for(tmp_path, caplog):
    """An end an earlier PRISM left unseen whose place this window does not have -- a part, or a step of one, that a
    later PRISM names otherwise -- cannot have its page opened: asked for from the foot, it is seen all the same, so
    that the foot moves on, and the window's log says its page no longer exists."""
    import logging
    from core.artifacts import default_store
    from core.gui.run import history
    qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    window = build_window()
    foot, folder, root = window.shell.rail.foot, tmp_path / "runs", default_store().root
    for run, place in (("20261003T010000-training", ["fitting room", None]),
                       ("20261004T010000-training", ["inference", "posterior"])):
        _ended_history(folder, run, root, place=place, started=_at(int(run[6:8]), 1, 0))
        held.recall(str(root))
        assert (held.status.run, foot.is_button()) == (run, True), held.status
        with caplog.at_level(logging.WARNING, logger="core.gui.main_window"):
            QTest.mouseClick(foot, Qt.LeftButton, Qt.NoModifier, foot.rect().center())
        assert (history.read(folder / f"{run}.json")["acknowledged"], held.status.state, foot._title,
                foot.is_button(), window.current_place()) == (True, "idle", "Nothing is running", False,
                                                              ("home", None)), place
        said = [record.getMessage() for record in caplog.records if record.name == "core.gui.main_window"]
        where = "/".join(part for part in place if part)
        assert said[-1:] == [f"The page of the run {run} no longer exists in this PRISM ({where}); its end is taken "
                             f"as seen."], said


def test_go_to_records_with_a_kind_opens_records_at_that_kind():
    """A record's kind opens Records listing that kind; Records opened with no kind keeps the kind last chosen."""
    qt_app()
    window = build_window()
    window.go_to("records", "posterior")
    assert window.current_place() == ("records", None) and window.part("records").kind() == "posterior"
    window.go_to("home")
    window.go_to("records")
    assert window.part("records").kind() == "posterior"
    window.go_to("records", "calibration")
    assert window.part("records").kind() == "calibration"


def test_home_is_read_again_when_opened_and_when_the_store_changes(tmp_path, monkeypatch):
    """Home reads once while the window is built and nothing more at its first show. A record deleted in
    Records is listed no more when Home is next opened, and is not read for while another place is shown; while
    Home is shown a change of the store reads it at once; opened while it is shown, it reads again."""
    from core.artifacts import ArtifactStore, use_store
    from core.gui import main_window
    from tests._fixtures import build_browse_store
    qt_app()
    ids = build_browse_store(tmp_path / "Artifacts")
    store = ArtifactStore(tmp_path / "Artifacts")
    reads, read = [], main_window._home_records
    monkeypatch.setattr(main_window, "_home_records", lambda used: (reads.append(used), read(used))[1])
    with use_store(store):
        window = build_window()
        home = window.part("home")
        try:
            _shown_off_screen(window)
            assert len(reads) == 1, "Home read again at its first show"
            first, second = [label for label in (row[0] for row in _cells(home.records_table))
                             if label.startswith("browse_")][:2]
            window.go_to("records")
            store.delete(first[len("browse_"):], ids[first[len("browse_"):]], force=True)
            window.part("records").store_changed.emit()
            assert len(reads) == 1, "Home read while another place was shown"
            window.go_to("home")
            assert len(reads) == 2 and first not in [row[0] for row in _cells(home.records_table)]
            store.delete(second[len("browse_"):], ids[second[len("browse_"):]], force=True)
            window.part("records").store_changed.emit()
            assert len(reads) == 3, "a change of the store did not read Home while it was shown"
            assert second not in [row[0] for row in _cells(home.records_table)]
            window.go_to("home")
            assert len(reads) == 4, "Home opened while it was shown did not read again"
        finally:
            window.hide()


def test_a_maximised_window_at_a_large_text_size_keeps_the_usual_layout(monkeypatch):
    """At 150 % text on a 1920 by 1080 screen (its taskbar below) the small layout begins under the screen's room,
    not under 1.5 times 700, so a window that fills the screen keeps the usual layout; one lower than that takes
    the small layout, and the rail and Home are told. Two columns are held to the screen's width, so Home sets its
    two side by side in a window that fills that screen. On a 1366 by 768 screen a window that fills the screen is
    lower than 700 and takes the small layout, and Home sets its two columns one above the other: beside the rail,
    side by side, they would be too narrow for their words. At the ordinary text size the threshold stays 700."""
    from PySide6.QtWidgets import QApplication
    from core.gui import main_window
    from tests._look_helpers import text_size
    qt_app()
    monkeypatch.setattr(main_window, "_room_on_screen", lambda: (1920 - 40, 1032 - 60))
    with text_size(1.5):
        window = build_window()
        try:
            assert (design.small_below(), design.two_columns_from()) == (972, 1410)
            _shown_off_screen(window, 1920, 1001)
            assert not window.shell._small and not window.part("home").page._small
            assert not window.part("home")._columns.stacked(), "a page as wide as the screen allows set one column"
            window.resize(1920, 971)
            QApplication.processEvents()
            assert window.shell._small and window.part("home").page._small
            assert window.shell.rail.row("home").height() == design.scaled(design.SIZE["nav_h_small"])
        finally:
            window.hide()
    monkeypatch.setattr(main_window, "_room_on_screen", lambda: (1366 - 40, 720 - 60))
    with text_size(1.5):
        window = build_window()
        try:
            assert (design.small_below(), design.two_columns_from()) == (700, 1326)
            _shown_off_screen(window, 1366, 689)
            assert window.shell._small and window.part("home")._columns.stacked()
        finally:
            window.hide()
    monkeypatch.undo()
    with text_size(1.0):
        window = build_window()
        try:
            assert design.small_below() == 700
            _shown_off_screen(window, 760, 700)
            assert not window.shell._small
            window.resize(760, 699)
            QApplication.processEvents()
            assert window.shell._small and window.part("home").page._small
        finally:
            window.hide()


def test_the_current_row_stays_in_view_when_the_rail_has_less_room():
    """At 150 % text the rail's list scrolls, and the current row stays in view: the foot's title taking a second line
    takes none of the list's room, the foot keeping its height, and when the list has less room, after the window is
    made lower and takes the small layout, the current row is brought into view."""
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.session import SbiSession
    from tests._look_helpers import text_size
    qt_app()
    with text_size(1.5):
        window = build_window()
        rail, panel = window.shell.rail, window.panel(InferPanel)
        try:
            window.part("inference").session = SbiSession(draft=object(), cfg=object(), inf_prior=object(),
                                                         posterior=object())
            window.part("inference").refresh_gates()          # every step can be opened: the last is the lowest row
            window.setMinimumSize(1, 1)
            _shown_off_screen(window, 760, 740)
            window.go_to("inference", "narrowing")
            assert window.current_place() == ("inference", "narrowing")
            assert not window.shell._small and _in_view(rail, rail.row("narrowing"))
            usual = rail.foot.height()
            with running(panel, StandIn(word="Narrowing round")):     # a title of two lines: the foot keeps its height
                QApplication.processEvents()
                assert len(rail.foot._laid_out()[0]) == 2 and rail.foot.height() == usual
                assert _in_view(rail, rail.row("narrowing")), "the foot grew over the current row"
            window.go_to("help")
            window.resize(760, 600)                            # a lower window, in the small layout
            QApplication.processEvents()
            assert window.shell._small and _in_view(rail, rail.row("help")), "a lower window hid the current row"
        finally:
            window.hide()


def test_the_current_row_stays_in_view_when_a_step_above_it_takes_a_second_line(tmp_path, monkeypatch):
    """In a low window at 150 % text the open step, the last of the chain, stays in view when a step above it takes
    its second line again (the inference step becomes the step in hand once the session holds no observation): the
    list grows while the room it has stays as it was. The checks are not read here, as the round's reading would read
    them, so that step 4 waits for its reading and is not the step in hand."""
    from core.artifacts import ArtifactStore, use_store
    from core.gui.session import SbiSession
    from tests._fixtures import build_browse_store
    from tests._look_helpers import text_size
    qt_app()
    build_browse_store(tmp_path / "Artifacts")
    made = SimpleNamespace(created="2026-10-03T14:02:00+00:00")

    def held(kind, ident):
        return SimpleNamespace(kind=kind, id=ident, name=kind, manifest=made,
                               posterior=SimpleNamespace(truncation=None))

    with use_store(ArtifactStore(tmp_path / "Artifacts")), text_size(1.5):
        window = build_window()
        rail, inference = window.shell.rail, window.part("inference")
        monkeypatch.setattr(inference, "read_checks", lambda: None)
        try:
            inference.session = SbiSession(draft=SimpleNamespace(model="NADROWSKI"), cfg=object(),
                                           inf_prior=held("prior", "p1"), posterior=held("posterior", "q1"),
                                           observation=held("observation", "o1"))
            inference.refresh_gates()
            window.setMinimumSize(1, 1)
            _shown_off_screen(window, 760, 600)
            window.go_to("inference", "narrowing")
            one_line = rail.row("infer").height()
            assert window.shell._small and window.current_place() == ("inference", "narrowing") and _in_view(
                rail, rail.row("narrowing"))
            inference.session.observation = None
            inference.refresh_gates()
            QApplication.processEvents()                        # the rows' own layouts settle
            assert rail.row("infer").height() > one_line, "the inference step kept one line"
            assert window.current_place() == ("inference", "narrowing")
            assert _in_view(rail, rail.row("narrowing")), "a step above the open one grew over it"
        finally:
            window.hide()


def test_the_mounted_rail_marks_one_row_for_every_place():
    """In the window, whatever place is open, the accent's bar stands in one row of the rail: the row of the
    step open while Parameter inference is open, or else of the part open, down that whole row but for the open
    part's hairlines, which lie over the row's top or bottom edge where the row stands at the top or the bottom of
    the open part, and nowhere else."""
    from tests._look_helpers import _image
    qt_app()
    window = build_window()
    rail = window.shell.rail
    accent = design.colour("accent").rgb()
    places = [(place.key, None) for place in keys.PARTS] + [("inference", step.key) for step in keys.STEPS]
    try:
        _shown_off_screen(window, 760, 740)
        for part, step in places:
            window.go_to(part, step)
            image = _image(rail.width(), rail.height(), 1.0)
            rail.render(image)
            marked = [y for y in range(image.height()) if image.pixel(0, y) == accent]
            shown, page = window.current_place()
            row = rail.row(page if shown == "inference" else shown)
            top = row.mapTo(rail, QPoint(0, 0)).y()
            block = rail.row(shown).parentWidget()
            above = row.mapTo(block, QPoint(0, 0)).y()
            under = block.height() - above - row.height()
            hair = design.SIZE["hair"]              # the open part's lines lie over the row's top and bottom edge
            first = top + (hair if above == 0 else 0)
            end = top + row.height() - (hair if under == 0 and shown != "help" else 0)
            assert marked == list(range(first, end)), (part, step)
    finally:
        window.hide()


def test_home_is_told_the_small_layout_through_the_shell():
    """The shell tells Home the window's layout: in the small one its head keeps no sentence, in the usual one
    the sentence is back."""
    qt_app()
    window = build_window()
    home = window.part("home")
    window.shell.set_small(True)
    assert home._head.sentence.isHidden()
    window.shell.set_small(False)
    assert not home._head.sentence.isHidden()


def test_a_part_added_to_a_low_window_is_told_so_at_once():
    """A part the shell is handed while the window is low is told the small layout as it is added; in the usual
    layout it is told nothing. A name held already is refused."""
    from PySide6.QtWidgets import QWidget
    from core.gui.screens.shell import Shell
    qt_app()
    shell = build_part(Shell)
    told = {"usual": [], "low": []}
    usual = QWidget()
    usual.set_small = told["usual"].append
    shell.add_part("usual", usual)
    shell.set_small(True)
    low = QWidget()
    low.set_small = told["low"].append
    shell.add_part("low", low)
    assert told == {"usual": [True], "low": [True]}
    with pytest.raises(ValueError):
        shell.add_part("low", QWidget())


def test_a_part_held_in_the_place_of_another_stands_where_it_stood():
    """A part the shell holds in place of another stands where that one stood in the stack, in sight when that one
    was, and is told the small layout at once while the window is low; the part it replaces is handed back, out of
    the stack. A name the shell does not hold is refused."""
    from PySide6.QtWidgets import QWidget
    from core.gui.screens.shell import Shell
    qt_app()
    shell = build_part(Shell)
    first, second, third, told = QWidget(), QWidget(), QWidget(), []
    for name, widget in (("first", first), ("second", second), ("third", third)):
        shell.add_part(name, widget)
    shell.show_part("second")
    shell.set_small(True)
    again = QWidget()
    again.set_small = told.append
    assert shell.replace_part("second", again) is second
    assert [shell.stack.widget(n) for n in range(shell.stack.count())] == [first, again, third]
    assert (shell.part_widget("second"), shell.stack.currentWidget(), told) == (again, again, [True])
    assert shell.replace_part("third", QWidget()) is third and shell.stack.currentWidget() is again
    with pytest.raises(KeyError):
        shell.replace_part("nowhere", QWidget())


def test_help_shows_the_help_text_that_settings_held():
    """Help shows its heading, "Help", over the help text Settings used to hold, built here now: the title of its
    one section, and every word of the help text, in a viewer at least as tall as the look asks. The one other
    heading of the page is that of the keys, under the text."""
    from PySide6.QtGui import QTextDocument
    from PySide6.QtWidgets import QLabel
    from core.gui.screens import help_screen, settings_screen
    qt_app()
    window = build_window()
    viewer = window.part("help").viewer
    shown = viewer.toPlainText()
    titles = ["Parameter Inference"]
    assert [title for _module, title in help_screen._HELP_SECTIONS] == titles, "Help lost or gained a section"
    assert all(title in shown for title in titles), shown[:200]
    written = QTextDocument()
    written.setHtml(help_screen.help_text())
    assert shown == written.toPlainText()
    assert viewer.minimumHeight() == design.HELP_VIEWER_MIN_H and viewer.isReadOnly()
    assert [label.text() for label in window.part("help").findChildren(QLabel)] == ["Help", "Keys"]
    assert not hasattr(settings_screen, "help_text"), "the help text is built in two places"


def test_settings_holds_the_appearance_and_this_computer():
    """Settings is a page of two headed sections and no boxes, its heading with no sentence under it: "Appearance",
    with the three choices and the line on the text size, and "This computer"; no help text, no list of models and no
    button that opens the model builder."""
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QGroupBox, QPushButton, QRadioButton, QTextBrowser
    from core.gui.widgets.page import Page, PageHead, Scroller
    from core.gui.widgets.ruled import SectionHead
    qt_app()
    window = build_window()
    settings = window.part("settings")
    assert settings.findChildren(QGroupBox) == []
    assert [head.label.text() for head in settings.findChildren(SectionHead)] == ["Appearance", "This computer"]
    head, = settings.findChildren(PageHead)
    assert (head.title.text(), head.sentence.plain_text()) == ("Settings", "")
    assert len(settings.findChildren(Page)) == len(settings.findChildren(Scroller)) == 1
    assert [button.text() for button in settings.findChildren(QRadioButton)] == [
        "Follow Windows", "Light", "Dark", "No limit", "Limit each batch to"]
    assert [button.text() for button in settings.findChildren(QPushButton)] == ["Read now"]
    assert "Text size follows the text size set in Windows." in [
        line.plain_text() for line in settings.findChildren(Sentence)]
    assert settings.findChildren(QTextBrowser) == []
    box = settings.limit_field
    assert (box.alignment() & Qt.AlignRight, box.width(), box.minimumWidth(), box.maximumWidth()) == (
        Qt.AlignRight, design.scaled(120), design.scaled(120), design.scaled(120))
    assert QFont.Tag.fromString("tnum") in box.font().featureTags(), "the digits of the box are not of equal width"
    assert box.accessibleName() == "Limit each batch to, in GiB"
    assert settings.limit_unit.text() == "GiB"
    assert settings.awake_box.text() == "Keep this computer awake while a run is live"


def _settings_page():
    """Settings alone, its appearance going nowhere."""
    from core.gui.screens.settings_screen import SettingsScreen
    return build_part(SettingsScreen, on_mode=lambda _mode: None)


def _type_the_limit(field, text):
    """``text`` typed in the field of the memory limit as a person types it, each key through the field's own rule of
    what can stand there, then Enter."""
    field.clear()
    QTest.keyClicks(field, text)
    QTest.keyClick(field, Qt.Key_Return)


def _each_reading_of_the_last_run(monkeypatch):
    """Every reading of the run history for the last run on this computer from now on, each as what it was handed."""
    from core.gui.run import history
    reads = []
    for name in ("last_on", "last_measured_on"):
        monkeypatch.setattr(history, name, lambda *args, read=getattr(history, name): reads.append(args) or read(*args))
    return reads


def _each_write(monkeypatch):
    """Every value remembered from now on, each as its key and its value."""
    from core.gui import remembered
    kept, written = remembered.put, []

    def put(key, value):
        written.append((key, value))
        return kept(key, value)

    monkeypatch.setattr(remembered, "put", put)
    return written


@pytest.mark.parametrize("typed, line", (
    ("", "The field is empty. In force, unchanged: 6 GiB. To run without a limit, choose 'No limit'."),
    ("6,5", "Use a point as the decimal sign. In force, unchanged: 6 GiB."),
    ("-", "That is not a number. In force, unchanged: 6 GiB."),
    ("e", "That is not a number. In force, unchanged: 6 GiB."),
    ("1e999", "That is not a number. In force, unchanged: 6 GiB."),
    ("1e300", "That is too large. In force, unchanged: 6 GiB."),
    ("2e299", "That is too large. In force, unchanged: 6 GiB."),
    ("0", "The limit must be above 0. To run without a limit, choose 'No limit'."),
    ("-2", "The limit must be above 0. To run without a limit, choose 'No limit'."),
    ("-1e300", "The limit must be above 0. To run without a limit, choose 'No limit'.")))
def test_a_mistyped_limit_is_not_applied_and_says_why(typed, line, monkeypatch):
    """A blank, a comma, what is no number, a value that is not finite, one so large that the planner cannot turn it
    into a count of bytes, a 0 or a negative is not applied when editing ends: the limit stays what it was, nothing is
    stored, and the line beside the field says why, the box marked. A good
    number then takes the line back, is applied and stored once, however often editing ends on it."""
    from core import config
    from core.SBI import pipeline
    from core.gui import memory_limit
    monkeypatch.delenv(pipeline.VRAM_CEILING_ENV, raising=False)
    memory_limit.set_memory_limit(6.0)
    page, written = _settings_page(), _each_write(monkeypatch)
    field = page.limit_field
    assert (page.limited.isChecked(), field.text(), page.in_force.plain_text()) == (True, "6", "In force: 6 GiB.")
    _type_the_limit(field, typed)
    assert page.limit_line.plain_text() == line
    assert not page.limit_line.isHidden(), "the line beside the field stayed hidden"
    assert field.error() == line, "the box is not marked"
    assert (config.SIM_VRAM_CEILING_GIB, written) == (6.0, []), "a mistyped limit was applied"
    assert page.in_force.plain_text() == "In force: 6 GiB."
    _type_the_limit(field, "7.5")
    QTest.keyClick(field, Qt.Key_Return)
    field.editingFinished.emit()
    assert (page.limit_line.plain_text(), page.limit_line.isHidden(), field.error()) == ("", True, "")
    assert (config.SIM_VRAM_CEILING_GIB, page.in_force.plain_text()) == (7.5, "In force: 7.5 GiB.")
    assert written == [(f"computer/{memory_limit.computer()}/memory_limit_gib", "7.5")], "stored once for each change"


def test_a_mistyped_limit_with_no_limit_in_force_says_so():
    """With no limit in force the line says so where it would say the limit."""
    page = _settings_page()
    page.limited.click()
    assert (page.limit_field.isEnabled(), page.limit_line.isHidden()) == (True, True), "a press of it is no error"
    _type_the_limit(page.limit_field, "6,5")
    assert page.limit_line.plain_text() == "Use a point as the decimal sign. In force, unchanged: no limit."
    assert page.in_force.plain_text() == "In force: no limit."


def test_the_two_options_apply_a_limit_and_take_it_away(monkeypatch):
    """"No limit" is a choice of its own: pressing it takes the limit away, takes back what was said beside the field
    and greys the field. Pressing "Limit each batch to" opens the field, and a good number it holds is applied at once;
    one that is not good is judged at once; a blank one waits for the person to type. A keystroke applies nothing."""
    from core import config
    from core.SBI import pipeline
    from core.gui import memory_limit
    monkeypatch.delenv(pipeline.VRAM_CEILING_ENV, raising=False)
    page, written = _settings_page(), _each_write(monkeypatch)
    key = f"computer/{memory_limit.computer()}/memory_limit_gib"
    assert (page.no_limit.isChecked(), page.limit_field.isEnabled()) == (True, False)
    given = _given(monkeypatch)
    page.limited.click()
    assert (written, page.limit_field.isEnabled(), page.limit_field.text()) == ([], True, "")
    assert (page.limit_field, Qt.OtherFocusReason) in given, "the option left the keyboard where it was"
    QTest.keyClicks(page.limit_field, "6")
    assert (config.SIM_VRAM_CEILING_GIB, written) == (0.0, []), "a keystroke applied the limit"
    QTest.keyClick(page.limit_field, Qt.Key_Return)
    assert (config.SIM_VRAM_CEILING_GIB, written) == (6.0, [(key, "6")])
    page.no_limit.click()
    assert (config.SIM_VRAM_CEILING_GIB, written[-1]) == (0.0, (key, "none"))
    assert (page.limit_field.isEnabled(), page.limit_field.text()) == (False, "6"), "it keeps what it held, greyed"
    assert page.in_force.plain_text() == "In force: no limit."
    page.limit_field.editingFinished.emit()
    assert config.SIM_VRAM_CEILING_GIB == 0.0, "the field was judged under the other option"
    page.limited.click()
    assert (config.SIM_VRAM_CEILING_GIB, written[-1]) == (6.0, (key, "6")), "the number the field held was not applied"
    page.limit_field.setText("-")
    QTest.keyClick(page.limit_field, Qt.Key_Return)
    assert page.limit_line.plain_text() == "That is not a number. In force, unchanged: 6 GiB."
    page.no_limit.click()
    assert (page.limit_line.isHidden(), page.limit_field.error()) == (True, ""), "the line outlived its field"
    page.limited.click()
    assert (config.SIM_VRAM_CEILING_GIB, page.limit_line.plain_text()) == (
        0.0, "That is not a number. In force, unchanged: no limit."), "what the field holds is judged as its option is"
    page.limit_field.setText("6")
    QTest.keyClick(page.limit_field, Qt.Key_Return)
    assert page.limit_field.error() == ""
    page.limit_field.setText("6,5")
    page.limit_field.editingFinished.emit()
    assert page.limit_field.own_error() != "", "the comma was not refused, so this says nothing"
    page.no_limit.click()
    field = page.limit_field
    assert (field.isEnabled(), field.error(), field.property("state"), field.toolTip(), field.accessibleDescription()) == (
        False, "", "", "", ""), "a greyed box stands in error, which nothing can mend"
    assert page.limit_line.isHidden()


@pytest.mark.parametrize("variable, chosen, line, free", (
    ("6.5", 6.0, "Set outside PRISM by PRISM_VRAM_CEILING_GIB = 6.5. It takes precedence; the limit remembered here "
                 "(6 GiB) is not in use.", False),
    ("0", 6.0, "Set outside PRISM by PRISM_VRAM_CEILING_GIB = 0, which means no limit. It takes precedence; the limit "
               "remembered here (6 GiB) is not in use.", False),
    ("-2", 6.0, "Set outside PRISM by PRISM_VRAM_CEILING_GIB = -2, which means no limit. It takes precedence; the "
                "limit remembered here (6 GiB) is not in use.", False),
    ("6.5", None, "Set outside PRISM by PRISM_VRAM_CEILING_GIB = 6.5. It takes precedence; no limit is remembered "
                  "here.", False),
    ("6,5", 6.0, "PRISM_VRAM_CEILING_GIB is set to '6,5', which is not a number. PRISM ignores it. In force: 6 GiB.",
     True),
    ("abc", None, "PRISM_VRAM_CEILING_GIB is set to 'abc', which is not a number. PRISM ignores it. In force: no "
                  "limit.", True),
    ("inf", 6.0, "PRISM_VRAM_CEILING_GIB is set to 'inf', which is not a number. PRISM ignores it. In force: 6 GiB.",
     True),
    ("nan", None, "PRISM_VRAM_CEILING_GIB is set to 'nan', which is not a number. PRISM ignores it. In force: no "
                  "limit.", True),
    ("   ", 6.0, "In force: 6 GiB.", True)))
def test_a_number_in_the_environment_takes_precedence_and_says_so(variable, chosen, line, free, monkeypatch):
    """A number in the variable decides: the options and the field are greyed and the line says what decides, and that
    the limit remembered is not in use, with a word for a number that means no limit. A variable that holds no number,
    a word, an infinity or a NaN, is ignored, and the line says that too and what is in force; the options stay free."""
    from core.SBI import pipeline
    from core.gui import memory_limit
    monkeypatch.delenv(pipeline.VRAM_CEILING_ENV, raising=False)
    memory_limit.set_memory_limit(chosen)
    monkeypatch.setenv(pipeline.VRAM_CEILING_ENV, variable)
    page = _settings_page()
    assert page.in_force.plain_text() == line
    assert (page.no_limit.isEnabled(), page.limited.isEnabled(), page.limit_field.isEnabled()) == (
        free, free, free and chosen is not None)
    assert (page.limited if chosen is not None else page.no_limit).isChecked(), "the options show the limit remembered"


def test_the_note_says_what_the_limit_does_and_gives_no_advice():
    """The note under the options says what a limit does and what no limit means, in these words, and gives no advice:
    no figure to set, nothing about an idle card, nothing that fits."""
    from core.gui.widgets.page import Sentence
    said = [line.plain_text() for line in _settings_page().findChildren(Sentence)]
    assert ("A lower limit makes PRISM split a batch into smaller pieces, which takes longer and changes nothing in "
            "what is simulated. A limit above what PRISM would plan anyway changes nothing. With no limit, PRISM plans "
            "from the free-memory figure Windows gives it, which can count memory other programs are using as "
            "free.") in said
    assert ("Memory limit. The most graphics-card memory one batch of simulations may plan to use.") in said
    assert ("PRISM asks Windows not to go to sleep from the start of a run until it ends. The screen may still turn off. "
            "Shutting down or signing out is separate: Windows then shows PRISM's reason and waits for your answer, "
            "whatever this switch says.") in said
    whole = " ".join(said).lower()
    assert not [word for word in ("idle card", "fits", "minus", "only if", "recommend") if word in whole]


def test_free_memory_is_read_only_on_a_press_and_off_the_windows_thread(tmp_path, monkeypatch):
    """The free memory is read only when its button is pressed, by the program that reads it truly, unchanged, on a
    thread of its own: never as the page is built or shown, and no card and no program is touched then. A press while a
    reading is under way starts no second one. The sentence says the figure and the moment by the clock of the runs, and
    the button offers to read again; a reading that finds no card says so, and offers the same."""
    import threading
    from PySide6.QtCore import QThreadPool, QTimer
    from core.artifacts import provenance
    app = qt_app()
    _held, clock = _on_the_runs_clock(tmp_path, _at(6, 12, 4))
    calls = _card_and_programs(monkeypatch)
    threads, answers, gate = [], [12.48, None], threading.Event()

    def reader():
        threads.append(threading.current_thread())
        gate.wait(10)
        return answers.pop(0)

    monkeypatch.setattr(provenance, "_nvidia_smi_free_gib", reader)
    window = build_window()
    try:
        _shown_off_screen(window)
        window.go_to("settings")
        QApplication.processEvents()
        page = window.part("settings")
        with running():
            pass
        turn_until(app, lambda: not controller().is_live())
        assert (threads, calls) == ([], []), "the page read the card as it was built or shown, or as a run ended"
        assert (page.free_memory.plain_text(), page.read_button.text()) == (
            "Free graphics-card memory: not read yet.", "Read now")
        page.read_button.click()
        turn_until(app, lambda: threads)
        assert threads[0] is not threading.main_thread(), "the program ran on the window's thread"
        page.read_button.click()
        gate.set()
        turn_until(app, lambda: page.read_button.text() == "Read again")
        assert len(threads) == 1, "a press during a reading started a second one"
        assert page.free_memory.plain_text() == "Free graphics-card memory: 12.5 GiB, read 6 Oct 2026, 12:04."
        clock.advance(3600)
        gate.clear()
        page.read_button.click()
        turn_until(app, lambda: len(threads) == 2)
        gate.set()
        turn_until(app, lambda: "could not" in page.free_memory.plain_text())
        assert page.free_memory.plain_text() == "Free graphics-card memory: could not be read."
        assert (page.read_button.text(), calls) == ("Read again", [])
        assert not page.findChild(QTimer).isActive(), "the timer ticks on after the answer"
    finally:
        gate.set()
        QThreadPool.globalInstance().waitForDone(10000)
        window.hide()


def test_a_late_answer_of_the_free_memory_reading_is_dropped(monkeypatch):
    """A reading whose page has gone answers nothing: its thread ends with no error and nothing reaches the page, for it
    touches nothing of the toolkit: a signal sent on its thread from an object the window's thread is deleting ends the
    process. The timer that looks for the answer goes with the page, and stops with the answer, so that nothing ticks
    once a reading is over."""
    import ast
    import threading
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent, QThreadPool, QTimer
    from core.artifacts import provenance
    from core.gui.screens import settings_screen
    from tests._fixtures import code_only
    app = qt_app()
    raised, began, gate = [], threading.Event(), threading.Event()

    def reader():
        began.set()
        gate.wait(10)
        return 12.5

    monkeypatch.setattr(provenance, "_nvidia_smi_free_gib", reader)
    monkeypatch.setattr(sys, "excepthook", lambda *error: raised.append(error))
    held = ast.parse(code_only(settings_screen._FreeMemoryReading.run))
    named = {node.attr for node in ast.walk(held) if isinstance(node, ast.Attribute)}
    named |= {node.id for node in ast.walk(held) if isinstance(node, ast.Name)}
    assert named == {"self", "_answer", "append", "provenance", "_nvidia_smi_free_gib"}, "a reading touches the toolkit"
    assert 0 < settings_screen.READING_LOOK_MS <= 100, "a person waits this long at each press"
    page = _settings_page()
    assert not page.findChild(QTimer).isActive(), "a timer ticks before any press"
    try:
        page.read_button.click()
        assert page.findChild(QTimer).isActive(), "nothing looks for the answer"
        assert began.wait(10), "the reading did not start"
        page.deleteLater()
        QCoreApplication.sendPostedEvents(page, QEvent.DeferredDelete)
        assert not shiboken6.isValid(page)
    finally:
        gate.set()
    assert QThreadPool.globalInstance().waitForDone(10000), "the reading did not end"
    app.processEvents()
    assert raised == [], "an answer that came too late raised"


def test_a_setting_that_could_not_be_remembered_says_so(monkeypatch):
    """A settings file that cannot be written stops nothing: the limit and the switch are in force. But they will not be
    there at the next launch, and the page says so where a person reads it; a change that reaches the file takes that
    back. The real file is made read-only, as a person or a synchronising program makes it."""
    import os
    import stat
    from pathlib import Path
    from core import config
    from core.gui import memory_limit, settings as st
    monkeypatch.setattr(this_computer, "on_windows", lambda: True)
    memory_limit.set_memory_limit(4.0)
    path = Path(st.settings().fileName())
    page = _settings_page()
    assert page.not_kept.isHidden()
    os.chmod(path, stat.S_IREAD)
    try:
        assert memory_limit.set_memory_limit(5.0) is False, "a write that failed was said to have reached the file"
        memory_limit.set_memory_limit(4.0)
        page.no_limit.click()
        assert (config.SIM_VRAM_CEILING_GIB, page.not_kept.isHidden()) == (0.0, False), "the page said nothing"
        assert page.not_kept.plain_text() == ("What you just set could not be remembered: the settings file cannot be "
                                              "written. It holds until PRISM closes.")
        assert b"memory_limit_gib=4" in path.read_bytes(), "the write reached the file"
    finally:
        os.chmod(path, stat.S_IWRITE)
    page.limited.click()
    assert (config.SIM_VRAM_CEILING_GIB, page.not_kept.isHidden()) == (4.0, True), "the sentence outlived its trouble"
    os.chmod(path, stat.S_IREAD)
    try:
        page.awake_box.click()
        assert (controller().keep_awake_wish(), page.not_kept.isHidden()) == (False, False), "the page said nothing"
        assert b"keep_awake" not in path.read_bytes(), "the write reached the file"
        assert memory_limit.set_keep_awake_wish(False) is False, "a write that failed was said to have reached the file"
    finally:
        os.chmod(path, stat.S_IWRITE)
    page.awake_box.click()
    assert (controller().keep_awake_wish(), page.not_kept.isHidden()) == (True, True), "the sentence stayed"


_ENDED = _at(5, 9, 12).isoformat()


@pytest.mark.parametrize("fields, sentence", (
    ({"name": "retrain", "ended": _ENDED, "memory_limit": {"gib": 6.0, "source": "setting", "computer": "LAB-PC"},
      "health": {"memory_peak": 5.4}},
     "The last run on this computer (retrain, ended 5 Oct 2026, 09:12) ran with a limit of 6 GiB. Its largest batch "
     "held 5.4 GiB."),
    ({"name": "retrain", "ended": _ENDED, "memory_limit": {"gib": None, "source": "none", "computer": "LAB-PC"}},
     "The last run on this computer (retrain, ended 5 Oct 2026, 09:12) ran with no limit."),
    ({"name": "retrain", "ended": _ENDED, "memory_limit": {"gib": 6.5, "source": "setting", "computer": "LAB-PC"},
      "health": {"memory_peak": 5.4, "out_of_memory": True}},
     "The last run on this computer (retrain, ended 5 Oct 2026, 09:12) ran with a limit of 6.5 GiB. Its largest batch "
     "held 5.4 GiB. It ended for lack of graphics-card memory."),
    ({"name": "", "ended": _ENDED, "memory_limit": {"gib": 6.0, "source": "environment", "computer": "LAB-PC"},
      "health": {"memory_peak": None, "out_of_memory": False}},
     "The last run on this computer (ended 5 Oct 2026, 09:12) ran with a limit of 6 GiB."),
    ({"name": "retrain", "last_heard": _ENDED, "outcome": "not seen to end",
      "memory_limit": {"gib": 6.0, "source": "setting", "computer": "LAB-PC"}},
     "The last run on this computer (retrain, last heard 5 Oct 2026, 09:12) ran with a limit of 6 GiB."),
    ({"memory_limit": {"gib": 6.0, "source": "setting", "computer": "LAB-PC"}},
     "The last run on this computer ran with a limit of 6 GiB."),
    ({"name": "retrain", "ended": _ENDED, "memory_limit": {"gib": 6.25, "source": "setting", "computer": "LAB-PC"},
      "health": {"memory_peak": 5.43}},
     "The last run on this computer (retrain, ended 5 Oct 2026, 09:12) ran with a limit of 6.25 GiB. Its largest batch "
     "held 5.4 GiB.")),
    ids=("limited", "no limit", "out of memory", "unnamed", "not seen to end", "no name and no end", "the two figures"))
def test_the_last_run_sentence_reads_the_newest_run_of_this_computer(fields, sentence, tmp_path, monkeypatch):
    """What the last run on this computer ran with is read as the page is shown, from the newest history file that names
    this computer: a newer file of another computer is passed over, and so are a newer file of the older shape, which
    names no computer, and a newer one that is torn. An older run of this computer is not it. What the file does not
    hold is left out of the sentence, with no number invented. Read once until a run has ended."""
    import socket
    from tests._fixtures import write_history
    _on_the_runs_clock(tmp_path, _at(20, 12, 0))
    monkeypatch.setattr(socket, "gethostname", lambda: "LAB-PC")
    folder = tmp_path / "runs"
    limit = {"gib": 2.0, "source": "setting", "computer": "LAB-PC"}
    write_history(folder, id="20261001T090000-training", word="Training", started=_at(1, 9, 0), name="older",
                  ended=_at(1, 12, 0), memory_limit=limit)
    write_history(folder, id="20261003T090000-training", word="Training", started=_at(3, 9, 0), **fields)
    write_history(folder, id="20261004T090000-training", word="Training", started=_at(4, 9, 0), name="elsewhere",
                  ended=_at(4, 12, 0), memory_limit={"gib": 9.0, "source": "setting", "computer": "OTHER-PC"})
    write_history(folder, id="20261006T090000-training", word="Training", started=_at(6, 9, 0), name="older shape",
                  ended=_at(6, 12, 0), memory_limit=6.0)
    write_history(folder, id="20261007T090000-training", word="Training", started=_at(7, 9, 0), name="none at all",
                  ended=_at(7, 12, 0), memory_limit=None)
    (folder / "20261008T090000-training.json").write_bytes(b'{"id": "20261008T090000-training", "star')
    reads = _each_reading_of_the_last_run(monkeypatch)
    window = build_window()
    try:
        page = window.part("settings")
        assert (reads, page.last_run.plain_text()) == ([], ""), "the page read the history as it was built"
        _shown_off_screen(window)
        window.go_to("settings")
        QApplication.processEvents()
        assert page.last_run.plain_text() == sentence
        window.go_to("home")
        window.go_to("settings")
        QApplication.processEvents()
        assert reads == [(folder, "LAB-PC")] * 2, "the history was read again though no run has ended"
    finally:
        window.hide()


def test_no_run_of_this_computer_is_said_for_older_files_and_for_none(tmp_path, monkeypatch):
    """A history with only files of the older shape and of another computer holds no run of this computer, and neither
    does a computer with no name, whose runs name none: no file is taken for its own."""
    import socket
    from core.gui.run import ends, history
    from tests._fixtures import write_history
    monkeypatch.setattr(socket, "gethostname", lambda: "LAB-PC")
    folder = tmp_path / "runs"
    assert history.last_on(folder, "LAB-PC") is None, "no folder of runs yet"
    assert ends.last_run_sentence(None) == "No run on this computer has been recorded yet."
    write_history(folder, id="20261006T090000-training", word="Training", started=_at(6, 9, 0), memory_limit=6.0)
    write_history(folder, id="20261007T090000-training", word="Training", started=_at(7, 9, 0),
                  memory_limit={"gib": 6.0, "source": "setting", "computer": "OTHER-PC"})
    write_history(folder, id="20261008T090000-training", word="Training", started=_at(8, 9, 0),
                  health={"memory_peak": 5.0}, memory_limit={"gib": 6.0, "source": "setting", "computer": ""})
    assert history.last_on(folder, "LAB-PC") is None
    assert history.last_on(folder, "") is None, "a computer with no name took a file that names none for its own"
    assert history.last_measured_on(folder, "") is None, "the same, of a run that measured"


def test_the_last_run_that_measured_its_batches_is_said_when_the_last_did_not(tmp_path, monkeypatch):
    """An inference after a training measures no batch, and what the training measured is what a person setting the
    limit wants: the page says it, with which run it was, the newest of this computer that measured, not an older one,
    not another computer's, and not one that said 0 or what is no size, which measured nothing. A last run that measured
    its own says only that, and the sentence that one ended for lack of memory stays with the run it is said of. A
    measured run of neither name nor date takes no brackets."""
    import socket
    from core.gui.run import ends
    from tests._fixtures import write_history
    _on_the_runs_clock(tmp_path, _at(20, 12, 0))
    monkeypatch.setattr(socket, "gethostname", lambda: "LAB-PC")
    folder = tmp_path / "runs"
    limit = {"gib": 6.0, "source": "setting", "computer": "LAB-PC"}
    training = {"name": "retrain", "ended": _ENDED, "memory_limit": limit, "health": {"memory_peak": 5.4}}
    write_history(folder, id="20261001T090000-training", word="Training", started=_at(1, 9, 0), name="older",
                  ended=_at(1, 12, 0), memory_limit=limit, health={"memory_peak": 1.0})
    write_history(folder, id="20261005T080000-training", word="Training", started=_at(5, 8, 0), **training)
    write_history(folder, id="20261005T100000-training", word="Training", started=_at(5, 10, 0), name="elsewhere",
                  ended=_at(5, 11, 0), health={"memory_peak": 9.0},
                  memory_limit={"gib": 9.0, "source": "setting", "computer": "OTHER-PC"})
    write_history(folder, id="20261005T120000-training", word="Training", started=_at(5, 12, 0), name="said nought",
                  ended=_at(5, 13, 0), memory_limit=limit, health={"memory_peak": 0})
    write_history(folder, id="20261005T140000-training", word="Training", started=_at(5, 14, 0), name="said words",
                  ended=_at(5, 15, 0), memory_limit=limit, health={"memory_peak": "a lot"})
    write_history(folder, id="20261006T080000-inference", word="Inference", started=_at(6, 8, 0), name="cell_3",
                  ended=_at(6, 9, 0), memory_limit=limit)
    window = build_window()
    try:
        _shown_off_screen(window)
        window.go_to("settings")
        QApplication.processEvents()
        assert window.part("settings").last_run.plain_text() == (
            "The last run on this computer (cell_3, ended 6 Oct 2026, 09:00) ran with a limit of 6 GiB. The last run "
            "that measured its batches (retrain, ended 5 Oct 2026, 09:12): the largest held 5.4 GiB.")
    finally:
        window.hide()
    assert ends.last_run_sentence(training, training) == (
        "The last run on this computer (retrain, ended 5 Oct 2026, 09:12) ran with a limit of 6 GiB. Its largest batch "
        "held 5.4 GiB.")
    failed = {"name": "cell_4", "memory_limit": limit, "health": {"out_of_memory": True}}
    assert ends.last_run_sentence(failed, training) == (
        "The last run on this computer (cell_4) ran with a limit of 6 GiB. It ended for lack of graphics-card memory. "
        "The last run that measured its batches (retrain, ended 5 Oct 2026, 09:12): the largest held 5.4 GiB.")
    assert ends.last_run_sentence(failed, None).endswith("It ended for lack of graphics-card memory.")
    assert ends.last_run_sentence(failed, {"health": {"memory_peak": 5.4}}) == (
        "The last run on this computer (cell_4) ran with a limit of 6 GiB. It ended for lack of graphics-card memory. "
        "The last run that measured its batches: the largest held 5.4 GiB.")


def test_a_settings_page_built_during_a_run_comes_up_locked(tmp_path, monkeypatch):
    """A Settings first built during a run comes up as one built before it stands: the limit, its field and the reading
    of the free memory greyed, the line saying the limit the run started with, and neither the card nor the history
    read, which it says. The appearance and the switch stay free. It reads once when the run ends, and what it reads
    then holds that run."""
    from core.gui import memory_limit
    from core.SBI import pipeline
    monkeypatch.delenv(pipeline.VRAM_CEILING_ENV, raising=False)
    monkeypatch.setattr(this_computer, "on_windows", lambda: True)
    app = qt_app()
    held, clock = _on_the_runs_clock(tmp_path)
    memory_limit.set_memory_limit(6.0)
    reads = _each_reading_of_the_last_run(monkeypatch)
    calls = _card_and_programs(monkeypatch)
    window = build_window()
    try:
        _shown_off_screen(window)
        with running():
            del calls[:]
            clock.advance(3600)
            window.go_to("settings")
            QApplication.processEvents()
            page = window.part("settings")
            assert (calls, reads) == ([], []), "a first opening during a run read the card or the history"
            assert not any(part.isEnabled() for part in (page.no_limit, page.limited, page.limit_field,
                                                         page.limit_unit, page.read_button))
            assert page.awake_line.plain_text() == "Windows has been asked to stay awake since 8 Oct 2026, 19:02."
            assert page.awake_box.isEnabled() and all(radio.isEnabled() for radio in page._radios.values())
            assert page.in_force.plain_text() == "Locked while a run is live. This run started with a limit of 6 GiB."
            assert page.free_memory.plain_text() == (
                "Free graphics-card memory: not read yet. Not read while a run is live.")
            assert page.last_run.plain_text() == "A run is live. Not read yet; read when it ends."
        turn_until(app, lambda: not held.is_live())
        QApplication.processEvents()
        assert len(reads) == 2, "the page did not read once as the run ended"
        assert page.last_run.plain_text() == (
            "The last run on this computer (ended 8 Oct 2026, 20:02) ran with a limit of 6 GiB.")
    finally:
        window.hide()


def test_settings_is_freed_when_the_run_ends(tmp_path, monkeypatch):
    """A Settings built before a run is locked at its start and freed at its end, and what it locked comes back as it
    was: the field open only under its option, the line saying what is in force, the free memory as it last stood, and
    the options still greyed when a number in the variable decides. A limit in the field is not judged during the run,
    and a press of the reading that came as the run began starts none. A page out of sight reads no history as a run
    ends. The window's one bound method is all the process's controller holds of it, and a window deleted leaves nothing
    behind."""
    from PySide6.QtCore import QCoreApplication, QEvent, QTimer, SIGNAL
    from core import config
    from core.artifacts import provenance
    from core.gui import memory_limit
    from core.SBI import pipeline
    monkeypatch.delenv(pipeline.VRAM_CEILING_ENV, raising=False)
    app = qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    memory_limit.set_memory_limit(6.0)
    written = _each_write(monkeypatch)
    monkeypatch.setattr(provenance, "_nvidia_smi_free_gib", lambda: 12.5)
    reads = _each_reading_of_the_last_run(monkeypatch)
    signal = SIGNAL("status_changed(PyObject)")
    before = held.receivers(signal)
    window = build_window()
    assert held.receivers(signal) == before + 1
    page = window.part("settings")
    assert held.receivers(signal) == before + 1, "Settings holds a connection of its own to the process's controller"
    page.read_button.click()
    turn_until(app, lambda: page.read_button.text() == "Read again")
    assert page.free_memory.plain_text() == "Free graphics-card memory: 12.5 GiB, read 8 Oct 2026, 19:02."
    page.limit_field.setText("9")
    with running():
        assert not page.limit_field.isEnabled()
        page.limit_field.editingFinished.emit()
        page._read_free_memory()
        assert not page.findChild(QTimer).isActive(), "a press that came during a run started a reading"
        assert (config.SIM_VRAM_CEILING_GIB, written) == (6.0, []), "the limit changed during a run"
        assert page.free_memory.plain_text() == (
            "Free graphics-card memory: 12.5 GiB, read 8 Oct 2026, 19:02. Not read while a run is live.")
    turn_until(app, lambda: not held.is_live())
    assert (page.no_limit.isEnabled(), page.limited.isEnabled(), page.limit_field.isEnabled(),
            page.read_button.isEnabled()) == (True, True, True, True)
    assert page.in_force.plain_text() == "In force: 6 GiB."
    assert page.free_memory.plain_text() == "Free graphics-card memory: 12.5 GiB, read 8 Oct 2026, 19:02."
    assert reads == [], "a page out of sight read the history as the run ended"
    monkeypatch.setenv(pipeline.VRAM_CEILING_ENV, "2")
    with running():
        pass
    turn_until(app, lambda: not held.is_live())
    assert not any(part.isEnabled() for part in (page.no_limit, page.limited, page.limit_field)), (
        "the end of a run freed what the variable decides")
    assert page.in_force.plain_text().startswith("Set outside PRISM by PRISM_VRAM_CEILING_GIB = 2.")
    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.DeferredDelete)
    assert held.receivers(signal) == before, "a deleted window left a connection on the process's controller"


def test_a_run_says_the_limit_it_started_with_and_no_limit_when_it_had_none(tmp_path, monkeypatch):
    """The locked line says the limit the run itself started with, as its start read it, not what the constant holds
    now, and says when it had none."""
    from core.gui import memory_limit
    from core.SBI import pipeline
    monkeypatch.delenv(pipeline.VRAM_CEILING_ENV, raising=False)
    app = qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    page = _settings_page()
    page.set_locked(held.is_live())
    with running():
        page.set_locked(held.is_live())
        assert page.in_force.plain_text() == "Locked while a run is live. This run started with no limit."
        memory_limit.set_memory_limit(6.0)                      # no page can: what the run started with is what is said
        page.set_locked(False)
        page.set_locked(True)
        assert page.in_force.plain_text() == "Locked while a run is live. This run started with no limit."
    turn_until(app, lambda: not held.is_live())


def test_the_keep_awake_switch_stays_free_during_a_run_and_says_what_windows_answered(tmp_path, monkeypatch,
                                                                                      windows_asked):
    """The switch can be changed during a run, and acts on it at once, once for each press: the request ends and the
    line goes; it is made again, with the moment it was made, by the clock of the runs. When Windows does not take the
    request the line says so, and the computer may sleep. Each press is remembered for this computer. Nothing in the
    page reaches Windows itself: the controller holds the request. Off a run no line stands."""
    from core.gui import memory_limit, settings as st
    from core.gui.screens import settings_screen
    from tests._fixtures import code_only
    monkeypatch.setattr(this_computer, "on_windows", lambda: True)
    app = qt_app()
    held, clock = _on_the_runs_clock(tmp_path)
    window = build_window()
    page = window.part("settings")
    key = f"computer/{memory_limit.computer()}/keep_awake"

    def awake():
        return [args[0] for name, args, _thread in windows_asked if name == "keep_awake"]

    assert (page.awake_box.isChecked(), page.awake_box.isEnabled(), page.awake_line.isHidden()) == (True, True, True)
    with running():
        assert awake() == [True]
        assert page.awake_line.plain_text() == "Windows has been asked to stay awake since 8 Oct 2026, 19:02."
        assert not page.awake_line.isHidden()
        page.awake_box.click()
        assert awake() == [True, False]
        assert page.awake_line.isHidden() and st.settings().value(key) == "0"
        clock.advance(3600)
        page.awake_box.click()
        assert awake() == [True, False, True]
        assert page.awake_line.plain_text() == "Windows has been asked to stay awake since 8 Oct 2026, 20:02."
        assert st.settings().value(key) == "1"
        taken = this_computer.keep_awake
        monkeypatch.setattr(this_computer, "keep_awake", lambda on: taken(on) and not on)
        page.awake_box.click()
        page.awake_box.click()
        assert page.awake_line.plain_text() == (
            "Windows did not accept the request. This computer may go to sleep during the run.")
        assert held.awake_since() is None
        page.awake_box.click()
        assert (page.awake_line.isHidden(), held.awake_refused()) == (True, False), "a refused request stood turned off"
        monkeypatch.setattr(this_computer, "keep_awake", taken)
        page.awake_box.click()
        assert page.awake_line.plain_text() == "Windows has been asked to stay awake since 8 Oct 2026, 20:02."
    turn_until(app, lambda: not held.is_live())
    assert page.awake_line.isHidden(), "the line outlived the run"
    assert "this_computer.keep_awake" not in code_only(settings_screen.SettingsScreen)


def test_the_switch_is_greyed_off_windows(tmp_path):
    """Away from Windows the switch is greyed and says why, and neither of Windows' two sentences shows during a run,
    though the request is refused there as a matter of course."""
    app = qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    assert not this_computer.on_windows(), "this suite runs off the screen"
    window = build_window()
    page = window.part("settings")
    assert (page.awake_box.isEnabled(), page.awake_line.plain_text()) == (False, "Only on Windows.")
    assert not page.awake_line.isHidden()
    with running():
        assert page.awake_line.plain_text() == "Only on Windows."
    turn_until(app, lambda: not held.is_live())
    assert page.awake_line.plain_text() == "Only on Windows."


def test_the_switch_is_remembered_for_this_computer_and_on_unless_turned_off(monkeypatch):
    """The switch opens on: with nothing remembered, with a word that is no answer and with another computer's answer.
    Turned off here it stays off at the next launch, and the page that is built then shows it off."""
    import socket
    from core.gui import memory_limit, settings as st
    from core.gui.run.controller import controller
    qt_app()
    monkeypatch.setattr(socket, "gethostname", lambda: "LAB-PC")
    held = controller()
    written = st.settings()
    written.setValue("computer/OTHER-PC/keep_awake", "0")
    written.sync()
    memory_limit.apply_remembered()
    assert held.keep_awake_wish() is True, "another computer's answer was taken"
    written.setValue("computer/LAB-PC/keep_awake", "maybe")
    written.sync()
    memory_limit.apply_remembered()
    assert held.keep_awake_wish() is True, "a word that is no answer turned the switch off"
    memory_limit.set_keep_awake_wish(False)
    assert held.keep_awake_wish() is False
    assert st.settings().value("computer/LAB-PC/keep_awake") == "0"
    held.set_keep_awake(True)                                   # as the next launch finds it
    memory_limit.apply_remembered()
    assert held.keep_awake_wish() is False, "the switch did not come back off"
    assert _settings_page().awake_box.isChecked() is False


@pytest.mark.parametrize("factor, width, height", ((1.0, 900, 600), (1.5, 1350, 900)))
def test_tab_walks_settings_in_view_at_the_smallest_window(factor, width, height, monkeypatch):
    """At the window's least size, at the ordinary text size and a larger one, Tab reaches each control of the page, in
    the page's order, and each stands in sight when it is reached: what is below the fold is scrolled to. No control but
    the field takes the keys for its own, and the page holds no access key: those are a main button's."""
    from PySide6.QtCore import QRect
    from PySide6.QtWidgets import QAbstractButton, QScrollArea
    from core.gui import memory_limit
    from tests._look_helpers import text_size
    monkeypatch.setattr(this_computer, "on_windows", lambda: True)
    qt_app()
    memory_limit.set_memory_limit(6.0)
    with text_size(factor):
        window = build_window()
        try:
            _shown_off_screen(window, width, height)
            window.go_to("settings")
            QApplication.processEvents()
            page = window.part("settings")
            area, stops = page.findChild(QScrollArea), []
            assert area.verticalScrollBar().maximum() > 0, "the page fits: the walk proves nothing here"
            with _in_front(window):
                page._radios["system"].setFocus(Qt.TabFocusReason)
                for _step in range(4):
                    QTest.keyClick(window.focusWidget(), Qt.Key_Tab)
                    QApplication.processEvents()
                    now = window.focusWidget()
                    stops.append(now)
                    at = QRect(now.mapTo(area.viewport(), QPoint(0, 0)), now.size())
                    assert area.viewport().rect().contains(at), (type(now).__name__, at, area.viewport().rect())
            assert stops == [page.no_limit, page.limit_field, page.read_button, page.awake_box], stops
            assert not [button.text() for button in page.findChildren(QAbstractButton) if "&" in button.text()]
        finally:
            window.hide()


def test_the_whole_program_puts_back_what_this_computer_remembers(tmp_path, monkeypatch):
    """The whole program puts the limit and the switch this computer remembers in force as it starts, and whoever
    builds it in a test finds the process as it was once it has gone: the next test plans with neither."""
    from core import config
    from core.gui import memory_limit
    from tests._fixtures import process_state, whole_program
    app = qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    memory_limit.set_memory_limit(6.0)
    memory_limit.set_keep_awake_wish(False)
    config.SIM_VRAM_CEILING_GIB = 0.0                           # as a launch finds them
    controller().set_keep_awake(True)
    keys, found = ("memory limit", "keep awake wish"), process_state(app)
    with whole_program():
        during = process_state(app)
    after = process_state(app)
    assert [found[key] for key in keys] == [0.0, True]
    assert [during[key] for key in keys] == [6.0, False], "what this computer remembers was not put in force"
    assert [after[key] for key in keys] == [0.0, True], "the whole program left them in force"


@pytest.mark.parametrize("value, a_size", (
    (5.4, True), (6, True), (0.02, True), (0, False), (0.0, False), (-1, False), (True, False), (False, False),
    (None, False), ("5.4", False), (float("nan"), False), (float("inf"), False), (10 ** 400, False)))
def test_a_size_is_a_number_above_nought_that_a_float_can_hold(value, a_size):
    """One rule for a limit and a peak, wherever a history is read: a run that says 0 has measured nothing, and a whole
    number past a float's reach, which only a file edited by hand can hold, is no reading."""
    from core.gui.texts import is_size
    assert is_size(value) is a_size


_LIMIT_OF_SIX = {"gib": 6.0, "source": "setting", "computer": "LAB-PC"}


@pytest.mark.parametrize("record, measured, sentence", (
    ({"memory_limit": {"gib": 10 ** 400, "computer": "LAB-PC"}}, None,
     "The last run on this computer ran with no limit."),
    ({"memory_limit": _LIMIT_OF_SIX, "health": {"memory_peak": 10 ** 400}}, None,
     "The last run on this computer ran with a limit of 6 GiB."),
    ({"memory_limit": _LIMIT_OF_SIX}, {"name": "y", "health": {"memory_peak": 10 ** 400}},
     "The last run on this computer ran with a limit of 6 GiB."),
    ({"memory_limit": {"gib": 0, "computer": "LAB-PC"}}, None, "The last run on this computer ran with no limit."),
    ({"memory_limit": _LIMIT_OF_SIX, "health": {"memory_peak": 0}}, None,
     "The last run on this computer ran with a limit of 6 GiB."),
    ({"memory_limit": _LIMIT_OF_SIX, "health": {"memory_peak": 0}}, {"name": "y", "health": {"memory_peak": 5.4}},
     "The last run on this computer ran with a limit of 6 GiB. The last run that measured its batches (y): the largest "
     "held 5.4 GiB."),
    ({"memory_limit": 6.0, "health": "a lot"}, None, "The last run on this computer ran with no limit.")),
    ids=("a limit too long for a float", "a peak too long for a float", "the other run's peak too long for a float",
         "a limit of nought", "a peak of nought", "a peak of nought and another run's", "no shape a reader can use"))
def test_what_is_no_size_is_left_out_of_the_last_run_sentence(record, measured, sentence):
    """What is no size is said as nothing: no number written from a value that cannot be written, no "held 0 GiB" and no
    "a limit of 0 GiB"."""
    from core.gui.run import ends
    assert ends.last_run_sentence(record, measured) == sentence


@pytest.mark.parametrize("ways", ("a number too long for a float", "a reading that raises", "a sentence that raises"))
def test_a_history_no_reading_foresaw_does_not_hold_up_a_runs_end(ways, tmp_path, monkeypatch, caplog):
    """Settings reads the history at a run's end while the window is still saying that end, in the handler that says it.
    Whatever a file holds, the foot says the run ended and nothing is raised: a file edited by hand is read past, and a
    reading or a sentence that raises leaves the page saying that no run is recorded, and one warning in the window's log
    naming what went wrong."""
    import json
    from core.gui import memory_limit
    from core.gui.run import ends, history
    app = qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    raised = []
    monkeypatch.setattr(sys, "excepthook", lambda *error: raised.append(error))
    window = build_window()
    try:
        _shown_off_screen(window)
        window.go_to("settings")
        QApplication.processEvents()
        page = window.part("settings")
        folder = tmp_path / "runs"
        folder.mkdir(exist_ok=True)
        file = {"id": "20261001T090000-training", "word": "Training", "name": "edited", "started": _at(1, 9, 0).isoformat(),
                "ended": _at(1, 10, 0).isoformat(), "health": {"memory_peak": 10 ** 400},
                "memory_limit": {"gib": 6.0, "source": "setting", "computer": memory_limit.computer()}}
        (folder / "20261001T090000-training.json").write_bytes(json.dumps(file).encode("utf-8"))
        def raises(*_args):
            raise KeyError("what no reading foresaw")

        if ways == "a reading that raises":
            monkeypatch.setattr(history, "last_measured_on", raises)
        elif ways == "a sentence that raises":
            monkeypatch.setattr(ends, "last_run_sentence", raises)
        with running():
            pass
        turn_until(app, lambda: not held.is_live())
        QApplication.processEvents()
        assert raised == [], "the handler of a run's end raised"
        assert _foot(window)[:2] == ("done", "Training finished"), _foot(window)
        assert page.last_run.plain_text() == (
            "The last run on this computer (ended 8 Oct 2026, 19:02) ran with no limit."
            if ways == "a number too long for a float" else "No run on this computer has been recorded yet.")
        named = [record.getMessage() for record in caplog.records
                 if record.levelname == "WARNING" and "could not be read from the history" in record.getMessage()]
        assert len(named) == (0 if ways == "a number too long for a float" else 1), "the window's log and the page disagree"
        assert all("KeyError: 'what no reading foresaw'" in said for said in named), "the log named nothing of what went wrong"
    finally:
        window.hide()


@pytest.mark.parametrize("factor, width, height", ((1.0, 900, 600), (1.5, 1350, 900)))
def test_the_line_of_what_could_not_be_remembered_comes_into_sight(factor, width, height, monkeypatch):
    """The line stands at the foot of a page that scrolls, far from the option that was pressed. When it comes, the page
    brings it into sight, once it has a place; a line that was already shown, and a line that goes, move nothing."""
    import os
    import stat
    from pathlib import Path
    from PySide6.QtCore import QRect
    from PySide6.QtWidgets import QScrollArea
    from core.gui import memory_limit, settings as st
    from tests._look_helpers import text_size
    qt_app()
    memory_limit.set_memory_limit(4.0)
    path = Path(st.settings().fileName())
    with text_size(factor):
        window = build_window()
        try:
            _shown_off_screen(window, width, height)
            window.go_to("settings")
            QApplication.processEvents()
            page = window.part("settings")
            area = page.findChild(QScrollArea)
            bar = area.verticalScrollBar()

            def in_sight():
                QApplication.processEvents()
                at = QRect(page.not_kept.mapTo(area.viewport(), QPoint(0, 0)), page.not_kept.size())
                return area.viewport().rect().contains(at)

            os.chmod(path, stat.S_IREAD)
            try:
                bar.setValue(0)
                page.no_limit.click()
                assert not page.not_kept.isHidden()
                assert in_sight(), "the line came below the fold"
                bar.setValue(0)
                assert bar.maximum() > 0 and not in_sight(), "at the top of the page the line is out of sight"
                page.limited.click()
                assert (not page.not_kept.isHidden(), bar.value()) == (True, 0), "a line already shown moved the page"
                QApplication.processEvents()
                assert bar.value() == 0, "a line already shown moved the page"
            finally:
                os.chmod(path, stat.S_IWRITE)
            page.no_limit.click()
            QApplication.processEvents()
            assert (page.not_kept.isHidden(), bar.value()) == (True, 0), "a line that went moved the page"
        finally:
            window.hide()


def test_enter_on_the_same_value_after_a_failed_write_tries_again(monkeypatch):
    """While the line stands the same value is written again and the line follows the answer, so that it never says "could
    not be remembered" of a value the file holds. With the line down a same value writes nothing."""
    import os
    import stat
    from pathlib import Path
    from core import config
    from core.SBI import pipeline
    from core.gui import memory_limit, settings as st
    monkeypatch.delenv(pipeline.VRAM_CEILING_ENV, raising=False)
    memory_limit.set_memory_limit(4.0)
    path = Path(st.settings().fileName())
    page, written = _settings_page(), _each_write(monkeypatch)
    os.chmod(path, stat.S_IREAD)
    try:
        _type_the_limit(page.limit_field, "5")
        assert (config.SIM_VRAM_CEILING_GIB, page.not_kept.isHidden(), len(written)) == (5.0, False, 1)
        QTest.keyClick(page.limit_field, Qt.Key_Return)
        assert (page.not_kept.isHidden(), len(written)) == (False, 2), "tried again, and the file still refuses"
    finally:
        os.chmod(path, stat.S_IWRITE)
    assert b"memory_limit_gib=4" in path.read_bytes()
    QTest.keyClick(page.limit_field, Qt.Key_Return)
    assert (page.not_kept.isHidden(), len(written)) == (True, 3), "the line said it of a value the file now holds"
    assert b"memory_limit_gib=5" in path.read_bytes()
    QTest.keyClick(page.limit_field, Qt.Key_Return)
    assert len(written) == 3, "with the line down a same value wrote"


@pytest.mark.parametrize("ending, limit", ((False, 69.0), (True, 6.0)), ids=("a close", "Windows ending the session"))
def test_a_limit_typed_and_not_left_is_judged_as_the_window_closes(ending, limit, tmp_path, monkeypatch):
    """The window's X takes no keyboard from a field, so a limit typed and not left would be kept or lost by the order of
    Windows' messages. A close accepted ends the editing first: the limit is judged and stored before the window's own
    state is written. Windows' end of a session stays as it was: nothing is judged inside its message."""
    from core import config
    from core.SBI import pipeline
    from core.gui import memory_limit, settings as st
    monkeypatch.delenv(pipeline.VRAM_CEILING_ENV, raising=False)
    qt_app()
    _on_the_runs_clock(tmp_path)
    memory_limit.set_memory_limit(6.0)
    window = build_window()
    try:
        _shown_off_screen(window)
        window.go_to("settings")
        QApplication.processEvents()
        page = window.part("settings")
        seen, write = [], window._save_state
        monkeypatch.setattr(window, "_save_state", lambda: (seen.append(config.SIM_VRAM_CEILING_GIB), write())[1])
        window._session_ending = ending
        with _in_front(window):
            page.limit_field.setFocus(Qt.TabFocusReason)
            QApplication.processEvents()
            assert page.limit_field.hasFocus(), "the keyboard is not in the field: the test proves nothing"
            QTest.keyClick(page.limit_field, Qt.Key_End)
            QTest.keyClicks(page.limit_field, "9")
            assert (page.limit_field.text(), config.SIM_VRAM_CEILING_GIB) == ("69", 6.0)
            assert window.close()
        assert seen == [limit], "the limit was not judged before the window's state was written"
        if not ending:
            assert memory_limit.stored_limit() == (limit, True)
    finally:
        window.hide()


def test_a_close_refused_takes_the_keyboard_from_nothing(tmp_path, monkeypatch):
    """A close during a run is refused, or asks, and the person goes on where they were: the keyboard stays."""
    from tests._fixtures import forget_asked
    qt_app()
    _on_the_runs_clock(tmp_path)
    window = build_window()
    try:
        _shown_off_screen(window)
        window.go_to("settings")
        QApplication.processEvents()
        radio = window.part("settings")._radios["system"]
        with _in_front(window), running():
            radio.setFocus(Qt.TabFocusReason)
            QApplication.processEvents()
            assert radio.hasFocus()
            assert not window.close()
            assert radio.hasFocus(), "a close that was refused took the keyboard"
        forget_asked()
    finally:
        window.hide()


def test_the_last_run_is_read_again_once_a_run_has_ended(tmp_path, monkeypatch):
    """The usual order of work: Settings opened, a run, Settings opened again. A run that ends with the page in sight is
    read as it ends, one that ends out of sight at the next show, and told again that no run is live the page reads
    nothing."""
    app = qt_app()
    held, clock = _on_the_runs_clock(tmp_path)
    reads = _each_reading_of_the_last_run(monkeypatch)
    window = build_window()
    try:
        _shown_off_screen(window)
        window.go_to("settings")
        QApplication.processEvents()
        page = window.part("settings")
        assert page.last_run.plain_text() == "No run on this computer has been recorded yet."
        with running():
            pass
        turn_until(app, lambda: not held.is_live())
        QApplication.processEvents()
        first = page.last_run.plain_text()
        assert "ended" in first, "a run ended in sight and the page did not read it"
        count = len(reads)
        page.set_locked(False)
        QApplication.processEvents()
        assert len(reads) == count, "told again that no run is live, the page read the history"
        window.go_to("home")
        clock.advance(3600)
        with running():
            pass
        turn_until(app, lambda: not held.is_live())
        window.go_to("settings")
        QApplication.processEvents()
        assert page.last_run.plain_text() != first, "a run ended out of sight and the page shown after it says the one before"
    finally:
        window.hide()


def test_the_line_of_what_could_not_be_remembered_follows_the_last_write(monkeypatch):
    """A number that failed is said as "No limit" is, and a good write of either setting takes the line back, whichever
    failed: the settings library holds what it could not write and writes it with the next, so that both values are in
    the file by then."""
    import os
    import stat
    from pathlib import Path
    from core.gui import memory_limit, settings as st
    monkeypatch.setattr(this_computer, "on_windows", lambda: True)
    memory_limit.set_memory_limit(4.0)
    path = Path(st.settings().fileName())
    page = _settings_page()

    def refused(press):
        os.chmod(path, stat.S_IREAD)
        try:
            press()
        finally:
            os.chmod(path, stat.S_IWRITE)
        assert not page.not_kept.isHidden(), "the page said nothing of a write that failed"

    refused(lambda: _type_the_limit(page.limit_field, "5"))
    page.no_limit.click()
    assert page.not_kept.isHidden(), "a good No limit left the line standing"
    refused(page.awake_box.click)
    page.limited.click()
    assert page.not_kept.isHidden(), "a good limit left the switch's line standing"
    assert b"memory_limit_gib=5" in path.read_bytes() and b"keep_awake=0" in path.read_bytes()
    refused(lambda: _type_the_limit(page.limit_field, "6"))
    page.awake_box.click()
    assert page.not_kept.isHidden(), "a good switch left the limit's line standing"
    assert b"memory_limit_gib=6" in path.read_bytes() and b"keep_awake=1" in path.read_bytes()


def test_a_field_greyed_with_the_keyboard_on_it_applies_nothing(tmp_path, monkeypatch):
    """A field greyed with the keyboard on it says its editing ended, inside the greying, so what stood in it as a run
    began is not judged: the page knows the run is live before it greys the field."""
    from core import config
    from core.SBI import pipeline
    from core.gui import memory_limit
    monkeypatch.delenv(pipeline.VRAM_CEILING_ENV, raising=False)
    qt_app()
    _on_the_runs_clock(tmp_path)
    memory_limit.set_memory_limit(6.0)
    window = build_window()
    try:
        _shown_off_screen(window)
        window.go_to("settings")
        QApplication.processEvents()
        page = window.part("settings")
        with _in_front(window):
            page.limit_field.setFocus(Qt.TabFocusReason)
            QApplication.processEvents()
            assert page.limit_field.hasFocus(), "the keyboard is not in the field: the test proves nothing"
            QTest.keyClick(page.limit_field, Qt.Key_End)
            QTest.keyClicks(page.limit_field, "9")
            assert page.limit_field.text() == "69"
            with running():
                assert not page.limit_field.isEnabled()
                assert config.SIM_VRAM_CEILING_GIB == 6.0, "a run's lock applied what the field held"
    finally:
        window.hide()


def test_a_lock_and_an_unlock_during_a_reading_lose_nothing(tmp_path, monkeypatch):
    """An answer that lands during a run keeps what the lock says and the button greyed, and the timer stops; a run that
    begins and ends during a reading leaves the timer looking for its answer and the button free, and a press then
    starts no second reading: the two presses that find no reading under way are the only two the program hears."""
    import threading
    from PySide6.QtCore import QThreadPool, QTimer
    from core.artifacts import provenance
    app = qt_app()
    held, _clock = _on_the_runs_clock(tmp_path)
    gate, began, readings = threading.Event(), threading.Event(), []

    def reader():
        readings.append(1)
        began.set()
        gate.wait(10)
        return 12.5

    monkeypatch.setattr(provenance, "_nvidia_smi_free_gib", reader)
    window = build_window()
    page = window.part("settings")
    try:
        page.read_button.click()
        assert began.wait(10)
        with running():
            gate.set()
            turn_until(app, lambda: page.read_button.text() == "Read again")
            assert page.free_memory.plain_text().endswith("Not read while a run is live."), page.free_memory.plain_text()
            assert not page.read_button.isEnabled(), "the answer freed the button during a run"
            assert not page.findChild(QTimer).isActive()
        turn_until(app, lambda: not held.is_live())
        gate.clear()
        began.clear()
        page.read_button.click()
        assert began.wait(10)
        with running():
            pass
        turn_until(app, lambda: not held.is_live())
        assert page.read_button.isEnabled()
        assert page.findChild(QTimer).isActive(), "a run ended and nothing looks for the reading under way"
        page.read_button.click()
        gate.set()
        turn_until(app, lambda: not page.findChild(QTimer).isActive())
        assert page.free_memory.plain_text().startswith("Free graphics-card memory: 12.5 GiB")
        assert not page.free_memory.plain_text().endswith("live.")
        QThreadPool.globalInstance().waitForDone(10000)      # a second reading queued would have run by now
        assert len(readings) == 2, "a press during a reading started a second one"
    finally:
        gate.set()
        QThreadPool.globalInstance().waitForDone(10000)
        window.hide()


def test_your_own_models_lists_the_models_and_opens_the_builder_and_back(monkeypatch):
    """Your own models opens on the list of the models you defined, each with Edit and Delete. "Open model builder"
    opens the builder on a blank form; "Back to your models" returns to the list and keeps what the form holds;
    Edit opens the builder on the model. The keyboard follows each move to the page's first stop, given as a move
    gives it, not as a key. A model saved in the builder, or deleted, is named in the list again and every list of
    models in the panels is judged again; Delete asks first, its words saying what the delete takes, the model's
    bounds and cells folders with every file in them, and what stays, its plans and experiments, and a question
    answered as the guard answers deletes nothing. Opened again in the launch the part shows the page last shown, a
    form left half filled as it was left; after the window is closed, the next launch opens on the list."""
    from PySide6.QtWidgets import QGroupBox, QLabel, QWidget
    from core import config, registry
    from core.Helpers import model_store
    from tests._fixtures import all_asked, choose, forget_asked
    qt_app()
    names = ["SHM", "SHM2"]                                       # two of the models shipped with PRISM
    monkeypatch.setattr(registry, "user_model_names", lambda: list(names))
    monkeypatch.setattr(registry, "load_errors", [])
    window = build_window()
    models = window.part("models")
    builder = models.builder
    window.go_to("models")
    assert window.current_place() == ("models", "list")
    listed, = [box for box in models.findChildren(QGroupBox) if box.title() == "User-defined models"]

    def rows():
        return [([label.text() for label in row.findChildren(QLabel)],
                 [button.text() for button in row.findChildren(QPushButton)])
                for row in listed.findChildren(QWidget, "", Qt.FindDirectChildrenOnly) if row.findChildren(QPushButton)]

    assert rows() == [([name], ["Edit", "Delete"]) for name in names]
    opener = _button(models, "Open model builder")
    given, kept = [], QWidget.setFocus

    def set_focus(widget, *reason):
        given.append((widget, reason))
        return kept(widget, *reason)

    monkeypatch.setattr(QWidget, "setFocus", set_focus)
    builder.name_edit.setText("DRAFT")
    _button(models, "Open model builder").click()
    assert (window.current_place(), builder.name_edit.text()) == (("models", "builder"), "")
    assert window.focusWidget() is builder.name_edit
    builder.name_edit.setText("DRAFT")
    _button(builder, "Back to your models").click()
    assert (window.current_place(), builder.name_edit.text()) == (("models", "list"), "DRAFT")
    assert window.focusWidget() is opener
    assert given == [(builder.name_edit, (Qt.OtherFocusReason,)), (opener, (Qt.OtherFocusReason,))], (
        "a button of the part gave the keyboard as a key gives it")
    window.go_to("records")
    window.go_to("models")
    assert window.current_place() == ("models", "list"), "a later opening is not at the page last shown"
    _button(listed, "Edit").click()                               # the first row's: the first model's
    assert (window.current_place(), builder.name_edit.text()) == (("models", "builder"), names[0])
    window.go_to("home")
    window.go_to("models")
    assert (window.current_place(), builder.name_edit.text()) == (("models", "builder"), names[0]), (
        "a later opening is not at the page last shown, as it was left")
    judged, deleted = [], []
    monkeypatch.setattr(window, "_refresh_model_combos", lambda: judged.append(len(rows())))
    names.append("DUFFING")
    builder._on_saved("DUFFING")                                  # what the builder's Save calls once it has written
    assert judged == [3] and rows()[-1] == (["DUFFING"], ["Edit", "Delete"]), "a saved model is not named"
    monkeypatch.setattr(model_store, "delete_user_model", deleted.append)
    forget_asked()
    models._delete_user_model("DUFFING")
    assert [box.title for box in all_asked()] == ["Delete model"] and (deleted, judged) == ([], [3])
    # The delete takes the two folders whole, every file a person put in them too, so the question names them.
    taken = (f"{config.bounds_folder('DUFFING').name} and {config.cells_folder('DUFFING').name} folders",
             "with every file in them", "plans", "experiments")
    assert all(words in asked().beneath for words in taken), asked().beneath
    choose(monkeypatch, other=True)
    monkeypatch.setattr(registry, "unregister", lambda name: names.remove(name))
    models._delete_user_model("DUFFING")
    assert (deleted, judged) == (["DUFFING"], [3, 2]), "a deleted model is still named"
    window.close()                                                # closing writes what the window keeps
    again = build_window()
    again.go_to("models")
    assert again.current_place() == ("models", "list"), "the page shown was kept for the next launch"


def test_the_builder_sends_a_taken_name_back_to_your_own_models(monkeypatch):
    """A new model saved under the name of one that exists is refused before anything is written, and the sentence
    sends the person to Your own models, where the list of models stands."""
    from core.Helpers import model_store
    from core.gui.screens.model_builder_screen import ModelBuilderScreen
    qt_app()
    saved = []
    monkeypatch.setattr(model_store, "save_user_model", saved.append)
    builder = build_part(ModelBuilderScreen)
    builder.vars_edit.setText("x")
    builder._set_variables()
    builder._var_rows[0].drift.setText("-k*x")
    builder._var_rows[0].noise.setText("d0")
    builder.name_edit.setText("SHM")                              # a model shipped with PRISM
    builder._detect_params()
    builder._save()
    assert saved == [], "a taken name was written over"
    said = builder.status.text()
    assert said.endswith("A model named 'SHM' already exists -- edit it from Your own models or pick another name."), said


def test_a_delete_leaves_the_keyboard_on_the_lists_first_stop(monkeypatch):
    """A model deleted from the list takes its row away, and with it the Delete that was pressed and held the
    keyboard: the keyboard goes to the list's first stop, the button that opens the builder, given as a move of
    the part gives it."""
    from PySide6.QtWidgets import QWidget
    from core import registry
    from core.Helpers import model_store
    from tests._fixtures import choose
    qt_app()
    names = ["SHM", "SHM2"]                                       # two of the models shipped with PRISM
    monkeypatch.setattr(registry, "user_model_names", lambda: list(names))
    monkeypatch.setattr(registry, "load_errors", [])
    monkeypatch.setattr(model_store, "delete_user_model", lambda name: None)
    monkeypatch.setattr(registry, "unregister", names.remove)
    window = build_window()
    window.go_to("models")
    opener = _button(window.part("models"), "Open model builder")
    pressed = _button(window.part("models"), "Delete")             # the first row's: SHM's
    given, kept = [], QWidget.setFocus

    def set_focus(widget, *reason):
        given.append((widget, reason))
        return kept(widget, *reason)

    monkeypatch.setattr(QWidget, "setFocus", set_focus)
    pressed.setFocus(Qt.OtherFocusReason)                         # a click on it gives it the keyboard
    choose(monkeypatch, other=True)
    pressed.click()
    assert (names, given[-1], window.focusWidget()) == (["SHM2"], (opener, (Qt.OtherFocusReason,)), opener), (
        "the keyboard did not go to the list's first stop after a delete")


def test_a_window_restored_off_every_screen_opens_at_its_opening_size_on_the_primary_screen(monkeypatch):
    """A saved geometry that restores where no screen shows it (saved on a screen no longer attached) is set aside:
    the window opens at its opening size, in the middle of the primary screen."""
    from PySide6.QtCore import QByteArray
    from PySide6.QtGui import QGuiApplication
    from core.gui import main_window, settings as st
    qt_app()
    placed = build_window()
    placed.move(40, 30)
    remembered = st.settings()
    remembered.setValue("window/geometry", placed.saveGeometry())
    remembered.sync()
    monkeypatch.setattr(main_window, "_on_a_visible_screen", lambda widget: False)
    window = build_window()
    opening, _smallest = design.window_sizes(main_window._room_on_screen())
    assert (window.width(), window.height()) == opening
    centre = QGuiApplication.primaryScreen().availableGeometry().center()
    assert (window.frameGeometry().center() - centre).manhattanLength() <= 1
    assert isinstance(remembered.value("window/geometry"), QByteArray)


def test_a_size_remembered_on_the_primary_screen_opens_as_it_ever_did(monkeypatch):
    """A remembered size that the primary screen's least size holds opens as it was closed, and that least size stands
    from the moment the window is built; one below it, from a settings file of another computer, is raised to it."""
    from core.gui import main_window, settings as st
    qt_app()
    _opening, least = design.window_sizes(main_window._room_on_screen())

    def opened_from(width, height):
        placed = build_window()
        placed.setMinimumSize(1, 1)
        placed.resize(width, height)
        remembered = st.settings()
        remembered.setValue("window/geometry", placed.saveGeometry())
        remembered.sync()
        window = build_window()
        return (window.width(), window.height()), (window.minimumWidth(), window.minimumHeight())

    assert opened_from(least[0] + 20, least[1] + 30) == ((least[0] + 20, least[1] + 30), least)
    assert opened_from(least[0] - 20, least[1] - 30) == (least, least)


def test_every_panel_a_part_holds_is_found_through_its_class():
    """The window finds a panel by its class (``panel``), building first the part that holds that kind of panel when
    no part built holds one, through its table of each panel's class and the part that holds it: a class missing from
    the table would be found in no window whose part is not built yet, and silently. With every part built, every
    panel the window holds has its class in the table, with the part that holds it, and the table names no other; and
    on a window just built, each class in the table is found, its part built for it."""
    from PySide6.QtWidgets import QWidget
    from core.gui import main_window
    from core.gui.panels.run_host import RunHost
    qt_app()
    window = build_window()
    for place in keys.PARTS:
        window.part(place.key)
    held = {}
    for panel in (widget for widget in window.findChildren(QWidget) if isinstance(widget, RunHost)):
        parts = {place.key for place in keys.PARTS if window.part(place.key).isAncestorOf(panel)}
        held.setdefault(type(panel).__name__, set()).update(parts)
    table = {cls.__name__: {part} for cls, part in main_window._PANEL_PARTS.items()}
    assert held == table, ("a panel the window holds is missing from the table its parts are found by, or held by "
                           f"another part, or the table names a class no part holds: {held} against {table}")
    fresh = build_window()
    missed = [cls.__name__ for cls in main_window._PANEL_PARTS if not isinstance(fresh.panel(cls), cls)]
    assert missed == [], f"no panel of these classes was found before their part was built: {missed}"


def _inside(widget, part):
    """What ``widget``'s own layout holds, its items' rectangles taken together, in the part's coordinates."""
    from PySide6.QtCore import QRect
    layout, rect = widget.layout(), QRect()
    for number in range(layout.count()):
        item = layout.itemAt(number)
        if not item.isEmpty():
            rect = rect.united(item.geometry())
    return QRect(widget.mapTo(part, rect.topLeft()), rect.size())


def _margins(window, part):
    """How far in the place ``part`` stands its first frame or first line from the rail, the window's right edge,
    its top and its bottom: a step by the frame of the step shown, every other place by what its own layout
    holds."""
    from PySide6.QtCore import QRect
    page = window.part(part)
    if part == "inference":
        found = [_inside(page.pages.currentWidget(), page)]
    else:
        found = [_inside(page, page)]
    return (min(rect.left() for rect in found), min(rect.top() for rect in found),
            page.width() - max(rect.right() + 1 for rect in found),
            page.height() - max(rect.bottom() + 1 for rect in found))


def test_every_place_but_home_stands_the_same_margin_from_the_rail_and_the_windows_edges(monkeypatch):
    """Every place but Home and Settings stands its first frame or its first line twelve pixels in from the rail, from
    the window's right edge, from its top and from its bottom, at the ordinary text size, and as much more as a larger
    text size scales it, opened first in the usual layout and in the small one: a step and a panel by the frame
    their own layout holds, and every other place by what its own layout holds, the list of Your own models by its group
    too. Home, Settings and every step of Parameter inference are pages of the look, which keep its page margin and
    stand alike, and the window gives them none: the first step and the last are measured. Your own models lists two
    of the models shipped with PRISM, SHM and SHM2, whatever models this computer holds: a list long enough to scroll
    moves the group's right margin."""
    from PySide6.QtCore import QMargins
    from PySide6.QtWidgets import QGroupBox
    from core import registry
    from tests._look_helpers import text_size
    monkeypatch.setattr(registry, "user_model_names", lambda: ["SHM", "SHM2"])     # two of the models PRISM ships
    monkeypatch.setattr(registry, "load_errors", [])
    qt_app()
    for factor in (1.0, 1.5):
        for low in (False, True):
            with text_size(factor):
                window = build_window()
                try:
                    window.setMinimumSize(1, 1)
                    _shown_off_screen(window, 1300, design.small_below() - 1 if low else 820)
                    assert window.shell._small == low, (factor, low)
                    for place in keys.PARTS[1:]:
                        window.go_to(place.key, "narrowing" if place.key == "inference" else None)
                        QApplication.processEvents()
                        if place.key not in ("settings", "inference"):
                            assert _margins(window, place.key) == (design.scaled(12),) * 4, (factor, low, place.key)
                    listed = window.part("models")
                    group, = [box for box in listed.findChildren(QGroupBox) if box.title() == "User-defined models"]
                    at = group.mapTo(listed, QPoint(0, 0))
                    assert (at.x(), at.y(), listed.width() - at.x() - group.width()) == (design.scaled(12),) * 3, (
                        factor, low)
                    settings, home = window.part("settings"), window.part("home")
                    assert home.contentsMargins() == settings.contentsMargins() == QMargins(0, 0, 0, 0)
                    assert settings.page.box.contentsMargins() == home.page.box.contentsMargins()
                    for step in (window.part("inference").config_panel, window.part("inference").tsnpe_panel):
                        assert step.contentsMargins() == QMargins(0, 0, 0, 0), "the step was given the old margin"
                        assert step.page.box.contentsMargins() == home.page.box.contentsMargins()
                finally:
                    window.hide()


def test_no_line_of_a_step_that_wraps_is_drawn_shorter_than_its_words():
    """On the page of each step, on an empty session and with a configuration made from the shipped Nadrowski bounds,
    no line that wraps is drawn shorter than its words take at its width."""
    from PySide6.QtWidgets import QLabel
    from core import config
    qt_app()
    window = build_window()
    inference = window.part("inference")
    pages = list(zip((step.key for step in keys.STEPS), inference.panels()))

    def short(page):
        return [label.text()[:30] for label in page.findChildren(QLabel)
                if label.isVisibleTo(page) and label.wordWrap() and label.text()
                and label.height() < label.heightForWidth(label.width())]

    try:
        _shown_off_screen(window, 1300, 820)
        found = {}
        for session in ("empty", "configuration"):
            if session == "configuration":
                from tests._fixtures import todays_draft
                inference.new_draft(todays_draft())         # step 1 applied as a chain of today's design applies it
                bounds = config.bounds_folder("nadrowski") / "master.txt"
                install_config(inference, inference.session.draft.make_config(bounds_path=str(bounds)))
            for step, page in pages:
                window.go_to("inference", step)
                for _ in range(3):                       # a step in sight already lays out what its gates just said
                    QApplication.sendPostedEvents()
                    QApplication.processEvents()
                if short(page):
                    found[(session, step)] = short(page)
        assert found == {}, found
    finally:
        window.hide()


class _CannotBeBuilt(Exception):
    """An error of a kind no part of the window raises: its name is looked for in what the window shows."""


# What the first opening of a part asks of the card or starts, by name and how often: nothing, Parameter inference's
# six steps, built together, among them. The list may only shrink: a page that reads the card reads it at a moment of
# its own, never as it is built.
_READ_AT_FIRST_OPENING = {}


def test_opening_prism_touches_no_card_and_starts_no_program(tmp_path, monkeypatch):
    """From the start of the whole program -- as a start of PRISM builds it, its window among it -- to its first idle
    turn with Home shown, nothing asks the graphics card anything and no other program is started: a program run,
    whether there is a card, its free memory and the device check are each recorded (not refused by raising: the
    callers swallow what is raised, so a stand-in that raised would prove nothing), and none is recorded. Nothing
    ticks then either: no timer of the window or of the application runs, and of every start of a timer from Python,
    a timer with no parent among them, none still runs after the first idle turn, nor is a single shot of a later
    moment waiting. The same holds after the entry point's own lines, which claim, show the window, run the event loop
    and let go of the claim once the program is built: run here with a loop that turns once and ends."""
    from PySide6.QtCore import QObject, QTimer
    from core.gui import __main__ as entry
    from core.gui import app as gui_app
    from tests._fixtures import whole_program
    app = qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    calls = _card_and_programs(monkeypatch)
    started, waiting = [], []
    start, single_shot, start_timer = QTimer.start, QTimer.singleShot, QObject.startTimer

    def started_timer(timer, *args):
        started.append(timer)
        return start(timer, *args)

    def waiting_shot(msec, *args, **kwargs):
        if msec > 0:
            waiting.append(msec)
        return single_shot(msec, *args, **kwargs)

    def started_by(timed, *args, **kwargs):
        started.append(timed)
        return start_timer(timed, *args, **kwargs)

    monkeypatch.setattr(QTimer, "start", started_timer)
    monkeypatch.setattr(QTimer, "singleShot", staticmethod(waiting_shot))
    monkeypatch.setattr(QObject, "startTimer", started_by)

    def nothing_asked_and_nothing_ticking(window):
        """Home is in sight, the card was asked nothing, no program was started, and no timer runs or waits."""
        assert window.current_place() == ("home", None)
        assert calls == [], f"opening PRISM asked the card or started a program: {calls}"
        ticking = [timer for timer in app.findChildren(QTimer) + window.findChildren(QTimer) if timer.isActive()]
        ticking += [timer for timer in started if not isinstance(timer, QTimer) or timer.isActive()]
        assert (ticking, waiting) == ([], []), f"a timer runs at launch: {ticking}, {waiting}"

    class Loop:
        """The program's event loop, as far as the start goes: it turns once and ends."""
        def exec(self):
            QApplication.processEvents()
            return 0

    with whole_program() as (_app, window):
        try:
            _shown_off_screen(window)                             # Home shown, then one idle turn
            nothing_asked_and_nothing_ticking(window)
            monkeypatch.setattr(gui_app, "build_app", lambda **handed: (Loop(), window))
            assert _main(entry) == 0                              # the entry point's own lines, the build stood in
            nothing_asked_and_nothing_ticking(window)
        finally:
            window.hide()


def test_only_the_known_pages_read_the_card_when_first_opened(monkeypatch):
    """Each part opened for the first time, in the rail's order, asks the graphics card nothing and starts no
    program, Parameter inference, whose six steps are built together at its first opening, among them: what each asks
    is what is listed, so many times each, and nothing else. The window is shown, off the screen, and given an idle
    turn after each opening, so that each part's first show runs as it runs in front of a person: a first opening
    is a build and a show."""
    from collections import Counter
    qt_app()
    calls = _card_and_programs(monkeypatch)
    window = build_window()
    found = {}
    try:
        _shown_off_screen(window)
        for place in keys.PARTS:
            calls.clear()
            window.go_to(place.key)
            QApplication.processEvents()
            found[place.key] = dict(Counter(calls))
    finally:
        window.hide()
    listed = {place.key: _READ_AT_FIRST_OPENING.get(place.key, {}) for place in keys.PARTS}
    otherwise = {part: asked for part, asked in found.items() if asked != listed[part]}
    assert otherwise == {}, f"a first opening asked other than is listed: {otherwise}"


def test_every_panel_of_the_built_parts_has_its_place():
    """Every kind of panel any part of the window holds is found by the window's ``panel``, each kind in a window of
    its own that has built nothing but Home: asking for the kind builds the part that holds it, and no part that does
    not, and hands back a panel of that kind standing in that part. The kinds are found by walking each part's
    widgets, not by the window's own lists, so a kind of panel held by a part those lists do not name is seen too. A
    part that cannot be built stands as an error page and hides its panels, so every part is required to be built."""
    from PySide6.QtWidgets import QWidget
    from core.gui.panels.run_host import RunHost
    qt_app()
    every = build_window()
    held = {}                                          # each kind of panel, with the keys of the parts holding one
    for place in keys.PARTS:
        part = every.part(place.key)
        for panel in [widget for widget in (part, *part.findChildren(QWidget)) if isinstance(widget, RunHost)]:
            held.setdefault(type(panel), set()).add(place.key)
    assert every.built_parts() == tuple(place.key for place in keys.PARTS), "a part could not be built"
    assert len(held) >= 6, f"the walk found only {sorted(kind.__name__ for kind in held)}"
    wrong = []
    for kind, parts in held.items():
        # a window of its own: in one window shared by every kind, a part built for an earlier kind would hand over
        # every later kind it holds without the window's list of the part each kind stands in being read
        fresh = build_window()
        before = set(fresh.built_parts())
        found = fresh.panel(kind)
        built = set(fresh.built_parts()) - before
        standing = found is not None and any(
            key in fresh.built_parts() and (fresh.part(key) is found or fresh.part(key).isAncestorOf(found))
            for key in parts)
        if not (isinstance(found, kind) and standing and built <= parts):
            wrong.append(f"{kind.__name__}: held in {sorted(parts)}, asking built {sorted(built)} and found {found}")
    assert wrong == [], f"a kind of panel the window does not find in the part that holds it: {wrong}"


def test_a_part_is_built_at_its_first_opening_and_once():
    """The window is built with Home alone, and the stack holds Home alone. Every other part is built the first
    time it is asked for -- opened by ``go_to``, handed by ``part``, or holding the panel ``panel`` is asked for --
    and once: the part handed later is the one built. A part the window does not have, or a page its part does not
    have, is refused before anything is built."""
    from core.gui.panels.inference_tabs import InferPanel, TSNPEPanel
    from core.gui.screens.inference_screen import InferenceScreen
    qt_app()
    window = build_window()
    stack = window.shell.stack
    assert window.built_parts() == ("home",)
    assert [stack.widget(n) for n in range(stack.count())] == [window.part("home")]
    for part, page in (("nowhere", None), ("inference", "nowhere"), ("models", "nowhere")):
        with pytest.raises(KeyError):
            window.go_to(part, page)
    assert (window.built_parts(), window.current_place(), stack.count()) == (("home",), ("home", None), 1), (
        "a move refused built a part or moved the window")
    window.go_to("records")
    records = window.part("records")
    window.go_to("home")
    window.go_to("records")
    assert window.part("records") is records and stack.currentWidget() is records
    assert window.built_parts() == ("home", "records")
    help_page = window.part("help")                               # handed, built, not shown
    assert window.built_parts() == ("home", "records", "help") and stack.currentWidget() is records
    infer = window.panel(InferPanel)
    assert window.built_parts() == ("home", "inference", "records", "help")
    inference = window.part("inference")
    assert isinstance(inference, InferenceScreen) and infer in inference.panels()
    assert window.panel(InferPanel) is infer and window.panel(TSNPEPanel) in inference.panels()
    assert window.part("help") is help_page and stack.count() == 4, "a part was built twice"


def _shown_words(page):
    """Every text in sight on ``page``: each label's and sentence's words, each button's, and a text box's."""
    from PySide6.QtWidgets import QAbstractButton, QLabel, QPlainTextEdit, QWidget
    from core.gui.widgets.page import Sentence
    words = []
    for widget in page.findChildren(QWidget):
        if not widget.isVisibleTo(page):
            continue
        if isinstance(widget, Sentence):
            words.append(widget.plain_text())
        elif isinstance(widget, (QLabel, QAbstractButton)):
            words.append(widget.text())
        elif isinstance(widget, QPlainTextEdit):
            words.append(widget.toPlainText())
    return words


def test_a_part_that_fails_to_build_shows_its_error_page_and_the_rest_works(monkeypatch, caplog):
    """A part whose construction raises -- here once its six steps were built -- shows its error page in its place,
    in the look of a page, and its row of the rail is marked: the Error marker beside "Parameter inference could
    not be opened." and the error's message, "The rest of PRISM still works.", "Try again" and "Show the full
    error". The error's kind is in no text the page shows until "Show the full error" opens it, with its trace, in
    a read-only box in the fixed-width face, which takes the keyboard; the sentence, the kind and the trace went to
    the log. Opened again, the part shows its error page again, and every other part opens. "Try again", the
    construction mended, builds the part in that place and opens it as a move does, its steps at the look's own page
    margin, and the error page goes."""
    import logging
    from core.gui import fonts, main_window
    from core.gui.screens.inference_screen import InferenceScreen
    from core.gui.screens.shell import PartError
    qt_app()

    def half_built():
        build_part(InferenceScreen)                               # its six steps are built, then it fails
        raise _CannotBeBuilt("the cell file could not be read")

    monkeypatch.setattr(main_window, "InferenceScreen", half_built)
    window = build_window()
    rail, said = window.shell.rail, []
    window.place_changed.connect(lambda part, page: said.append((part, page)))
    try:
        _shown_off_screen(window, 1300, 820)
        with caplog.at_level(logging.ERROR, logger="core.gui.main_window"):
            window.go_to("inference")
        page = window.part("inference")
        assert isinstance(page, PartError) and window.shell.stack.currentWidget() is page
        assert window.focusWidget() is page.again, "the error page did not give Try again the keyboard"
        assert (window.current_place(), _marked(rail), window.built_parts()) == (
            ("inference", None), ["inference"], ("home",))
        assert page.message.kind == "err" and page.message.marker is not None, "no Error marker"
        words = _shown_words(page)
        assert "Parameter inference could not be opened. The cell file could not be read." in words, words
        assert {"The rest of PRISM still works.", "Try again", "Show the full error"} <= set(words), words
        assert not [text for text in words if "_CannotBeBuilt" in text], "the error's kind is shown before it is asked"
        logged, = [record.getMessage() for record in caplog.records if record.name == "core.gui.main_window"]
        assert logged.startswith("Parameter inference could not be opened. the cell file could not be read\n")
        assert "Traceback" in logged and "_CannotBeBuilt: the cell file could not be read" in logged, logged
        _button(page, "Show the full error").click()
        shown = [text for text in _shown_words(page) if "_CannotBeBuilt" in text]
        assert len(shown) == 1 and shown[0].startswith("Traceback") and page.full_error.isReadOnly(), shown
        assert page.full_error.font().family() == fonts.fixed().family()
        assert window.focusWidget() is page.full_error and "Show the full error" not in _shown_words(page)
        window.go_to("records")
        window.go_to("inference")
        assert window.shell.stack.currentWidget() is page, "the part was built again without being asked"
        window._store_changed()                                   # an error page is no part to tell
        for place in keys.PARTS:
            if place.key != "inference":
                window.go_to(place.key)
                assert window.current_place()[0] == place.key and place.key in window.built_parts(), place.key
        monkeypatch.setattr(main_window, "InferenceScreen", InferenceScreen)
        window.go_to("inference")
        _button(page, "Try again").click()
        built = window.part("inference")
        assert isinstance(built, InferenceScreen) and window.shell.stack.currentWidget() is built
        assert (window.current_place(), _marked(rail), said[-1]) == (
            ("inference", "model"), ["model"], ("inference", "model"))
        assert window.focusWidget() is built.config_panel.model_combo, "the part built again took no keyboard"
        assert window._places[built.config_panel] == ("inference", "model"), "its panel would have no place"
        assert window.built_parts() == tuple(place.key for place in keys.PARTS)
        assert window.shell.stack.indexOf(page) == -1, "the error page stays in the stack"
        window.go_to("inference", "narrowing")
        QApplication.processEvents()
        from PySide6.QtCore import QMargins
        assert built.tsnpe_panel.contentsMargins() == QMargins(0, 0, 0, 0), "a part built again was given a margin"
        assert built.tsnpe_panel.page.box.contentsMargins() == window.part("home").page.box.contentsMargins(), (
            "a part built again stands at another margin than the look's")
    finally:
        window.hide()


def test_a_click_in_the_rail_over_parameter_inferences_error_page_raises_nothing(monkeypatch):
    """With the keyboard in the rail, as the window coming to the front leaves it, a click on Parameter
    inference's row or on a step's row while the part shows its error page raises nothing: the error page stays
    in sight, the part's row is marked, and the keyboard stays in the rail on that row, the row the click marked,
    since the part shows no step. Once the part is built, a click on a step's row leaves the keyboard on that
    step's row, as before."""
    import sys
    from core.gui import main_window
    from core.gui.screens.inference_screen import InferenceScreen
    from core.gui.screens.shell import PartError
    qt_app()
    raised = []
    monkeypatch.setattr(sys, "excepthook", lambda kind, error, trace: raised.append(f"{kind.__name__}: {error}"))

    def broken():
        raise _CannotBeBuilt("the cell file could not be read")

    monkeypatch.setattr(main_window, "InferenceScreen", broken)
    window = build_window()
    rail = window.shell.rail
    try:
        _shown_off_screen(window)
        for row in ("inference", "prior", "inference"):
            rail.take_keyboard()                                  # the keyboard in the rail
            QTest.mouseClick(rail.row(row), Qt.LeftButton)
            assert raised == [], f"a click on the row of {row} raised: {raised}"
            assert isinstance(window.shell.stack.currentWidget(), PartError), row
            assert (window.current_place(), _marked(rail), window.focusWidget()) == (
                ("inference", None), ["inference"], rail.row("inference")), (row, window.focusWidget())
        monkeypatch.setattr(main_window, "InferenceScreen", InferenceScreen)
        _button(window.part("inference"), "Try again").click()
        rail.take_keyboard()
        QTest.mouseClick(rail.row("prior"), Qt.LeftButton)
        assert (raised, window.current_place(), window.focusWidget()) == (
            [], ("inference", "prior"), rail.row("prior")), (raised, window.current_place(), window.focusWidget())
    finally:
        window.hide()


def test_a_part_that_fails_to_build_leaves_no_panel_for_a_run_to_lock_and_the_next_run_goes_through(monkeypatch):
    """However a part fails to be built -- a panel's own construction raising partway (Parameter inference's
    narrowing round, at its first field), the part raising once its six steps are whole, or the window's wiring of
    the part raising while a run is live (the lock of its first step) -- no panel the failed build made is left among the panels a run locks or in the window's map of
    places, and nothing it made is left alive, a panel or a widget with no parent (a half-built part's own top
    widget among them); the part's error page stands in its place. A run's end then raises nothing: the foot says
    again that nothing is running, and no panel is left greyed. "Try again" builds the part whole."""
    from PySide6.QtCore import QEvent
    from core.gui import main_window
    from core.gui.panels.inference import tsnpe_tab
    from core.gui.panels.inference_tabs import (ConfigPanel, InferPanel, PosteriorPanel, PriorPanel, TSNPEPanel,
                                                ValidatePanel)
    from core.gui.panels.run_host import RunHost
    from core.gui.screens.inference_screen import InferenceScreen
    from core.gui.screens.shell import PartError
    app = qt_app()

    def raising(*_args, **_kwargs):
        raise _CannotBeBuilt("the cell file could not be read")

    def half_built():
        build_part(InferenceScreen)                               # its six steps are built, then it fails
        raise _CannotBeBuilt("the cell file could not be read")

    def held(window, kinds, before):
        """By the names of their kinds, what was made since ``before`` and is still held once the deletes asked for
        are done: the panels among the panels a run locks, in the window's map of places, and alive, and the
        widgets with no parent alive."""
        QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        made = [[thing for thing in found if thing not in before]
                for found in (RunHost._instances, window._places, QApplication.allWidgets())]
        return tuple(sorted(type(thing).__name__ for thing in found if isinstance(thing, kinds)) for found in made) + (
            sorted(type(alone).__name__ for alone in QApplication.topLevelWidgets() if alone not in before),)

    steps = (ConfigPanel, PriorPanel, PosteriorPanel, ValidatePanel, InferPanel, TSNPEPanel)
    for name, cls, kinds, holder, attribute, failing, during_a_run in (
            ("inference", InferenceScreen, steps, tsnpe_tab, "FloatField", raising, False),
            ("inference", InferenceScreen, steps, main_window, "InferenceScreen", half_built, False),
            ("inference", InferenceScreen, steps, ConfigPanel, "set_controls_enabled", raising, True)):
        window = build_window()
        runner, foot, raised = build_run_host(), window.shell.rail.foot, []
        before = set(RunHost._instances) | set(QApplication.allWidgets())
        stand_in = StandIn()
        if during_a_run:
            start_run(runner, stand_in)
        try:
            with monkeypatch.context() as failing_now:
                failing_now.setattr(holder, attribute, failing)
                window.go_to(name)
        finally:
            for busy in ([False] if during_a_run else []) + [True, False]:     # the run's end, and a run after it
                try:
                    if busy:
                        stand_in = StandIn()
                        start_run(runner, stand_in)
                    else:
                        stand_in.release()
                        turn_until(app, lambda: not controller().is_live())
                except Exception as error:                        # noqa: BLE001 -- recorded, then asserted
                    raised.append(repr(error))
        page = window.part(name)
        assert isinstance(page, PartError) and window.shell.stack.currentWidget() is page, attribute
        greyed = sorted(type(panel).__name__ for panel in RunHost._instances if not panel.controls.isEnabled())
        assert (raised, foot.accessibleName().startswith("Training finished"), greyed) == ([], True, []), (
            "a run's end did not go through", attribute, raised)
        assert held(window, kinds, before) == ([], [], [], []), (
            f"what the failed build of {name} made is still held", attribute, held(window, kinds, before))
        _button(page, "Try again").click()
        built = window.part(name)
        assert isinstance(built, cls) and len(built.panels()) == len(kinds), attribute
        assert set(built.panels()) <= set(RunHost._instances), attribute


def test_a_part_that_fails_to_build_while_a_run_is_live_leaves_the_runs_log_to_the_run(monkeypatch, capsys):
    """While a run is live its log shows what the run itself says: a part first opened then, whose construction
    raises, shows its error page, and its sentence, the error's kind and its trace go to the console the run's
    log stands in front of, not into the run's log, which still shows the run's own record."""
    from core.gui import main_window
    from core.gui.screens.shell import PartError
    app = qt_app()
    window = build_window()
    runner, stand_in, text = build_run_host(), StandIn(), RunText(controller())

    def shown():
        return "\n".join(text.texts())

    def broken():
        raise _CannotBeBuilt("the cell file could not be read")

    capsys.readouterr()
    start_run(runner, stand_in)
    try:
        stand_in.say("the run's own record")
        turn_until(app, lambda: "the run's own record" in shown(), 10)
        monkeypatch.setattr(main_window, "HelpScreen", broken)
        window.go_to("help")
        assert isinstance(window.part("help"), PartError)
    finally:
        stand_in.release()
    turn_until(app, lambda: not controller().is_live(), 10)
    console = capsys.readouterr().err
    assert "the run's own record" in shown() and not controller().is_live(), (
        f"the run's own record is lost: {shown()}")
    assert [words for words in ("could not be opened", "Traceback", "_CannotBeBuilt") if words in shown()] == [], (
        f"the run's log holds the failure: {shown()}")
    assert "error: Help could not be opened. the cell file could not be read" in console, (
        f"the console did not get the failure: {console!r}")
    assert "_CannotBeBuilt: the cell file could not be read" in console, f"the console got no trace: {console!r}"


def test_a_record_the_console_cannot_take_during_a_run_is_reported_and_not_raised(capsys):
    """While a run is live a record logged on another thread -- the window's own word -- goes to the console the
    run's log stands in front of. A console that cannot take it, whose encoding has no letter for a word of it, does
    not raise where the record was logged: the failed write is reported on that console's own error stream, as
    logging reports one, with the record's words escaped, so the console that could not take them can take the
    report, and the program goes on. The report never goes to the process's error stream of the moment, which
    during a run is the run's own: it would land in the run's text from the window's thread."""
    import io
    import logging
    import threading
    from core.gui import streams
    narrow = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
    made = []
    run = threading.Thread(target=lambda: made.append(streams._PumpLogHandler(None, None, (narrow, narrow))))
    run.start()                                       # the run's handler is made on the run's own thread
    run.join()
    record = logging.makeLogRecord({"name": "core.gui.main_window", "levelno": logging.ERROR, "levelname": "ERROR",
                                    "msg": "the \u03c7 probe table holds no row"})
    capsys.readouterr()
    made[0].handle(record)
    narrow.flush()
    said = narrow.buffer.getvalue().decode("ascii")
    assert "--- Logging error ---" in said and "UnicodeEncodeError" in said, (
        f"the failed write was not reported on the console: {said!r}")
    assert "Message: 'the \\u03c7 probe table holds no row'" in said, (
        f"the record's words were not written escaped: {said!r}")
    assert capsys.readouterr().err == "", "the failed write was reported on the process's error stream"


def test_the_error_page_writes_the_errors_message_as_a_sentence():
    """The error page gives the error's message as a sentence after its bold opening words: its first letter a
    capital only when its first word -- up to the first space, a comma, a semicolon or a colon at its end set aside
    -- is an ordinary word, letters alone, an apostrophe or a hyphen between two of them counted in, that starts
    with a small one; any other start is kept as it was raised: a name in code, a path, a number, a quotation. A
    message that holds no word outside its quotations, as a missing key's name is raised, follows the general
    sentence and a colon. A full stop stands at its end when it ends without a mark that ends a sentence, and
    nothing else of it changes. A message that is a sentence already is shown as it is, and an empty one leaves the
    opening words alone."""
    from core.gui.screens.shell import PartError
    qt_app()
    for message, shown in (("the cell file could not be read", "The cell file could not be read."),
                           ("The cell file could not be read.", "The cell file could not be read."),
                           ("is the cell file there?", "Is the cell file there?"),
                           ("missing: the bounds file", "Missing: the bounds file."),
                           ("missing, the bounds file", "Missing, the bounds file."),
                           ("missing; the bounds file", "Missing; the bounds file."),
                           ("can't multiply sequence by non-int of type 'float'",
                            "Can't multiply sequence by non-int of type 'float'."),
                           ("non-finite values in the prior", "Non-finite values in the prior."),
                           ("my-cells/x.txt not found", "my-cells/x.txt not found."),
                           ("'model' is missing", "'model' is missing."),
                           ("'model'", "Something went wrong that PRISM did not expect: 'model'."),
                           ("0", "Something went wrong that PRISM did not expect: 0."),
                           ("sbi_posterior.sample() failed", "sbi_posterior.sample() failed."),
                           ("cells/x.txt not found", "cells/x.txt not found."),
                           ("C:\\cells\\x.txt not found", "C:\\cells\\x.txt not found."),
                           ("x2 is out of its box", "x2 is out of its box."),
                           ("[Errno 2] No such file or directory: 'cell.txt'",
                            "[Errno 2] No such file or directory: 'cell.txt'."),
                           ("'NoneType' object has no attribute 'model'",
                            "'NoneType' object has no attribute 'model'."),
                           ("", "")):
        page = build_part(PartError, part_name="Help", error=_CannotBeBuilt(message), trace="")
        sentence = " ".join(words for words in ("Help could not be opened.", shown) if words)
        assert sentence in _shown_words(page), (message, _shown_words(page))


def test_the_rail_marks_a_part_before_it_is_built_and_the_pointer_waits_while_it_is(monkeypatch):
    """While a part is built at its first opening its row of the rail is marked already, and was drawn so, and the
    pointer shows the wait cursor; once the part is built the pointer is the window's own again, and so it is when
    the construction raised, the part's row then marked over its error page. A part handed by ``part`` is built
    under the wait cursor too, the rail left as it was."""
    from core.gui import main_window
    from core.gui.screens.help_screen import HelpScreen
    from core.gui.screens.models_screen import ModelsScreen
    from core.gui.screens.shell import PartError
    from core.gui.widgets.rail import PartRow
    app = qt_app()
    painted, seen = [], []
    kept = PartRow.paintEvent
    monkeypatch.setattr(PartRow, "paintEvent",
                        lambda row, event: (painted.append((row.place.key, row._current)), kept(row, event))[1])

    def watched(name, cls=None):
        """A construction of the part ``name`` that notes what the rail and the pointer show while it runs, then
        builds ``cls``, or raises when there is none."""
        def build(*handed):
            cursor = app.overrideCursor()
            seen.append((name, _marked(window.shell.rail), (name, True) in painted,
                         None if cursor is None else cursor.shape()))
            if cls is None:
                raise _CannotBeBuilt("the cell file could not be read")
            return build_part(cls, **({"on_saved": handed[0]} if handed else {}))
        return build

    monkeypatch.setattr(main_window, "ArtifactScreen", watched("records"))
    monkeypatch.setattr(main_window, "ModelsScreen", watched("models", ModelsScreen))
    monkeypatch.setattr(main_window, "HelpScreen", watched("help", HelpScreen))
    window = build_window()
    try:
        _shown_off_screen(window)
        for name, handed, marked in (("records", False, True), ("models", False, True), ("help", True, False)):
            painted.clear()
            if handed:
                window.part(name)
            else:
                window.go_to(name)
            assert seen[-1] == (name, [name] if marked else ["models"], marked, Qt.WaitCursor), seen[-1]
            assert app.overrideCursor() is None, f"the wait cursor outlived the build of {name}"
            assert _marked(window.shell.rail) == ([name] if marked else ["models"]), name
        assert isinstance(window.part("records"), PartError) and window.built_parts() == ("home", "models", "help")
    finally:
        window.hide()


def test_a_part_first_opened_during_a_run_comes_up_locked_and_is_freed_at_its_end():
    """A part first opened while a run is live comes up locked as the parts built already are: the controls of
    each of its panels are greyed, those of the six steps of Parameter inference, while the rail still opens every
    part, and the keyboard, which no locked setting can take, goes to the place's row of the rail instead of staying
    on the page the move left. When the run ends the panels are freed with the rest, and a move gives a page's
    first setting the keyboard again. The run here is a bare run host's, which no part holds."""
    qt_app()
    window = build_window()
    rail, runner = window.shell.rail, build_run_host()
    assert window.built_parts() == ("home",)
    with running(runner):
        assert window.built_parts() == ("home",), "a run's start built a part"
        window.go_to("home")                                      # the keyboard on Home's main button
        window.go_to("inference")
        panels = window._panels_of("inference", window.part("inference"))
        assert [panel.controls.isEnabled() for panel in panels] == [False] * len(panels), (
            "Parameter inference, first opened during a run, is not locked")
        assert (window.current_place()[0], window.focusWidget()) == ("inference", rail.row("model"))
        assert len(window._all_panels()) == 6 and not runner.controls.isEnabled()
    assert [panel.controls.isEnabled() for panel in window._all_panels()] == [True] * 6, "the run's end freed none"
    window.go_to("home")
    window.go_to("inference", "model")
    assert window.focusWidget() is window.part("inference").config_panel.model_combo


def test_a_part_handed_or_built_again_during_a_run_comes_up_locked_and_is_freed_at_its_end(monkeypatch):
    """A part built while a run is live comes up locked by every route, as one first opened by a move does: a part
    handed by ``part``, and a part built again by "Try again" on its error page, Parameter inference both times. The
    run's end frees them with the rest. The run here is a bare run host's, which no part holds."""
    from core.gui import main_window
    from core.gui.screens.inference_screen import InferenceScreen
    qt_app()

    def broken():
        raise _CannotBeBuilt("the cell file could not be read")

    handed = build_window()
    with running(build_run_host()):
        panels = handed._panels_of("inference", handed.part("inference"))
        assert [panel.controls.isEnabled() for panel in panels] == [False] * 6, "a part handed during a run is not locked"
    assert [panel.controls.isEnabled() for panel in handed._all_panels()] == [True] * 6, "the run's end freed none"
    monkeypatch.setattr(main_window, "InferenceScreen", broken)
    window = build_window()
    window.go_to("inference")                                     # its error page
    with running(build_run_host()):
        monkeypatch.setattr(main_window, "InferenceScreen", InferenceScreen)
        _button(window.part("inference"), "Try again").click()
        rebuilt = window.part("inference")
        assert isinstance(rebuilt, InferenceScreen)
        assert [panel.controls.isEnabled() for panel in rebuilt.panels()] == [False] * 6, (
            "a part built again during a run is not locked")
    assert [panel.controls.isEnabled() for panel in window._all_panels()] == [True] * 6, "the run's end freed none"


def test_a_refusal_shown_in_a_part_builds_no_other_part_and_asks_the_card_nothing(monkeypatch):
    """A refusal a panel of Parameter inference shows in the window builds no other part and asks the graphics card
    nothing."""
    from core.gui.panels.inference_tabs import InferPanel
    from core.refusals import Refusal
    qt_app()
    window = build_window()
    window.go_to("inference", "infer")
    calls = _card_and_programs(monkeypatch)
    window.panel(InferPanel)._on_error(Refusal("The observation length is blank.", field="t_obs"), "")
    assert (window.built_parts(), calls) == (("home", "inference"), []), (window.built_parts(), calls)


def test_a_part_never_opened_keeps_what_it_remembered_when_the_window_closes(tmp_path):
    """Closing the window writes what the parts opened in that launch remember and nothing for a part never
    opened: every value stored for one is as it was stored. Parameter inference's steps write what they remember as it
    comes into use and nothing at the close, so what they wrote stays too. Here Records alone is opened."""
    from core.gui import settings as st
    from core.gui.panels.inference import tsnpe_tab
    from core.gui.remembered import NUM_RUNS_KEY, POSTERIOR_KEY
    qt_app()
    every = build_window()                    # what each part writes as the window closes, off one that opened all
    for place in keys.PARTS:
        every.go_to(place.key)
    every.close()
    written = st.settings()
    remembered = {key: "kept from the last launch" for key in written.allKeys()
                  if key.split("/")[0] not in ("window", "artifacts")}
    groups = {key.split("/")[0] for key in remembered}
    assert groups == set(), groups
    remembered.update({key: "kept from the last launch" for key in (
        POSTERIOR_KEY, NUM_RUNS_KEY, tsnpe_tab.OBSERVATION_KEY, tsnpe_tab.NUM_RUNS_KEY, tsnpe_tab.RUN_SIZE_KEY)})
    st.use_ini_file(str(tmp_path / "kept.ini"))
    kept = st.settings()
    for key, value in remembered.items():
        kept.setValue(key, value)
    kept.sync()
    window = build_window()
    window.go_to("records")
    window.close()
    after = st.settings()
    assert {key: after.value(key) for key in remembered} == remembered, "a part never opened wrote at the close"
    assert [key for key in after.allKeys() if key.startswith("artifacts/")], "the part opened wrote nothing"


def test_the_memory_limit_in_force_does_not_wait_for_parameter_inference_to_be_opened(tmp_path, monkeypatch):
    """The limit remembered for this computer reaches the planner as the program starts, before the window is built
    and with no part but Home built, and the variable of the environment wins over it. Opening Parameter inference
    or Settings then changes nothing a run started before it would plan with."""
    from core import config
    from core.SBI import pipeline
    from core.gui import memory_limit
    from tests._fixtures import whole_program
    qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    monkeypatch.delenv(pipeline.VRAM_CEILING_ENV, raising=False)
    memory_limit.set_memory_limit(2.5)
    for ceiling, in_force in ((None, 2.5), ("6", 6.0)):
        config.SIM_VRAM_CEILING_GIB = 0.0                       # as a launch finds it
        if ceiling is not None:
            monkeypatch.setenv(pipeline.VRAM_CEILING_ENV, ceiling)
        with whole_program() as (_app, window):
            assert window.built_parts() == ("home",), ceiling
            assert (pipeline.vram_ceiling_gib(), config.SIM_VRAM_CEILING_GIB) == (in_force, 2.5), ceiling
            window.go_to("inference")
            window.go_to("settings")
            assert (pipeline.vram_ceiling_gib(), config.SIM_VRAM_CEILING_GIB) == (in_force, 2.5), ceiling


def test_what_this_computer_remembers_stands_before_the_window(tmp_path, monkeypatch):
    """The limit and the switch this computer remembers are in force by the moment the window is made, so that nothing
    the window does as it is built plans with less, or starts a run that asks Windows otherwise."""
    from core import config
    from core.SBI import pipeline
    from core.gui import app as gui_app
    from core.gui import memory_limit
    from tests._fixtures import whole_program
    qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    monkeypatch.delenv(pipeline.VRAM_CEILING_ENV, raising=False)
    memory_limit.set_memory_limit(2.5)
    memory_limit.set_keep_awake_wish(False)
    config.SIM_VRAM_CEILING_GIB = 0.0                           # as a launch finds them
    controller().set_keep_awake(True)
    seen, real = [], gui_app.MainWindow

    def as_the_window_is_made(*args, **kwargs):
        seen.append((config.SIM_VRAM_CEILING_GIB, controller().keep_awake_wish()))
        return real(*args, **kwargs)

    monkeypatch.setattr(gui_app, "MainWindow", as_the_window_is_made)
    with whole_program():
        pass
    assert seen == [(2.5, False)], "the window came before what this computer remembers"


def test_a_store_change_reaches_only_the_built_parts_and_a_part_built_later_lists_the_store_as_it_is(
        tmp_path, monkeypatch):
    """A change of the store in Records has every artifact picker of the parts built list the store again, before
    the steps' states are worked out again. The pickers are found by type, so that a picker added to a page is
    covered by construction: what is held is every one of them, in the order the parts' panels are read, the kinds
    of today among them, never a count, which a picker added later would break. A part not built yet has no
    picker to tell; built later, its pickers list the store as it is then."""
    from core.artifacts import ArtifactStore, use_store
    from core.gui.widgets.artifact_picker import StorePicker
    from tests._fixtures import write_observation
    qt_app()
    with use_store(ArtifactStore(tmp_path / "Artifacts")) as store:
        window = build_window()
        window.go_to("records")
        window.go_to("inference")
        pickers = [picker for panel in window._all_panels() for picker in panel.findChildren(StorePicker)]
        assert {"prior", "observation"} <= {picker.kind for picker in pickers}, pickers
        seen = []
        for picker in pickers:
            monkeypatch.setattr(picker, "refresh",
                                lambda kept=picker.refresh, picker=picker: (seen.append(picker), kept())[1])
        window.part("records").store_changed.emit()
        assert seen[:len(pickers)] == pickers, [picker.kind for picker in seen]
        later = build_window()
        later.go_to("records")
        made = write_observation(store, None, name="written_later")
        later.part("records").store_changed.emit()
        assert "inference" not in later.built_parts()
        later.go_to("inference")
        listed = [picker for panel in later._all_panels() for picker in panel.findChildren(StorePicker)
                  if picker.kind == "observation"]
        assert listed and all(made in [picker.combo.itemData(n) for n in range(picker.combo.count())]
                              for picker in listed), "a part built later lists the store as it was"


def test_home_reads_an_empty_session_before_parameter_inference_is_built(tmp_path):
    """Until Parameter inference is built Home reads a session that holds nothing, and that session's six steps'
    states as the rules give them, which the rail shows too: the states the part works out when it is built, so
    that its first opening changes nothing Home or the rail say. Home's reading builds no part."""
    from core.artifacts import ArtifactStore, use_store
    from core.gui.session import SbiSession
    from tests._fixtures import build_browse_store
    qt_app()
    build_browse_store(tmp_path / "Artifacts")                    # records, so that Home states its next step
    with use_store(ArtifactStore(tmp_path / "Artifacts")):
        window = build_window()
        rail, home, facts = window.shell.rail, window.part("home"), window._home_facts()
        empty = chain.step_states(SbiSession(), label=record_words.label_of)
        assert window.built_parts() == ("home",)
        assert (facts.session, facts.states) == (SbiSession(), empty)
        assert [rail.row(step.key).accessibleName() for step in keys.STEPS] == [state.spoken for state in empty]
        assert home.next_heading.label.text() == "Next: choose a model" and not home.is_first_time()
        window.go_to("inference")
        assert window.part("inference").step_states() == empty == window._home_facts().states
        assert [rail.row(step.key).accessibleName() for step in keys.STEPS] == [state.spoken for state in empty]


def test_a_part_built_later_reads_the_appearance_and_the_models_in_force(monkeypatch):
    """A change of appearance is shown on Settings once it is built, and a model of your own saved or deleted has
    the lists of models of the panels built judged again; a part not built yet is told neither, and reads both as
    they are when it is built: Settings marks the appearance in force, and a panel lists the models in force, step 1
    those a training on sets of recordings trains."""
    from core.config import VALID_MODELS
    from core.SBI import set_models
    qt_app()
    window = build_window()
    window.set_appearance_mode("dark")
    assert window.built_parts() == ("home",)
    window.go_to("settings")
    assert window.part("settings")._radios["dark"].isChecked(), "Settings built later shows another appearance"
    VALID_MODELS.append("DUFFING")                                 # a model of your own, saved
    monkeypatch.setattr(set_models, "trainable_models", lambda: ("DUFFING",))
    try:
        window._on_user_models_changed("DUFFING")
        assert "inference" not in window.built_parts()
        window.go_to("inference", "model")
        listed = window.part("inference").config_panel.model_combo
        assert [listed.itemData(n) for n in range(listed.count())] == ["DUFFING"], (
            "a part built later lists old models")
    finally:
        VALID_MODELS.remove("DUFFING")


# The key map in the window. A key of the map is a shortcut of the window, which only the window in front hears, so
# a test that presses one first brings the window to the front (``_in_front``).
def test_every_key_of_the_map_does_what_its_row_says(monkeypatch):
    """The window makes one shortcut for each row of the key map and no other, each in the window's own context,
    so that only the window in front hears it, and none repeating while its key is held down; each row of the rail
    names in its tool tip the keys that open its place, and Help prints the rows of the map. With the window in
    front, each part's key and each step's key, pressed where a person's key goes, shows that place and gives its
    page the keyboard as a shortcut gives it, so that the focus ring shows there; a part first opened by its key,
    and Parameter inference first opened by a step's key, is built under the wait cursor with its row of the rail
    marked already. The ring shows also where the keyboard already stood, after a click in the help text or a move
    the mouse made, neither of which shows it. The key to the run goes to the running place only while the foot is
    a button, and moves nothing once the run's end has been seen; the key between the rail and the page takes the
    keyboard from the page to the rail and back."""
    from PySide6.QtGui import QShortcut
    from core.gui import main_window, style
    from core.gui.panels.inference_tabs import InferPanel
    app = qt_app()
    built, kept = [], main_window.MainWindow._make

    def make(window, name):
        """The construction of a part, noting what the rail marks and what the pointer shows while it runs."""
        cursor = app.overrideCursor()
        built.append((name, _marked(window.shell.rail), None if cursor is None else cursor.shape()))
        return kept(window, name)

    monkeypatch.setattr(main_window.MainWindow, "_make", make)
    given = _given(monkeypatch)
    window, other = build_window(), build_window()      # first: a window that cannot be built leaves no follower
    rail = window.shell.rail
    follower = style.FocusFollower(app)
    monkeypatch.setattr(style, "_FOLLOWER", follower)         # the application's follower, as the window finds it
    try:
        made = sorted(((shortcut.key().toString(QKeySequence.PortableText), str(shortcut.property("does")),
                        shortcut.context(), shortcut.autoRepeat()) for shortcut in window.findChildren(QShortcut)),
                      key=repr)                          # in words, so that a shortcut made twice is named too
        assert made == sorted(((sequence, does, Qt.WindowShortcut, False) for sequence, does in keys.BINDINGS),
                              key=repr), f"the window's shortcuts are not the key map's rows: {made}"
        assert [row for row in made if row[0] in ("Ctrl+7", "Ctrl+8", "Ctrl+9")] == [], (
            "a key past the six parts is still bound")
        assert [rail.row(place.key).toolTip().rpartition(" (")[2] for place in keys.PARTS + keys.STEPS] == [
            ", ".join(place.keys) + ")" for place in keys.PARTS + keys.STEPS], "a row's tool tip names no key"
        _shown_off_screen(window)
        _shown_off_screen(other)
        with _in_front(window):
            for sequence, does in keys.BINDINGS:
                kind, _, name = does.partition(" ")
                if kind not in ("part", "step"):
                    continue
                part, page = (name, None) if kind == "part" else ("inference", name)
                first = part not in window.built_parts()
                del built[:], given[:]
                _press(window, sequence)
                shown, held = window.current_place(), window.focusWidget()
                assert shown[0] == part and (page is None or shown[1] == page), f"{sequence} opened {shown}"
                assert held is not None and window.part(part).isAncestorOf(held), f"{sequence}: no keyboard on the page"
                assert given[-1:] == [(held, Qt.ShortcutFocusReason)] and follower.target() is held, (
                    f"{sequence}: the page took the keyboard otherwise than as a shortcut gives it")
                row = shown[1] if part == "inference" else part
                assert built == ([(part, [row], Qt.WaitCursor)] if first else []), f"{sequence} built {built}"
            viewer = window.part("help").viewer
            for sequence in ("F1", "Ctrl+6"):          # Help opened by a click on its row, a click in its text, its key
                QTest.mouseClick(rail.row("help"), Qt.LeftButton)
                QTest.mouseClick(viewer.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(4, 4))
                assert (window.focusWidget(), follower.target()) == (viewer, None), (
                    "a click in the help text showed the ring")
                _press(window, sequence)
                assert follower.target() is viewer, f"{sequence}: no ring on the help text, which held the keyboard"
            for sequence, does in keys.BINDINGS:        # each place's own key, after a move the mouse made there
                kind, _, name = does.partition(" ")
                if kind in ("part", "step"):
                    QTest.mouseClick(window.shell, Qt.LeftButton)       # a press of the mouse ends the keys' turn
                    window.go_to(*((name, None) if kind == "part" else ("inference", name)))
                    held = window.focusWidget()
                    _press(window, sequence)
                    assert (window.focusWidget(), follower.target()) == (held, held), (
                        f"{sequence}: no ring on the control that held the keyboard")
            window.go_to("records")
            for sequence in ("Ctrl+7", "Ctrl+8", "Ctrl+9"):       # past the six parts: no key, nothing moves
                held = window.focusWidget()
                _press(window, sequence)
                assert (window.current_place(), window.focusWidget()) == (("records", None), held), (
                    f"{sequence} moved the window or the keyboard")
            window.go_to("home")
            _press(window, "Ctrl+R")
            assert (rail.foot.is_button(), window.current_place()) == (False, ("home", None)), (
                "the key to the run moved with nothing running")
            with running(build_run_host()):            # a run of a panel with no place: the foot is no button
                _press(window, "Ctrl+R")
                assert (rail.foot.is_button(), window.current_place()) == (False, ("home", None)), (
                    "the key to the run moved while the foot is no button")
            with running(window.panel(InferPanel)):
                del given[:]
                _press(window, "Ctrl+R")
                assert (rail.foot.is_button(), window.current_place()) == (True, ("inference", "infer")), (
                    "the key to the run did not go to the run")
                assert given[-1:] == [(rail.row("infer"), Qt.ShortcutFocusReason)], (     # its settings locked
                    "the running place took the keyboard otherwise than as a shortcut gives it")
            window.go_to("home")
            _press(window, "Ctrl+R")
            assert (rail.foot.is_button(), window.current_place()) == (False, ("home", None)), (
                "the key to the run moved after the run ended")
            window.go_to("records")
            field = window.focusWidget()
            _press(window, "F6")
            row = rail.row("records")
            assert (window.focusWidget(), given[-1:]) == (row, [(row, Qt.ShortcutFocusReason)]), (
                "the key between the rail and the page did not reach the rail")
            _press(window, "F6")
            assert (window.focusWidget(), given[-1:]) == (field, [(field, Qt.ShortcutFocusReason)]), (
                "the key between the rail and the page did not come back to the page")
        with _in_front(other):
            del built[:]
            _press(other, "Alt+3")
            assert (other.current_place(), built) == (("inference", "training"), [
                ("inference", ["training"], Qt.WaitCursor)]), f"a step's key opened {other.current_place()}: {built}"
        assert _cells(window.part("help").keys_table) == [list(row) for row in keys.KEYS], "Help prints another map"
    finally:
        window.hide()
        other.hide()
        follower.stop()


def test_the_key_between_the_rail_and_the_page_moves_the_keyboard_both_ways(monkeypatch):
    """F6 and Shift+F6 each move the keyboard between the rail and the page, either way round, as a shortcut gives
    it, the focus ring showing: from the page's first setting to the row of the place in sight, a step's row on a
    step's page, and from there back to that setting; from the run's foot, while it is a button, to the page; and
    from nowhere, when no control holds the keyboard, to the rail. On a page whose every setting a run has locked,
    the place's row, which the move gave the keyboard, gives it on to the page's first control that is not a button,
    and takes it back."""
    from PySide6.QtWidgets import QPushButton, QToolButton
    from core.gui import style
    from core.gui.panels.inference_tabs import InferPanel
    app = qt_app()
    given = _given(monkeypatch)
    window = build_window()                             # first: a window that cannot be built leaves no follower
    rail = window.shell.rail
    follower = style.FocusFollower(app)
    try:
        _shown_off_screen(window)
        with _in_front(window):
            for part, page, row in (("records", None, "records"), ("inference", "training", "training"),
                                    ("models", "builder", "models"), ("help", None, "help")):
                window.go_to(part, page)
                first = window.focusWidget()
                for sequence, to in (("F6", rail.row(row)), ("F6", first), ("Shift+F6", rail.row(row)),
                                     ("Shift+F6", first)):
                    _press(window, sequence)
                    assert (window.focusWidget(), given[-1], follower.target()) == (
                        to, (to, Qt.ShortcutFocusReason), to), f"{part}: {sequence} did not move the keyboard as a key"
            window.go_to("home")
            window.focusWidget().clearFocus()
            assert window.focusWidget() is None
            _press(window, "F6")
            assert window.focusWidget() is rail.row("home"), "the key from nowhere did not reach the rail"
            with running(window.panel(InferPanel)):
                window.go_to("home")
                _press(window, "F6")
                QTest.keyClick(window.focusWidget(), Qt.Key_Tab)            # on to the foot, a button now
                assert window.focusWidget() is rail.foot, "Tab from the rail did not reach the foot"
                _press(window, "F6")
                assert window.focusWidget() is window.part("home").first_focus(), "the foot kept the keyboard"
                window.go_to("inference", "infer")                           # every setting locked by the run
                assert window.focusWidget() is rail.row("infer"), "a move to a page a run locks left the rail"
                _press(window, "F6")
                held = window.focusWidget()
                assert window.part("inference").isAncestorOf(held) and held.isEnabled(), (
                    "the key did not reach a page a run locks")
                assert not isinstance(held, (QPushButton, QToolButton)) and given[-1] == (
                    held, Qt.ShortcutFocusReason), "the key gave a page a run locks a button, or not as a key"
                _press(window, "Shift+F6")
                assert window.focusWidget() is rail.row("infer"), "the key did not take the keyboard back to the rail"
    finally:
        window.hide()
        follower.stop()


def test_the_help_key_opens_help(monkeypatch):
    """F1 opens Help from wherever the window is -- a step, Records, the model builder with the keyboard in a field
    one types in, Help itself -- and so does Ctrl+6: Help is shown, its row of the rail is
    marked, the window says where it is, and the help text takes the keyboard as a shortcut gives it."""
    qt_app()
    given = _given(monkeypatch)
    window = build_window()
    said = []
    window.place_changed.connect(lambda part, page: said.append((part, page)))
    try:
        _shown_off_screen(window)
        with _in_front(window):
            for start in (("inference", "training"), ("records", None), ("models", "builder"), ("help", None)):
                for sequence in ("F1", "Ctrl+6"):
                    window.go_to(*start)
                    del said[:]
                    _press(window, sequence)
                    viewer = window.part("help").viewer
                    assert (window.current_place(), _marked(window.shell.rail), said) == (
                        ("help", None), ["help"], [("help", None)]), f"{sequence} did not open Help from {start}"
                    assert (window.focusWidget(), given[-1]) == (viewer, (viewer, Qt.ShortcutFocusReason)), (
                        f"{sequence} from {start}: the help text did not take the keyboard as a key gives it")
    finally:
        window.hide()


def test_escape_in_the_rail_gives_the_keyboard_back_to_the_page_and_elsewhere_moves_nothing(monkeypatch):
    """Escape in the rail, on the row of the place in sight or on another row the arrows reached, gives the page in
    sight its first setting, as a shortcut gives it; on a page whose every setting another page's run has locked, the
    page's first control that is not a button, never the rail again, and from the run's foot the same; over the run's
    own page, from the run's foot, the keyboard stays on the foot. Escape anywhere else moves nothing: no page changes,
    the keyboard stays where it is and nothing is said; and a run goes on, its stop asked by no Escape, in the rail or
    on its own page's stop button."""
    from PySide6.QtWidgets import QPushButton, QToolButton
    from core.gui.panels.inference_tabs import TSNPEPanel
    qt_app()
    given = _given(monkeypatch)
    window = build_window()
    rail = window.shell.rail
    said = []
    window.place_changed.connect(lambda part, page: said.append((part, page)))
    try:
        _shown_off_screen(window)
        with _in_front(window):
            for part, page in (("help", None), ("inference", "prior"), ("records", None), ("models", "builder")):
                window.go_to(part, page)
                first = window.focusWidget()
                rail.take_keyboard()
                QTest.keyClick(window.focusWidget(), Qt.Key_Down)           # another row the arrows reached
                QTest.keyClick(window.focusWidget(), Qt.Key_Escape)
                assert (window.focusWidget(), given[-1]) == (first, (first, Qt.ShortcutFocusReason)), (
                    f"Escape in the rail did not give the first setting of {part} the keyboard as a key")
                del said[:]
                QTest.keyClick(first, Qt.Key_Escape)
                assert (window.current_place()[0], window.focusWidget(), said) == (part, first, []), (
                    f"Escape on the first setting of {part} moved something")
            runner = window.panel(TSNPEPanel)              # a page whose run's page takes its column
            with running(runner):
                window.go_to("inference", "prior")                         # every setting locked by the run
                QTest.keyClick(window.focusWidget(), Qt.Key_Escape)
                held = window.focusWidget()
                assert not rail.isAncestorOf(held), "Escape left the keyboard in the rail over a locked page"
                assert window.part("inference").isAncestorOf(held), "Escape gave the keyboard away from a locked page"
                assert not isinstance(held, (QPushButton, QToolButton)), "Escape gave a button of a locked page it"
                for target in ("prior", "narrowing"):
                    window.go_to("inference", target)
                    rail.take_keyboard()
                    QTest.keyClick(window.focusWidget(), Qt.Key_Tab)        # the foot, a button while the run is live
                    assert window.focusWidget() is rail.foot, "Tab from the rail did not reach the foot"
                    QTest.keyClick(rail.foot, Qt.Key_Escape)
                    if target == "prior":
                        assert window.part("inference").isAncestorOf(window.focusWidget()), (
                            "Escape on the foot moved nothing")
                    else:
                        assert window.focusWidget() is rail.foot, "Escape on the foot over the run's own page moved"
                stop = runner.run_view.stop_button
                assert (controller().is_live(), controller().status.stop_requested,
                        controller()._run.token.requested.is_set(), stop.isEnabled()) == (
                    True, False, False, True), "Escape in the rail asked the run to stop"
                stop.setFocus(Qt.TabFocusReason)
                del said[:]
                QTest.keyClick(stop, Qt.Key_Escape)
                assert (controller().is_live(), controller().status.stop_requested,
                        controller()._run.token.requested.is_set(), stop.isEnabled()) == (
                    True, False, False, True), "Escape asked the run to stop"
                assert (window.current_place(), window.focusWidget(), said) == (
                    ("inference", "narrowing"), stop, []), "Escape on the stop button moved something"
    finally:
        window.hide()


def test_tab_reaches_the_rail_then_the_foot_when_it_is_a_button_then_the_page():
    """The Tab key reaches the rail's list as one stop, on the row of the place in sight, then the run's foot while
    it is a button, then the page from its first stop on, and from the page's last stop the rail again; Shift+Tab
    walks the same stops backwards. No other row of the rail is a stop, the steps under Parameter inference
    neither."""
    from core.gui.panels.inference_tabs import InferPanel
    qt_app()
    window = build_window()
    rail = window.shell.rail

    def walk(start, key, count):
        """Where the keyboard goes, press after press of ``key`` from ``start``: the rail, the foot, or the page."""
        start.setFocus(Qt.TabFocusReason)
        been = []
        for _ in range(count):
            QTest.keyClick(window.focusWidget(), key, Qt.ShiftModifier if key == Qt.Key_Backtab else Qt.NoModifier)
            held = window.focusWidget()
            been.append("foot" if held is rail.foot else held if rail.isAncestorOf(held) else
                        "page" if window.shell.stack.currentWidget().isAncestorOf(held) else held)
        return been

    try:
        _shown_off_screen(window)
        for part, page, row in (("home", None, "home"), ("inference", "training", "training"),
                                ("records", None, "records"), ("help", None, "help")):
            window.go_to(part, page)
            stops = walk(rail.row(row), Qt.Key_Tab, 40)
            assert stops[0] == "page" and set(stops) == {"page", rail.row(row)}, (
                f"{part}: Tab reached another stop than the rail's row and the page")
            assert stops[stops.index(rail.row(row)) + 1] == "page", f"{part}: after the rail Tab did not reach the page"
            back = walk(rail.row(row), Qt.Key_Backtab, 40)
            assert back[0] == "page" and set(back) == {"page", rail.row(row)}, (
                f"{part}: Shift+Tab reached another stop than the rail's row and the page")
        with running(window.panel(InferPanel)):
            for part in ("home", "help"):
                window.go_to(part)
                assert walk(rail.row(part), Qt.Key_Tab, 2) == ["foot", "page"], (
                    f"{part}: Tab from the rail did not reach the foot, a button, and then the page")
                first = window.focusWidget()
                assert walk(first, Qt.Key_Backtab, 2) == ["foot", rail.row(part)], (
                    f"{part}: Shift+Tab from the page did not reach the foot and then the rail")
    finally:
        window.hide()


def test_after_a_move_the_keyboard_is_on_the_pages_first_setting_never_on_a_button_that_starts_a_run(monkeypatch):
    """After a move to any place -- by its key, each part and each step, and by ``go_to``, each page of a part that
    has several -- the keyboard is on the place's first setting, or on the button the place names to start at, which
    opens a place and starts nothing: Home's main button, and the button of Your own models' list that opens the
    builder. It is never on a button that starts or stops a run. Enter there starts no run, raises nothing and asks
    nothing, and neither does a press of the button a place names. A part that cannot be built, opened by its key or
    by Enter on its row of the rail, gives the keyboard to its error page's "Try again", as a shortcut gives it."""
    from PySide6.QtWidgets import QAbstractButton, QPushButton, QToolButton
    from core.gui import main_window
    from core.gui.run.controller import RunController
    from tests._fixtures import all_asked, forget_asked
    qt_app()
    given = _given(monkeypatch)
    started, raised = [], []
    # the controller's own start, which every page reaches whether or not its class goes through its base class's dispatch
    monkeypatch.setattr(RunController, "dispatch",
                        lambda held, *args, **kwargs: started.append(type(kwargs.get("host")).__name__))
    monkeypatch.setattr(sys, "excepthook", lambda kind, error, trace: raised.append(repr(error)))
    window = build_window()
    moves = ([(sequence, *(("inference", does[5:]) if does.startswith("step ") else (does[5:], None)))
              for sequence, does in keys.BINDINGS if does.startswith(("part ", "step "))]
             + [(None, "models", "list"), (None, "models", "builder")])
    try:
        _shown_off_screen(window)
        with _in_front(window):
            for sequence, part, page in moves:
                window.go_to("records")
                if sequence is None:
                    window.go_to(part, page)
                else:
                    _press(window, sequence)
                assert window.current_place()[0] == part and page in (None, window.current_place()[1]), (
                    f"{sequence or 'go_to'} did not open {part}, {page}")
                held, place = window.focusWidget(), window.current_place()
                named = getattr(window.part(part), "first_focus", lambda: None)()
                assert held is not None and window.part(part).isAncestorOf(held) and held.isEnabled(), (
                    f"{place}: the page holds no keyboard")
                if isinstance(held, (QPushButton, QToolButton)):
                    assert held is named, f"{place}: the keyboard is on a button the place does not name"
                forget_asked()
                QTest.keyClick(held, Qt.Key_Return)
                # Enter presses a button the place names, which moves and starts nothing; on a setting it does nothing.
                assert (started, raised, all_asked()) == ([], [], []), (
                    f"{place}: Enter started a run, raised or asked something: {started} {raised}")
                assert (window.current_place() != place) == isinstance(held, QPushButton), f"{place}: the wrong move"
                if isinstance(held, QAbstractButton) and held is named:
                    held.click()
                    assert (started, raised, all_asked()) == ([], [], []), (
                        f"{place}: the button the place names started a run or raised: {started} {raised}")
    finally:
        window.hide()

    def broken():
        raise _CannotBeBuilt("the cell file could not be read")

    monkeypatch.setattr(main_window, "ArtifactScreen", broken)
    window = build_window()
    try:
        _shown_off_screen(window)
        with _in_front(window):
            _press(window, "Ctrl+3")
            again = _button(window.part("records"), "Try again")
            assert (window.focusWidget(), given[-1]) == (again, (again, Qt.ShortcutFocusReason)), (
                "the key of a part that cannot be built did not give its error page's Try again the keyboard")
            window.shell.rail.take_keyboard()
            QTest.keyClick(window.focusWidget(), Qt.Key_Return)
            assert (window.focusWidget(), given[-1]) == (again, (again, Qt.ShortcutFocusReason)), (
                "Enter on the row of a part that cannot be built did not give Try again the keyboard")
    finally:
        window.hide()


def test_no_key_fires_while_a_question_is_open():
    """While a question the window asks is open over the window, no key of the map does anything, pressed at the
    window or at the question, with the question in front as the screen puts it or with the window there: the place,
    the keyboard and the rail stay as they were, and nothing is said. Once the question is answered and the window
    is in front again, the same keys move as their rows say."""
    from core.gui.widgets.ask import Ask
    qt_app()
    window = build_window()
    said = []
    window.place_changed.connect(lambda part, page: said.append((part, page)))
    try:
        _shown_off_screen(window)
        window.go_to("models")
        held = window.focusWidget()
        question = Ask(window, "Start a new session?", "Applying a model replaces the whole session.", "Keep it",
                       "Apply and start a new session", loses_work=True)
        question.setAttribute(Qt.WA_DontShowOnScreen)
        question.show()                       # modal over the window, as the window shows it, with no loop of its own
        del said[:]
        try:
            for front, named in ((question, "the question"), (window, "the window")):
                with _in_front(front):
                    for sequence, _does in keys.BINDINGS:
                        for at in (window, question):
                            _press(at, sequence)
                    assert (window.current_place(), window.focusWidget(), _marked(window.shell.rail), said) == (
                        ("models", "list"), held, ["models"], []), f"a key moved the window, {named} in front"
        finally:
            question.reject()
        assert question.isHidden(), "the question is still open"
        with _in_front(window):
            for sequence, place in (("Ctrl+3", ("records", None)), ("Alt+2", ("inference", "prior")),
                                    ("F1", ("help", None))):
                _press(window, sequence)
                assert window.current_place() == place, f"{sequence} moved nothing once the question was answered"
    finally:
        window.hide()


def test_help_prints_the_key_map():
    """Help prints the key map under its help text: a table under the heading "Keys", with the columns "Key" and
    "What it does" and a row for each row of the map, in its order and its words, and no row to select, so that it
    takes no stop of the Tab key. In a window of the ordinary opening size the table stands whole under the text,
    which takes the room left, and nothing scrolls; in the smallest window the text keeps its least height, the
    table stands whole under it, and the two scroll together under the page's heading. Exactly while they scroll,
    the middle that holds them is a stop of the Tab key, reached by Shift+Tab from the text, and keeps the room of
    its focus ring round what it holds, with the bar's gap beside it, so that the ring crosses nothing it holds."""
    from PySide6.QtWidgets import QAbstractItemView
    qt_app()
    window = build_window()
    shown = window.part("help")
    table = shown.keys_table
    assert (_titles(table), _cells(table)) == (["Key", "What it does"], [list(row) for row in keys.KEYS]), (
        f"Help's table is not the key map: {_titles(table)}")
    assert (table.view.focusPolicy(), table.view.selectionMode()) == (Qt.NoFocus, QAbstractItemView.NoSelection), (
        "Help's table takes a stop of the Tab key or a selection")
    try:
        for size, scrolls in (((1300, 820), False), ((900, 600), True)):
            _shown_off_screen(window, *size)
            window.go_to("help")
            QApplication.processEvents()
            bar = shown.middle.verticalScrollBar()
            text_ends = shown.viewer.mapTo(shown, QPoint(0, shown.viewer.height())).y()
            assert table.mapTo(shown, QPoint(0, 0)).y() > text_ends, f"the table is not under the text at {size}"
            assert table.height() == table.sizeHint().height(), f"the table is cut at {size}"
            assert (bar.maximum() > 0, shown.viewer.height() == design.HELP_VIEWER_MIN_H) == (scrolls, scrolls), (
                f"at {size} the middle scrolls {bar.maximum()} px and the text is {shown.viewer.height()} px high")
            shown.viewer.setFocus(Qt.TabFocusReason)
            QTest.keyClick(shown.viewer, Qt.Key_Backtab, Qt.ShiftModifier)
            assert (window.focusWidget() is shown.middle) == scrolls, (
                f"at {size} Shift+Tab from the text did not reach the middle exactly while it scrolls")
            room = design.SIZE["focus_ring"] + design.SIZE["focus_gap"] if scrolls else 0
            kept = shown.middle.widget().layout().contentsMargins()
            got = (shown.middle.focusPolicy(), (kept.left(), kept.top(), kept.right(), kept.bottom()))
            assert got == (Qt.TabFocus if scrolls else Qt.NoFocus,
                           (room, room, room + (design.SIZE["scroll_gap"] if scrolls else 0), room)), (
                f"the middle at {size}: {got}")
    finally:
        window.hide()


# One PRISM at a time. A start claims the settings file it was given; a test claims one of its own, in its own
# temporary folder, and lets go of what it claimed before it ends.
def _answers(name):
    """Whether a local server listens under ``name``: a connection to it is made, and let go at once."""
    from PySide6.QtNetwork import QLocalSocket
    socket = QLocalSocket()
    socket.connectToServer(name)
    made = socket.waitForConnected(300)
    socket.abort()
    return made


def test_no_key_is_made_outside_the_key_map():
    """Every key of the window is made in one place: the window's loop over the key map, which Help prints and the
    keys' test reads. No other line under core/gui makes a shortcut or sets one on an action, so that a key added
    anywhere else cannot escape them."""
    from pathlib import Path
    gui = Path(__file__).resolve().parents[1] / "core" / "gui"
    made = []
    for path in sorted(gui.rglob("*.py")):
        lines = path.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines):
            if "QShortcut(" in line or "setShortcut(" in line:
                above = next((earlier.strip() for earlier in reversed(lines[:number]) if earlier.strip()), "")
                made.append((path.relative_to(gui).as_posix(), line.strip(), above))
    assert made == [("main_window.py", "shortcut = QShortcut(QKeySequence(sequence), self)",
                     "for sequence, does in keys.BINDINGS:")], made


def test_which_case_a_start_of_prism_falls_in():
    """A start that took the lock starts; one that found it held is handed over when the open PRISM took its
    connection; when nothing took it, it starts once the lock was removed, and gives up when the lock could not be
    removed."""
    from core.gui.one_instance import start_case
    cases = [(start_case(locked=True, connected=False, removed=None), "start"),
             (start_case(locked=False, connected=True, removed=None), "hand_over"),
             (start_case(locked=False, connected=False, removed=True), "start_after_removal"),
             (start_case(locked=False, connected=False, removed=False), "give_up")]
    assert [got for got, _wanted in cases] == [wanted for _got, wanted in cases]


def test_the_servers_name_is_one_per_settings_file(tmp_path):
    """The server a second start knocks on is named after the settings file: two files, two names; one file whose
    path is written another way -- its letters in another case where the system does not tell them apart, as on
    Windows, the other separator, a "." or a ".." among its folders -- one name; and the name is one a local server
    listens under."""
    import os
    from PySide6.QtNetwork import QLocalServer
    from core.gui.one_instance import server_name
    qt_app()
    path = str(tmp_path / "PRISM" / "PRISM.ini")
    folds = os.path.normcase("A") == "a"                 # the system's paths do not tell a letter's case apart
    assert folds == (os.name == "nt"), "the case of a path's letters is not set aside on Windows alone"
    ways = ((path.upper(),) if folds else ()) + (path.replace("\\", "/"), str(tmp_path / "PRISM" / "." / "PRISM.ini"),
                                                 str(tmp_path / "PRISM" / "other" / ".." / "PRISM.ini"))
    names = {server_name(way) for way in ways} | {server_name(path)}
    assert len(names) == 1, f"one settings file, written {len(ways) + 1} ways, names {len(names)} servers"
    assert server_name(str(tmp_path / "Another" / "PRISM.ini")) != server_name(path), "two settings files share a name"
    server = QLocalServer()
    try:
        assert server.listen(server_name(path)), "no local server listens under the name"
    finally:
        server.close()


def test_a_second_start_is_handed_over_even_while_the_first_is_busy(tmp_path, monkeypatch, brought_forward):
    """A second start on the settings file of a PRISM that is open -- one that holds the lock and listens -- connects
    at once and is handed over, though the open one's event loop has not run since: before it knocks, it lets the
    open one's process take the front. The open one hears the knock when its loop next runs, and not before: not
    while its main thread is held for a second, as while a figure is drawn. The second start claims as a start in
    another process does: in this one it would be handed back the claim the process holds."""
    import os
    from core.gui import one_instance
    from tests._fixtures import as_another_process, pump
    app = qt_app()
    path = str(tmp_path / "prism.ini")
    first = one_instance.claim(path)
    heard, knock = [], one_instance._knock
    first.knocked.connect(lambda: heard.append(True))
    monkeypatch.setattr(one_instance, "_knock", lambda *told: brought_forward.append(("knock",)) or knock(*told))
    try:
        began = time.monotonic()
        with as_another_process():
            second = one_instance.claim(path)
        took = time.monotonic() - began
        assert (first.case, second.case, one_instance.current() is first) == ("start", "hand_over", True), (
            first.case, second.case)
        assert took < 0.5, "the second start was not handed over at once"
        assert brought_forward == [("allow_foreground", os.getpid()), ("knock",)], (
            "the open PRISM was not let take the front before the knock")
        time.sleep(1.0)                               # the open PRISM's main thread is held
        assert heard == [], "the knock was heard before the event loop ran"
        pump(app, 0.2)
        assert heard == [True], "the open PRISM did not hear the knock once its event loop ran"
    finally:
        first.release()


def test_a_lock_left_by_a_prism_that_died_is_taken(tmp_path):
    """A PRISM that died -- its process ended at once, saying nothing -- leaves its lock file behind, and the next
    start takes the lock at once: the toolkit sees that the process the lock names is gone."""
    import os
    import subprocess
    import sys
    import threading
    from pathlib import Path
    from core.gui import one_instance
    qt_app()
    path = str(tmp_path / "prism.ini")
    code = ("import sys\n"
            "sys.path.insert(0, sys.argv[2])\n"
            "from PySide6.QtCore import QCoreApplication\n"
            "from core.gui import one_instance\n"
            "app = QCoreApplication([])\n"
            "print(one_instance.claim(sys.argv[1]).case, flush=True)\n"
            "sys.stdin.read()\n")
    repo = str(Path(__file__).resolve().parents[1])
    child = subprocess.Popen([sys.executable, "-c", code, path, repo], cwd=repo, env=dict(os.environ),
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    stop = threading.Timer(60, child.kill)            # a child that hangs is ended, and its line reads empty
    stop.start()
    try:
        said = child.stdout.readline().strip()
        assert said == "start", f"the PRISM that is to die did not start: {said!r}"
        child.kill()
        child.wait(timeout=30)
        assert (tmp_path / "PRISM.lock").is_file(), "the lock file went with its process"
        taken = one_instance.claim(path, tries=1, pause_ms=0)
        try:
            assert (taken.case, one_instance.current() is taken) == ("start", True), "the lock was not taken at once"
        finally:
            taken.release()
    finally:
        stop.cancel()
        if child.poll() is None:
            child.kill()
        child.wait(timeout=30)
        child.stdout.close()
        child.stdin.close()


def test_a_lock_nothing_answers_for_is_removed_and_taken_or_else_the_start_gives_up(tmp_path, brought_forward):
    """When the lock is held and nothing takes the connection, the start knocks as it is told (the next test counts
    the knocks); then it removes the lock, takes it and listens, where the lock can be removed -- here a lock file
    that names no process. Where it cannot, the lock's holder lives and does not answer -- here one that never
    listens -- and the start gives up, holding nothing and listening for nothing, having let the holder's process
    take the front."""
    import os
    from PySide6.QtCore import QLockFile
    from core.gui import one_instance
    qt_app()
    path = str(tmp_path / "prism.ini")
    name = one_instance.server_name(path)
    (tmp_path / "PRISM.lock").write_bytes(b"")       # a lock file that names no process
    taken = one_instance.claim(path, tries=3, pause_ms=100)
    try:
        assert (taken.case, one_instance.current() is taken, _answers(name)) == ("start_after_removal", True, True), (
            "the lock nothing answers for was not removed and taken, or nothing listens")
        assert brought_forward == [], "a lock that names no process let a process take the front"
    finally:
        taken.release()
    holder = QLockFile(str(tmp_path / "PRISM.lock"))
    holder.setStaleLockTime(0)
    assert holder.tryLock(0), "the lock was not let go"
    try:
        refused = one_instance.claim(path, tries=2, pause_ms=100)
        assert (refused.case, one_instance.current(), _answers(name)) == ("give_up", None, False), (
            "the start did not give up beside a living holder")
        assert brought_forward == [("allow_foreground", os.getpid())], "the living holder was not let take the front"
    finally:
        holder.unlock()


def test_a_start_knocks_as_many_times_as_it_is_told_a_pause_apart(tmp_path, monkeypatch):
    """Beside a living holder of the lock that never answers, a start knocks as many times as it is told, with the
    pause it is told between two knocks and none before the first, and then gives up; told nothing, it knocks three
    times a second apart. The knocks are counted and the pauses noted, and nothing waits."""
    import inspect
    from types import SimpleNamespace
    from PySide6.QtCore import QLockFile
    from PySide6.QtNetwork import QLocalSocket
    from core.gui import one_instance
    qt_app()
    tried, slept = [], []

    class Counted(QLocalSocket):
        def connectToServer(self, name):
            tried.append(name)
            super().connectToServer(name)

    monkeypatch.setattr(one_instance, "QLocalSocket", Counted)
    monkeypatch.setattr(one_instance, "time", SimpleNamespace(sleep=slept.append))
    holder = QLockFile(str(tmp_path / "PRISM.lock"))
    holder.setStaleLockTime(0)
    assert holder.tryLock(0), "the lock could not be held for the test"
    got = []
    try:
        for told in ({"tries": 2, "pause_ms": 50}, {"tries": 4, "pause_ms": 70}, {}):
            del tried[:], slept[:]
            got.append((one_instance.claim(str(tmp_path / "prism.ini"), **told).case, len(tried), list(slept)))
    finally:
        holder.unlock()
    assert got == [("give_up", 2, [0.05]), ("give_up", 4, [0.07] * 3), ("give_up", 3, [1.0, 1.0])], got
    told = {name: parameter.default for name, parameter in inspect.signature(one_instance.claim).parameters.items()
            if name in ("tries", "pause_ms")}
    assert told == {"tries": 3, "pause_ms": 1000}, told


def test_the_lock_is_made_in_a_settings_folder_that_is_not_there_yet(tmp_path):
    """On a computer where PRISM has never run, the folder of the settings file is not there yet: the start makes it,
    takes the lock in it and listens; once let go, the lock file is gone."""
    from core.gui import one_instance
    qt_app()
    folder = tmp_path / "not" / "yet"
    taken = one_instance.claim(str(folder / "prism.ini"), tries=1, pause_ms=0)
    try:
        assert (taken.case, (folder / "PRISM.lock").is_file(), _answers(one_instance.server_name(
            str(folder / "prism.ini")))) == ("start", True, True), "the lock was not taken in the folder made for it"
    finally:
        taken.release()
    assert sorted(path.name for path in folder.iterdir()) == [], "the lock file stays after it was let go"


def test_a_lock_that_cannot_be_made_holds_no_start_back(tmp_path, caplog):
    """Where the lock cannot be made at all, PRISM starts all the same, holding no lock and listening for nothing,
    and a warning names the lock: here once where the settings file's folder is a file, and once where a folder
    stands in the lock's place, which names no process and cannot be removed."""
    import logging
    from core.gui import one_instance
    qt_app()
    a_file = tmp_path / "a-file"
    a_file.write_text("")
    (tmp_path / "beside" / "PRISM.lock").mkdir(parents=True)
    for settings_file in (a_file / "prism.ini", tmp_path / "beside" / "prism.ini"):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="core.gui.one_instance"):
            made = one_instance.claim(str(settings_file), tries=1, pause_ms=0)
        said = [record.getMessage() for record in caplog.records if record.name == "core.gui.one_instance"]
        assert (made.case, one_instance.current(), _answers(one_instance.server_name(str(settings_file)))) == (
            "start", None, False), "the start was turned away, or holds a lock or a listener"
        assert len(said) == 1 and str(settings_file.parent / "PRISM.lock") in said[0], "no warning names the lock"


def test_a_start_handed_over_builds_no_window_and_exits_zero(tmp_path, monkeypatch, brought_forward):
    """A start of PRISM while PRISM is open on its settings file hands over to the open one: it builds no window and
    no other widget, sets nothing of the look on the process -- the icon, the text size, the style, the fonts, the
    appearance, the figure settings -- and hands back the application with no window, having let the open one's
    process take the front; the open one hears the knock when its loop runs. With no error stream, as a start with
    no console has none, it hands over all the same. The entry point, beside the same open PRISM, ends with the
    status 0, showing nothing, building nothing and running no event loop: it hands over before it builds anything.
    Its build is stood in for, so that a start that went on past its hand-over would build nothing here for real."""
    import os
    import sys
    from core.gui import one_instance, settings
    from tests._fixtures import as_another_process, process_state, pump, whole_program
    app = qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    monkeypatch.setattr(sys, "stderr", None)
    found = process_state(app)                       # the collector run first: what an earlier test dropped is gone
    widgets = found["top-level widgets"]
    with whole_program(held_by_another=True) as built:
        changed = sorted(key for key, value in process_state(app).items() if value != found[key])
        assert set(changed) <= {"names", "root log handler", "quiet segment bar", "default store", "one-PRISM lock",
                                "local servers"}, f"the start that was handed over set {changed}"
        held = one_instance.current()
        heard = []
        held.knocked.connect(lambda: heard.append(True))
        assert (built, held.case) == ((app, None), "start"), "the start that was handed over built a window"
        assert len(QApplication.topLevelWidgets()) == widgets, "the start that was handed over built a widget"
        assert brought_forward == [("allow_foreground", os.getpid())], "the open PRISM was not let take the front"
        pump(app, 0.2)
        assert heard == [True], "the open PRISM did not hear the knock"
    from core.gui import __main__ as entry
    from core.gui import app as gui_app
    ran, built = [], []
    monkeypatch.setattr(QApplication, "exec", lambda application: ran.append("a loop") or 3)
    monkeypatch.setattr(gui_app, "build_app", lambda **handed: built.append(handed))
    held = one_instance.claim(settings.settings().fileName())          # the open PRISM
    try:
        with _names_kept(app), as_another_process():
            assert (_main(entry), ran, built) == (0, [], []), (
                "the start that was handed over built the program or ran an event loop")
    finally:
        held.release()


def test_a_start_beside_a_prism_that_never_answers_ends_with_the_status_one(tmp_path, monkeypatch, capsys):
    """The whole program started beside a living holder of the lock that never answers -- a PRISM busy past the
    start's three knocks, or one that does not listen -- builds no window and no other widget, holds no claim, says
    in one line that PRISM did not answer, and ends with the status 1. What the start's claim was is read as the claim
    came back, before the program lets go of anything: a give-up holds none."""
    import os
    from PySide6.QtCore import QLockFile
    from core.gui import one_instance, settings
    from tests._fixtures import whole_program
    qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    made, claim = [], one_instance.claim

    def recording(*args, **kwargs):
        """The start's claim as it comes back: its case, and the claim the process holds at that moment."""
        claimed = claim(*args, **kwargs)
        made.append((claimed.case, one_instance.current()))
        return claimed

    monkeypatch.setattr(one_instance, "claim", recording)
    holder = QLockFile(os.path.join(os.path.dirname(os.path.abspath(settings.settings().fileName())), "PRISM.lock"))
    holder.setStaleLockTime(0)
    assert holder.tryLock(0), "the lock could not be held for the test"
    widgets = len(QApplication.topLevelWidgets())
    try:
        with pytest.raises(SystemExit) as ended:
            with whole_program():
                pass
    finally:
        holder.unlock()
    assert made == [("give_up", None)], f"the start's case and the claim held when it came back: {made}"
    assert (ended.value.code, len(QApplication.topLevelWidgets()), one_instance.current()) == (1, widgets, None), (
        "the start beside a holder that never answers built something, holds a claim or ended otherwise")
    assert capsys.readouterr().err.endswith("PRISM is already running but did not answer; this start ends.\n")


def test_a_second_start_says_in_one_line_what_it_did(tmp_path, monkeypatch):
    """A start that builds no window says what it did in one line on the error stream, the only sign a start from a
    console gives -- that PRISM was open and was asked to come to the front, or that it did not answer and this start
    ends -- and ends with the status 0 or 1. With no error stream, as a start with no console has none, the line is
    written to the window's log, after the launch's dated line; nobody reads that log as PRISM starts, so a start
    that gives up says so in a plain Windows message too, while one handed over shows none, the open window coming to
    the front for its sign. From a console no message is shown. Said where there is no stream at all, nothing is
    written and nothing is raised."""
    import io
    import sys
    from core.gui import __main__ as entry
    from core.gui import one_instance
    from tests._dialogs import native_boxes
    app = qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    for case, line, status in (("hand_over", "PRISM is already open: it was asked to come to the front.\n", 0),
                               ("give_up", "PRISM is already running but did not answer; this start ends.\n", 1)):
        monkeypatch.setattr(one_instance, "claim", lambda settings_path, case=case, **told: one_instance.Claim(case))
        stream = io.StringIO()
        monkeypatch.setattr(sys, "stderr", stream)
        with _names_kept(app):
            assert _main(entry) == status, case
        assert (stream.getvalue(), native_boxes()) == (line, []), (case, stream.getvalue())
        monkeypatch.setattr(sys, "stderr", None)
        with _names_kept(app):
            assert _main(entry) == status, case
        written = (tmp_path / "window-log.txt").read_text(encoding="utf-8").splitlines(keepends=True)
        launch = max(at for at, text in enumerate(written) if text.endswith(f" PRISM started ({sys.executable}).\n"))
        assert (written[launch + 1:], native_boxes()) == ([line], [line.rstrip("\n")] if status else []), (
            case, written)
        one_instance.say(case)


def test_a_prism_that_cannot_listen_turns_a_second_start_away_and_says_so(tmp_path, monkeypatch, caplog):
    """A PRISM that holds the lock but whose local server does not listen cannot hear a second start of itself, and
    a second start on its settings file is turned away while it is open, as its warning says, naming the server. The
    second start claims as a start in another process does."""
    import logging
    from PySide6.QtNetwork import QLocalServer
    from core.gui import one_instance
    from tests._fixtures import as_another_process
    qt_app()
    path = str(tmp_path / "prism.ini")
    monkeypatch.setattr(QLocalServer, "listen", lambda server, name: False)
    with caplog.at_level(logging.WARNING, logger="core.gui.one_instance"):
        first = one_instance.claim(path)
    try:
        said = [record.getMessage() for record in caplog.records if record.name == "core.gui.one_instance"]
        with as_another_process():
            refused = one_instance.claim(path, tries=1, pause_ms=0)
        assert (first.case, one_instance.current() is first, refused.case) == ("start", True, "give_up"), (
            f"the first start: {first.case}, the second: {refused.case}")
        assert len(said) == 1 and one_instance.server_name(path) in said[0] and (
            "so a second start of PRISM is turned away while this one is open") in said[0], f"the warnings: {said}"
    finally:
        first.release()


def test_the_open_prism_brings_its_window_to_the_front_when_a_second_start_knocks(tmp_path, monkeypatch,
                                                                                    brought_forward):
    """The whole program holds the lock beside its settings file and listens; a second start's knock on it brings
    the program's window to the front once its event loop runs, and not before. The second start claims as a start in
    another process does."""
    import os
    from core.gui import one_instance, settings
    from tests._fixtures import as_another_process, pump, whole_program
    app = qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    with whole_program() as (_app, window):
        with as_another_process():
            second = one_instance.claim(settings.settings().fileName(), tries=1, pause_ms=0)
        assert (second.case, brought_forward) == ("hand_over", [("allow_foreground", os.getpid())]), (
            "the second start was not handed over, the open PRISM let take the front first")
        pump(app, 0.2)
        assert brought_forward[1:] == [("come_to_front", window)], "the knock did not bring the window to the front"


def test_a_prism_whose_window_closed_while_a_run_goes_on_lets_the_next_start_open(tmp_path, monkeypatch):
    """A PRISM whose window is closed while a run still goes on, on the thread pool -- a run left to finish unseen --
    holds its lock and its listener while its event loop runs, until the window's close is accepted, and has let go
    of both by the time the loop ends, though the run goes on; letting go once more as the loop ends does nothing.
    The next start of PRISM on its settings file then takes the lock and opens a window of its own."""
    import threading
    from PySide6.QtCore import QRunnable, QThreadPool
    from core.gui import __main__ as entry
    from core.gui import app as gui_app
    from core.gui import one_instance, settings
    from tests._fixtures import whole_program
    qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    going, ended = threading.Event(), threading.Event()

    class Run(QRunnable):
        def run(self):
            going.wait(30)
            ended.set()

    with whole_program() as (_app, window):
        held, during = one_instance.current(), []

        class Loop:
            """The program's event loop, as far as its end goes: the window is closed while it runs, and it ends."""
            def exec(self):
                during.append(one_instance.current())
                window.close()
                return 0

        window.setAttribute(Qt.WA_DontShowOnScreen)
        monkeypatch.setattr(gui_app, "build_app", lambda **handed: (Loop(), window))
        QThreadPool.globalInstance().start(Run())
        try:
            assert _main(entry) == 0
            assert (during == [held], one_instance.current(), ended.is_set()) == (True, None, False), (
                "the claim was not held while the loop ran and let go as it ended, the run going on")
            again = one_instance.claim(settings.settings().fileName(), tries=1, pause_ms=0)
            try:
                assert again.case == "start", f"the next start was {again.case}"
            finally:
                again.release()
        finally:
            going.set()
            QThreadPool.globalInstance().waitForDone(30000)


def test_main_lets_go_of_the_claim_when_its_loop_ends_without_a_close(tmp_path, monkeypatch):
    """The program's event loop can end with the window never closed -- the application told to quit -- and the
    claim is then the entry point's to let go: it holds the lock and the listener while the loop runs and has let go
    of both as the loop returns, so that the next start of PRISM on its settings file opens a window of its own. The
    entry point claims before it builds the program, and hands the program its application and that claim: in a
    process that holds one, the claim it holds."""
    from core.gui import __main__ as entry
    from core.gui import app as gui_app
    from core.gui import one_instance, settings
    from tests._fixtures import whole_program
    app = qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    with whole_program() as (_app, window):
        held, during, handed = one_instance.current(), [], []
        assert held is not None, "the whole program holds no claim"

        class Loop:
            """The program's event loop, as far as its end goes: it ends at once, the window never closed."""
            def exec(self):
                during.append(one_instance.current())
                return 0

        window.setAttribute(Qt.WA_DontShowOnScreen)
        monkeypatch.setattr(gui_app, "build_app", lambda **told: handed.append(told) or (Loop(), window))
        try:
            assert _main(entry) == 0
            assert handed == [{"app": app, "claimed": held}], f"the entry point handed the program {handed}"
            assert (during == [held], window.isVisible(), one_instance.current()) == (True, True, None), (
                "the claim was not held while the loop ran, the window was closed, or the claim was not let go as "
                "the loop ended")
            again = one_instance.claim(settings.settings().fileName(), tries=1, pause_ms=0)
            try:
                assert again.case == "start", f"the next start was {again.case}"
            finally:
                again.release()
        finally:
            window.hide()


def test_closing_the_window_lets_go_of_the_claim_while_a_figure_window_keeps_prism_running(tmp_path, monkeypatch):
    """A window of its own that the window does not own -- here one with no parent, shown nowhere on the screen,
    which the close leaves open -- keeps the program's event loop running after the window has closed. The lock and
    the listener are let go as the window's close is accepted, not when the loop ends, so that the next start of
    PRISM on its settings file takes the lock and opens a window of its own beside the one left open. A close
    refused while a run is live -- the close's question asked, and "Keep running" its answer -- keeps both, and the
    window. The run that ended inside the whole program is put back as the program goes: no run is left to
    acknowledge, and no close waits for one."""
    from PySide6.QtWidgets import QWidget
    from core.gui import one_instance, settings
    from core.gui.panels.inference_tabs import InferPanel
    from tests._fixtures import asked, choose, whole_program
    qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    figure = QWidget()                                # a window of its own the window does not own, with no parent
    figure.setAttribute(Qt.WA_DontShowOnScreen)
    try:
        with whole_program() as (_app, window):
            held = one_instance.current()
            assert held is not None, "the whole program holds no claim"
            _shown_off_screen(window)
            figure.show()
            with running(window.panel(InferPanel)):
                choose(monkeypatch, words="Keep running")
                window.close()
                refused = (window.isVisible(), one_instance.current() is held, asked().title, controller().is_live())
            assert refused == (True, True, "Close PRISM?", True), (
                "a close refused while a run is live closed the window, let go of the claim, asked no question, or "
                "stopped the run")
            window.close()
            assert (window.isVisible(), figure.isVisible(), one_instance.current()) == (False, True, None), (
                "the claim was not let go as the window's close was accepted, a figure window still open")
            again = one_instance.claim(settings.settings().fileName(), tries=1, pause_ms=0)
            try:
                assert again.case == "start", f"the next start was {again.case}"
            finally:
                again.release()
        assert (controller().is_live(), controller().status.state, controller().status.closing) == (
            False, "idle", False), "the whole program left the run's end to acknowledge, or a close waiting for one"
    finally:
        figure.hide()
        figure.deleteLater()


def test_a_close_whose_settings_cannot_be_written_still_lets_go_of_the_claim(tmp_path, monkeypatch):
    """The window writes its settings as a close is accepted and lets go of the claim after them. A disk that cannot
    take the settings makes that write raise, and the claim is let go all the same: the window is closing, and a
    claim kept would turn the next start of PRISM away for as long as a figure window left open, or anything else,
    keeps the process alive. How the toolkit's binding reports the error is not asserted."""
    from core.gui import one_instance, settings
    from tests._fixtures import whole_program
    qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    with whole_program() as (_app, window):
        assert one_instance.current() is not None, "the whole program holds no claim"
        _shown_off_screen(window)

        def full_disk(_window):
            raise OSError("disk full")

        monkeypatch.setattr(MainWindow, "_save_state", full_disk)
        with contextlib.suppress(OSError):             # the binding reports the error itself, or hands it back here
            window.close()
        assert one_instance.current() is None, "a close whose settings could not be written kept the claim"
        again = one_instance.claim(settings.settings().fileName(), tries=1, pause_ms=0)
        try:
            assert again.case == "start", f"the next start was {again.case}"
        finally:
            again.release()


def test_bringing_the_window_forward_brings_the_question_open_over_it_first(monkeypatch):
    """The window brought to the front, as a second start's knock asks: out of the minimised state, a maximised one
    staying maximised; raised and activated; and its taskbar button flashed only when the system keeps the front for
    another window, through the one place that asks Windows for it. While a question is open over the window, it is
    the question that is raised and activated and whose hold of the front is read, so that the keyboard stays on what
    must be answered first. Every call that reaches the system is stood in for and noted: nothing is brought to the
    front here."""
    from PySide6.QtWidgets import QWidget
    from core.gui import main_window, this_computer
    from core.gui.widgets.ask import Ask
    qt_app()
    window = build_window()
    question, did = None, []

    def note(what):
        return lambda widget, *_rest: did.append((what, "question" if widget is question else
                                                  "window" if widget is window else type(widget).__name__))

    monkeypatch.setattr(QWidget, "raise_", note("raise"))
    monkeypatch.setattr(QWidget, "activateWindow", note("activate"))
    monkeypatch.setattr(this_computer, "flash", note("flash"))
    try:
        for asking in (False, True):
            if asking:
                question = Ask(window, "Error", "The cell file could not be read.", "OK", marker="err")
                question.setAttribute(Qt.WA_DontShowOnScreen)
                question.show()
            front = "question" if asking else "window"
            for holds in (False, True):
                monkeypatch.setattr(main_window, "_holds_the_front",
                                    lambda widget, holds=holds: note("front")(widget) or holds)
                window.setWindowState(Qt.WindowMaximized | Qt.WindowMinimized)
                del did[:]
                COME_TO_FRONT(window)
                wanted = [("raise", front), ("activate", front), ("front", front)] + (
                    [] if holds else [("flash", "window")])
                assert (did, window.windowState()) == (wanted, Qt.WindowMaximized), (
                    f"with {'a' if asking else 'no'} question open, the front {'held' if holds else 'refused'}: "
                    f"{did}, {window.windowState()}")
    finally:
        if question is not None:
            question.reject()
            question.deleteLater()


def test_off_windows_the_flash_is_the_toolkits_alert_on_a_real_screen_and_nothing_off_it(monkeypatch):
    """The taskbar's flash, as its module makes it. On Windows it is asked of Windows on the real platform alone, so
    here, off the screen, nothing is asked. Off Windows, on a real screen, it is the toolkit's alert, as it was before
    the flash went through that module: each system draws the eye to the window its own way (a dock's icon, a window
    marked urgent); off the screen there, and with no window, nothing. The other systems and their platforms are
    stood in for, and the alert is noted: nothing flashes here."""
    from PySide6.QtGui import QGuiApplication
    qt_app()
    window, alerted = object(), []                 # the window, as the alert is handed it
    monkeypatch.setattr(QApplication, "alert", lambda widget, *_rest: alerted.append(widget))
    assert (FLASH(window), alerted) == (False, []), "on Windows off the screen the flash asked something"
    for system, platform, flashes in (("linux", "xcb", True), ("linux", "wayland", True), ("darwin", "cocoa", True),
                                      ("linux", "offscreen", False), ("darwin", "minimal", False)):
        monkeypatch.setattr(this_computer, "sys", SimpleNamespace(platform=system))
        monkeypatch.setattr(QGuiApplication, "platformName", staticmethod(lambda named=platform: named))
        del alerted[:]
        assert (FLASH(window), FLASH(None), alerted) == (flashes, False, [window] if flashes else []), (
            system, platform)


def test_no_key_fires_while_a_question_with_no_window_is_open():
    """A question asked with no window under it -- the last-resort error's, before the window is built -- is modal to
    the whole program: while it is open, no key of the map moves the window, pressed at the window or at the
    question, whichever of the two is in front."""
    from core.gui.widgets.ask import Ask
    qt_app()
    window = build_window()
    said = []
    window.place_changed.connect(lambda part, page: said.append((part, page)))
    question = None
    try:
        _shown_off_screen(window)
        window.go_to("models")
        held = window.focusWidget()
        question = Ask(None, "Error", "Something went wrong that PRISM did not expect.", "OK", marker="err")
        question.setAttribute(Qt.WA_DontShowOnScreen)
        question.show()
        del said[:]
        try:
            for front, named in ((question, "the question"), (window, "the window")):
                with _in_front(front):
                    for sequence, _does in keys.BINDINGS:
                        for at in (window, question):
                            _press(at, sequence)
                    assert (window.current_place(), window.focusWidget(), _marked(window.shell.rail), said) == (
                        ("models", "list"), held, ["models"], []), f"a key moved the window, {named} in front"
        finally:
            question.reject()
    finally:
        window.hide()
        if question is not None:
            question.deleteLater()


def test_a_window_whose_home_cannot_be_built_opens_on_its_error_page(monkeypatch):
    """Home is built with the window, inside the guard every part is built in: when its construction raises, the
    window opens all the same, on Home's error page, with Home's row marked and no part built. The steps' states, a
    change of the store, a run's start and end and every move go on with no Home to read, and
    "Try again", the construction mended, builds Home in its place and shows it."""
    from core.gui import main_window
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.screens.shell import PartError
    qt_app()

    def refused(*_args, **_kwargs):
        raise _CannotBeBuilt("the records could not be read")

    monkeypatch.setattr(main_window, "HomeScreen", refused)
    window = build_window()
    rail = window.shell.rail
    try:
        _shown_off_screen(window, 1300, 820)
        page = window.part("home")
        assert isinstance(page, PartError) and window.shell.stack.currentWidget() is page, type(page).__name__
        assert (window.current_place(), _marked(rail), window.built_parts()) == (("home", None), ["home"], ())
        assert "Home could not be opened. The records could not be read." in _shown_words(page), _shown_words(page)
        window._store_changed()
        with running(window.panel(InferPanel)):
            window.go_to("help")
            window.go_to("home")
        window.go_to("home")
        assert window.shell.stack.currentWidget() is page, "Home was built again without being asked"
        monkeypatch.setattr(main_window, "HomeScreen", HomeScreen)
        _button(page, "Try again").click()
        home = window.part("home")
        assert isinstance(home, HomeScreen) and window.shell.stack.currentWidget() is home, "Try again built no Home"
        assert (window.built_parts(), _marked(rail)) == (("home", "inference", "help"), ["home"]), (
            "Home built again is not counted among the parts built, or its row is not marked")
    finally:
        window.hide()


def test_the_last_resort_error_goes_through_the_shared_question(monkeypatch):
    """An error nothing else caught reaches the hook of last resort, which tells it through the shared question, as
    an error: its one sentence the error's message, written as a sentence as a part's error page writes it, and
    never the error's kind; one answer, "OK"; the kind and the trace behind "Show the full error". The question
    stands over the window once there is one, and with no window under it before, the window read when the error
    comes, not when the hook is installed. An error with no message of its
    own says that something went wrong. Each error is still written where it was before, and one raised while the
    question is open is written there and asks nothing more."""
    import sys
    from core.gui import app as gui_app
    from tests._fixtures import all_asked, choose
    qt_app()
    window = build_window()
    written, parents, real_ask = [], [], gui_app.ask
    monkeypatch.setattr(gui_app, "ask", lambda parent, *words, **more: parents.append(parent) or real_ask(
        parent, *words, **more))
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)       # the hook installed here is put back at the end
    monkeypatch.setattr(sys, "__excepthook__", lambda kind, error, trace: written.append(f"{kind.__name__}: {error}"))

    def unhandled(error):
        try:
            raise error
        except Exception as raised:                                 # noqa: BLE001 -- handed to the hook, as uncaught
            sys.excepthook(type(raised), raised, raised.__traceback__)

    held = {}
    gui_app._install_excepthook(lambda: held.get("window"))     # installed before there is a window, as at start
    for parent in (None, window):
        held["window"] = parent
        unhandled(ValueError("sbi_posterior.sample() failed"))
        told = all_asked()[-1]
        assert (told.kind, told.marker, told.title, told.sentence, told.answers) == (
            "error", "err", "Error", "sbi_posterior.sample() failed.", ("OK",)), f"{told.title}: {told.sentence}"
        assert told.detail.startswith("Traceback") and told.detail.rstrip().endswith(
            "ValueError: sbi_posterior.sample() failed"), "the detail is not the kind and the trace"
        assert parents[-1] is parent, "the question does not stand over the window"
    unhandled(ValueError("the cell file could not be read"))
    unhandled(ValueError())
    unhandled(KeyError("model"))
    assert [told.sentence for told in all_asked()[-3:]] == [
        "The cell file could not be read.", "Something went wrong that PRISM did not expect.",
        "Something went wrong that PRISM did not expect: 'model'."]
    asked_before, raised_again = len(all_asked()), []

    def raise_again():                                              # once: while the first question is open
        if not raised_again:
            raised_again.append(True)
            unhandled(RuntimeError("a second error"))

    choose(monkeypatch, during=raise_again)
    unhandled(ValueError("the first error"))
    assert [told.sentence for told in all_asked()[asked_before:]] == ["The first error."], "a second question opened"
    assert written == ["ValueError: sbi_posterior.sample() failed", "ValueError: sbi_posterior.sample() failed",
                       "ValueError: the cell file could not be read", "ValueError: ", "KeyError: 'model'",
                       "RuntimeError: a second error", "ValueError: the first error"], (
        "the errors were not written to the console as before")


def test_the_programs_last_resort_question_stands_over_its_window(tmp_path, monkeypatch):
    """The whole program installs its hook of last resort before its window is built, and the question an error
    nothing else caught then asks stands over the window."""
    import sys
    from core.gui import app as gui_app
    from tests._fixtures import whole_program
    qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    monkeypatch.setattr(sys, "__excepthook__", lambda *_args: None)
    parents, real_ask = [], gui_app.ask
    monkeypatch.setattr(gui_app, "ask", lambda parent, *words, **more: parents.append(parent) or real_ask(
        parent, *words, **more))
    with whole_program() as (_app, window):
        sys.excepthook(ValueError, ValueError("the cell file could not be read"), None)
        assert parents == [window], "the last-resort question does not stand over the program's window"


def test_the_last_resort_question_cuts_a_message_its_screen_cannot_hold(monkeypatch):
    """A message too long for the last-resort question to stand whole on its screen -- here a network's saved
    settings read into a network of another shape, which names every setting it misses -- is cut after its last
    word that leaves the question whole, its frame and its answer in sight, and an ellipsis stands for the rest,
    which the full error holds. On a screen 768 high, less a taskbar, the question then stands whole at the ordinary
    text size; a message the question holds whole is not cut. A message with no space to cut at -- paths, one to a
    line -- is cut inside its one word, after its last letter that leaves the question whole."""
    import sys
    import torch
    from core.gui import app as gui_app
    from core.gui.widgets.ask import Ask
    from tests._fixtures import all_asked
    qt_app()
    try:
        torch.nn.Sequential(*[torch.nn.Linear(4, 4) for _ in range(60)]).load_state_dict(
            torch.nn.Sequential(*[torch.nn.Linear(4, 4) for _ in range(2)]).state_dict())
    except RuntimeError as raised:
        error = raised
    whole = gui_app.as_sentence(str(error))

    def height(sentence):
        question = Ask(None, "Error", sentence, "OK", marker="err", detail=whole)
        try:
            return question.sizeHint().height()
        finally:
            question.deleteLater()

    paths = "\n".join(f"cells/cell_{number:03}.txt" for number in range(300))    # one to a line, and no space
    screen = QApplication.primaryScreen().availableGeometry().height() - gui_app.FRAME
    for room in (768 - 48 - gui_app.FRAME, 600 - gui_app.FRAME):        # rooms of their own, not the run's screen
        shown = gui_app._fitted(whole, room)
        kept = shown[:-1]
        assert (shown[-1:], whole.startswith(kept + " ")) == ("\u2026", True), f"not cut at a word: {shown[-40:]}"
        more = whole[:whole.index(" ", len(kept) + 1)] + "\u2026"         # a word more
        assert height(shown) <= room < min(height(more), height(whole)), (
            f"in {room} px the question is {height(shown)} px, and {height(more)} px with a word more")
        cut = gui_app._fitted(paths, room)
        more = paths[:len(cut)] + "\u2026"                                # a letter more
        assert (cut[-1:], paths.startswith(cut[:-1]), len(cut) > 1) == ("\u2026", True, True), (
            f"a message with no space was not cut inside its word: {ascii(cut[-40:])}")
        assert height(cut) <= room < height(more), (
            f"in {room} px the question is {height(cut)} px, and {height(more)} px with a letter more")
    short = "The cell file could not be read."
    assert gui_app._fitted(short, screen) == short, "a message the question holds whole was cut"
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)       # the hook installed here is put back at the end
    monkeypatch.setattr(sys, "__excepthook__", lambda *_args: None)
    gui_app._install_excepthook(lambda: None)
    sys.excepthook(type(error), error, error.__traceback__)
    told = all_asked()[-1]
    assert (told.sentence == gui_app._fitted(whole, screen), told.detail.rstrip().endswith(str(error).rstrip())) == (
        True, True), "the question did not cut the message to its screen, or the full error does not hold it whole"


def test_the_class_fonts_are_set_once_at_start(tmp_path, monkeypatch):
    """The fonts of the classes the toolkit keeps a font of their own for are set once as PRISM starts: by the first
    apply of the appearance, after its style sheet, which empties them as the style set before it does. Then they
    are the lettering face at the text size, with the digits of equal width in lists and tables and nowhere else."""
    from PySide6.QtGui import QFont
    from core.gui import design, fonts
    from tests._fixtures import whole_program
    qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    monkeypatch.setattr(design, "system_text_scale", lambda: 1.0)
    sheet_was_set, real = [], fonts.apply_class_fonts

    def watched(app=None):
        sheet_was_set.append(bool(QApplication.instance().styleSheet()))
        return real(app)

    monkeypatch.setattr(fonts, "apply_class_fonts", watched)
    with whole_program():
        assert sheet_was_set == [True], f"the class fonts were set {len(sheet_was_set)} times: {sheet_was_set}"
        tabular = QFont.Tag.fromString("tnum")
        found = {name: (QApplication.font(name).family(), QApplication.font(name).pixelSize(),
                        QApplication.font(name).isFeatureSet(tabular)) for name in ("QAbstractItemView", "QMenu")}
        assert found == {"QAbstractItemView": ("Inter", 14, True), "QMenu": ("Inter", 14, False)}, found


# ── the launcher and the start with no console ─────────────────────────────────────────────────────────────────────
@contextlib.contextmanager
def _names_kept(app):
    """The application's names as the block found them, put back as it ends: the entry point gives the application it
    starts PRISM's names."""
    names = (app.organizationName(), app.applicationName())
    try:
        yield
    finally:
        app.setOrganizationName(names[0])
        app.setApplicationName(names[1])


def _windows_message_names(text: str) -> list:
    """The function each name of the call that shows a plain Windows message stands in, in the order ``text``, a
    module's source, holds them (None outside any function): ``MessageBoxW`` or another of that call's spellings, as an
    attribute, as a string handed to a lookup by name, as a name imported, under its own name or another, or as a name
    called. A comment that names the call is no call, and is passed over."""
    import ast
    import re
    named = re.compile(r"MessageBox[A-Za-z]*")

    class Shown(ast.NodeVisitor):
        """The function each name of the call stands in, in the order the module holds them."""

        def __init__(self):
            self.within, self.found = [], []

        def seen(self):
            self.found.append(self.within[-1] if self.within else None)

        def visit_FunctionDef(self, node):
            self.within.append(node.name)
            self.generic_visit(node)
            self.within.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Attribute(self, node):
            if named.fullmatch(node.attr):
                self.seen()
            self.generic_visit(node)

        def visit_Constant(self, node):
            if isinstance(node.value, str) and named.fullmatch(node.value):
                self.seen()

        def visit_alias(self, node):
            if any(named.fullmatch(name) for name in (node.name, node.asname) if name):
                self.seen()

        def visit_Name(self, node):
            if named.fullmatch(node.id):
                self.seen()

    shown = Shown()
    shown.visit(ast.parse(text))
    return shown.found


@functools.cache
def _windows_messages_in_the_code() -> dict:
    """Every file of the program's code that shows a plain Windows message or names the call that shows one in its
    code, each with the function every such name stands in (``_windows_message_names``): the files under the code's
    roots and the top-level code files, each read once a process."""
    import re
    from pathlib import Path
    from tests._fixtures import CODE_FILES, CODE_ROOTS
    repo = Path(__file__).resolve().parents[1]
    files = [path for root in CODE_ROOTS for path in sorted((repo / root).rglob("*.py"))]
    files += [repo / name for name in CODE_FILES]
    found = {}
    for path in files:
        text = path.read_text(encoding="utf-8")
        if not re.search(r"(?<![A-Za-z0-9_])MessageBox", text):
            continue
        names = _windows_message_names(text)
        if names:
            found[path.relative_to(repo).as_posix()] = names
    return found


# A module that names the call that shows a plain Windows message in each way the scan of the program's code looks for,
# and in two ways that are no call; tried in the test beside it.
_NAMES_THE_CALL = ("import ctypes\n"
                   "from win32api import MessageBox\n"
                   "from win32api import MessageBoxW as shown\n"
                   "\n"
                   "\n"
                   "def by_attribute():\n"
                   "    ctypes.windll.user32.MessageBoxW(None, 'a', 'b', 0)\n"
                   "\n"
                   "\n"
                   "def by_lookup():\n"
                   "    return getattr(ctypes.windll.user32, 'MessageBoxA')\n"
                   "\n"
                   "\n"
                   "def by_name():\n"
                   "    MessageBox(None, 'a', 'b', 0)\n"
                   "    # a comment that names MessageBoxW is no call\n"
                   "\n"
                   "\n"
                   "def by_the_toolkit():\n"
                   "    QMessageBox.warning(None, 'a', 'b')\n")


def test_the_windows_message_scan_sees_each_way_the_call_is_named():
    """The scan that holds the plain Windows message to the entry point's one function sees the call however a module
    names it: as an attribute, as a string handed to a lookup by name, as a name imported, under its own name or under
    another, and as a name called; each by the function it stands in, None outside any function. A comment that names
    the call, and the toolkit's own message box, are no call."""
    found = _windows_message_names(_NAMES_THE_CALL)
    assert found == [None, None, "by_attribute", "by_lookup", "by_name"], (
        f"the scan of the Windows message missed a way the call is named, or saw one that is no call: {found}")


def _main(entry):
    """The entry point's ``main()``, run once its plain Windows message is seen to be the suites' stand-in -- a real one
    would wait for a person's OK -- and to be shown by that one function alone in the whole of the program's code, read
    off the syntax tree of every file of it, so that a message shown by a function of another name, in this module or
    in any other, is never reached; and once the entry module is seen to hold nothing of the window's module, which
    ``main`` imports inside itself after its claim: a ``build_app`` of the module's own would build the whole program
    for real here, the test's stand-in passed by."""
    from tests._dialogs import native_box
    assert entry._native_box is native_box, "the entry point's Windows message is not stood in for: it would wait"
    found = _windows_messages_in_the_code()
    assert found == {"core/gui/__main__.py": ["_native_box"]}, (
        "a plain Windows message is shown, or its call named, somewhere in the program's code but the entry point's "
        f"_native_box: {found}")
    assert "build_app" not in vars(entry), "the entry module imports the window's module before it claims"
    return entry.main()


def _launch_line(text: str) -> bool:
    """Whether ``text`` is the dated line a launch opens the window's log with, naming this interpreter."""
    import re
    match = re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d PRISM started \((.*)\)\.\n?", text)
    return match is not None and match.group(1) == sys.executable


def test_the_window_starts_and_logs_with_no_console_streams(tmp_path, monkeypatch):
    """Started with no console, as the launcher starts it, PRISM has no standard streams, and the window writes to
    them all the same: a library's warning between runs, a record another thread logs during a run, an error nothing
    else caught. Bound to the window's log, each of those is written there, after the launch's dated line naming the
    interpreter, and nothing is raised; a run's own lines, what it prints among them, go to the run's dated file and
    never to the log, and the other thread's record goes to the log and never to the run's file. Put back, the
    streams, the fault handler and the toolkit's message handler are as they were found."""
    import logging
    import threading
    from core.gui import __main__ as entry
    from core.gui.panels.inference_tabs import InferPanel
    from tests._fixtures import all_asked, process_state, whole_program
    app = qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    log = tmp_path / "window-log.txt"
    found = process_state(app)
    entry.bind_streams(log)
    try:
        bound = process_state(app)
        with whole_program() as (_app, window):
            logging.getLogger("sbi.inference").warning("Only 0.5% proposal samples are accepted.")
            text, stand_in = RunText(controller()), StandIn()
            with running(window.panel(InferPanel), stand_in):
                stand_in.say("the run prints this line", "print")
                turn_until(app, lambda: "the run prints this line" in text.texts())
                other = threading.Thread(target=lambda: logging.getLogger("core.gui.main_window").warning(
                    "A part of the window could not be opened."))
                other.start()
                other.join()
            run = controller().status.run
            try:
                raise ValueError("the cell file could not be read")
            except ValueError as raised:
                sys.excepthook(type(raised), raised, raised.__traceback__)
            told = all_asked()[-1]
    finally:
        entry.unbind_streams()
    after = process_state(app)
    keys = ("standard streams", "fault handler", "Qt message handler")
    assert {"standard streams", "Qt message handler"} <= {key for key in keys if bound[key] != found[key]}, (
        "the streams or the toolkit's messages were not bound")
    assert [key for key in keys if after[key] != found[key]] == [], "the streams were not put back as found"
    written = log.read_text(encoding="utf-8")
    ran = (tmp_path / "runs" / f"{run}.txt").read_text(encoding="utf-8")
    assert _launch_line(written.splitlines(keepends=True)[0]), written[:200]
    assert ("library: sbi.inference: Only 0.5% proposal samples are accepted.\n" in written,
            "warning: A part of the window could not be opened.\n" in written,
            "Traceback (most recent call last):" in written,
            "ValueError: the cell file could not be read\n" in written,
            "the run prints this line" in written) == (True, True, True, True, False), written
    assert ("the run prints this line" in ran, "A part of the window could not be opened." in ran) == (True, False), ran
    assert told.beneath == "The full error is in the window's log file.", told


def test_the_window_log_sits_beside_the_settings_file_or_in_the_temporary_folder(tmp_path, monkeypatch):
    """The window's log is ``window-log.txt`` in the folder of the settings file, here the test's own, made with that
    folder when neither is there yet, as on a computer where PRISM never ran. Where that folder cannot be made -- a
    file stands where it would be -- or the log cannot be opened there -- a folder stands in its place -- the log is
    in the system's temporary folder, which is not written until the log is opened."""
    import tempfile
    from core.gui import __main__ as entry
    from core.gui import settings
    beside = tmp_path / "window-log.txt"
    assert (entry.window_log_path(), beside.is_file()) == (beside, True)
    fresh = tmp_path / "never" / "ran"
    monkeypatch.setattr(settings, "_override_path", str(fresh / "prism.ini"))
    assert (entry.window_log_path(), (fresh / "window-log.txt").is_file()) == (fresh / "window-log.txt", True)
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    (tmp_path / "a-file").write_text("", encoding="utf-8")
    (tmp_path / "taken" / "window-log.txt").mkdir(parents=True)
    for settings_file in (tmp_path / "a-file" / "prism.ini", tmp_path / "taken" / "prism.ini"):
        monkeypatch.setattr(settings, "_override_path", str(settings_file))
        assert entry.window_log_path() == temporary / "window-log.txt", settings_file
    assert list(temporary.iterdir()) == [], "the temporary folder was written before the log was opened"


def test_streams_are_bound_only_with_no_console_or_when_prism_runs_detached(tmp_path, monkeypatch):
    """The entry point binds the standard streams to the window's log when the process has no output stream or no
    error stream, as under ``pythonw``, and when ``PRISM_DETACHED`` says it was started detached from its terminal, as
    ``run.sh`` starts it; started from a console, it leaves them as they are. Bound or not, the start goes on: here it
    is handed over to an open PRISM and ends with the status 0. A log that cannot be opened -- a folder stands where
    it would be -- holds no start back either: the start goes on with the streams as they are, and says nothing of
    a failure; one that then gives up, its line reaching no stream and no log, says so in a plain Windows message
    and ends with the status 1."""
    from core.gui import __main__ as entry
    from core.gui import one_instance
    from tests._dialogs import native_boxes
    app = qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    bound, binds = [], entry.bind_streams
    monkeypatch.setattr(entry, "bind_streams", bound.append)
    monkeypatch.setattr(one_instance, "claim", lambda settings_path, **told: one_instance.Claim("hand_over"))
    out, err = sys.stdout, sys.stderr
    got = []
    for streams, detached in (((None, err), ""), ((out, None), ""), ((out, err), "1"), ((out, err), "")):
        monkeypatch.setattr(sys, "stdout", streams[0])
        monkeypatch.setattr(sys, "stderr", streams[1])
        monkeypatch.setenv("PRISM_DETACHED", detached)
        del bound[:]
        with _names_kept(app):
            got.append((_main(entry), list(bound)))
    log = tmp_path / "window-log.txt"
    assert got == [(0, [log]), (0, [log]), (0, [log]), (0, [])], got
    taken = tmp_path / "taken"
    taken.mkdir()
    monkeypatch.setattr(entry, "bind_streams", binds)
    monkeypatch.setattr(entry, "window_log_path", lambda: taken)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setenv("PRISM_DETACHED", "")
    with _names_kept(app):
        status = _main(entry)
    assert (status, native_boxes(), sys.stdout, sys.stderr) == (0, [], None, None), (
        "a window's log that cannot be opened held the start back")
    monkeypatch.setattr(one_instance, "claim", lambda settings_path, **told: one_instance.Claim("give_up"))
    with _names_kept(app):
        status = _main(entry)
    assert (status, native_boxes(), sys.stdout, sys.stderr) == (1, [one_instance.SAID["give_up"]], None, None), (
        "a start that gave up with no log and no stream to say so in said nothing")


def test_qts_own_messages_and_a_crash_of_the_interpreter_go_to_the_window_log(tmp_path):
    """With no console the toolkit's own messages and a crash of the interpreter itself would leave no trace, so the
    binding writes both to the window's log. The toolkit's messages, with their kind, through a message handler that
    is put back as the streams are, after which they go where they went before. A crash, as the fault handler dumps
    it: here in a process of its own, which binds, puts back, binds again and crashes, the fault handler taken by the
    binding only while nothing held it and let go with it. In this process the suites' runner holds the fault handler,
    and keeps it."""
    import os
    import subprocess
    from pathlib import Path
    from PySide6.QtCore import qInstallMessageHandler, qWarning
    from core.gui import __main__ as entry
    from tests._fixtures import process_state
    app = qt_app()
    log, heard = tmp_path / "window-log.txt", []
    previous = qInstallMessageHandler(lambda kind, context, text: heard.append(text))     # where they went before
    try:
        found = process_state(app)
        entry.bind_streams(log)
        try:
            during = process_state(app)
            qWarning("the toolkit could not load a font")
        finally:
            entry.unbind_streams()
        qWarning("the toolkit says this after the streams were put back")
        after = process_state(app)
    finally:
        qInstallMessageHandler(previous)
    written = log.read_text(encoding="utf-8")
    assert ("Qt warning: the toolkit could not load a font\n" in written, "put back" in written,
            "the toolkit could not load a font" in heard,
            "the toolkit says this after the streams were put back" in heard) == (True, False, False, True), (
        written, heard)
    keys = ("standard streams", "fault handler", "Qt message handler")
    assert (during["Qt message handler"] is not None, during["fault handler"],
            [key for key in keys if after[key] != found[key]]) == (True, True, []), (
        "the toolkit's handler was not installed and put back, or the fault handler was lost")
    crash = tmp_path / "crash" / "window-log.txt"
    crash.parent.mkdir()
    code = ("import faulthandler, sys\n"
            "sys.path.insert(0, sys.argv[2])\n"
            "from core.gui import __main__ as entry\n"
            "assert not faulthandler.is_enabled(), 'the fault handler was held before the binding'\n"
            "entry.bind_streams(sys.argv[1])\n"
            "assert faulthandler.is_enabled(), 'the binding did not take the fault handler'\n"
            "entry.unbind_streams()\n"
            "assert not faulthandler.is_enabled(), 'the fault handler was kept after the streams were put back'\n"
            "entry.bind_streams(sys.argv[1])\n"
            "print('bound, and about to crash')\n"
            "faulthandler._sigsegv()\n")
    repo = str(Path(__file__).resolve().parents[1])
    env = {name: value for name, value in os.environ.items() if name.upper() != "PYTHONFAULTHANDLER"}
    child = subprocess.run([sys.executable, "-c", code, str(crash), repo], cwd=repo, env=env, capture_output=True,
                           text=True, timeout=120)
    dumped = crash.read_text(encoding="utf-8")
    assert (child.returncode not in (0, 1), child.stdout, child.stderr) == (True, "", ""), (child.returncode,
                                                                                            child.stdout, child.stderr)
    assert (_launch_line(dumped.splitlines(keepends=True)[0]), "bound, and about to crash\n" in dumped,
            "Fatal Python error: Segmentation fault" in dumped, 'File "<string>", line 11' in dumped) == (
        True, True, True, True), dumped


def test_putting_the_streams_back_leaves_the_log_open_while_a_run_stands_in_front_of_it(tmp_path):
    """A run started while the streams are bound to the window's log stands streams of its own in front of them, and
    hands back what it found, the log, when it ends. Put back while such a stream still stands in front -- Windows'
    end of a session can end the event loop under a live run -- the stream it holds is left as it is, the other is put
    back, and the log is kept open, so that what the run writes as it ends is still written there."""
    import io
    from core.gui import __main__ as entry
    log = tmp_path / "window-log.txt"
    out, err = sys.stdout, sys.stderr
    entry.bind_streams(log)
    bound, in_front = entry.bound_log(), io.StringIO()
    try:
        sys.stdout = in_front
        entry.unbind_streams()
        kept = (sys.stdout is in_front, sys.stderr is err, bound.closed)
        if not bound.closed:
            bound.write("the run's end, written once the streams were put back\n")
    finally:
        sys.stdout, sys.stderr = out, err
        bound.close()
    assert kept == (True, True, False), "the streams were put back over the run's, or the log was closed under it"
    assert "the run's end, written once the streams were put back\n" in log.read_text(encoding="utf-8")


def test_a_failure_before_the_window_is_shown_is_a_plain_windows_message_naming_the_log(tmp_path, monkeypatch, capsys):
    """A start of PRISM that fails before its window is shown -- as its window is built, or before its application
    exists -- writes the failure with its trace to the window's log, once, and says so in a plain Windows message
    naming that file, not in a window of the toolkit's, which may be what failed; it lets go of the claim it made and
    ends with the status 1. Started with no console the trace is in the log the streams are bound to; from a console,
    in the log beside the settings file, and on the console too. The program's own start raises a window it cannot
    build as it came, for the entry point to say: here the real start, its window's parts failing, with what it set
    on the process put back as every test of the whole program puts it back. The message is shown by one function
    alone, which no test calls: the suites stand in for it."""
    import matplotlib
    from core.gui import __main__ as entry
    from core.gui import app as gui_app
    from core.gui import one_instance, settings
    from tests._dialogs import native_boxes
    from tests._fixtures import whole_program
    app = qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    log = tmp_path / "window-log.txt"
    said = f"PRISM could not start. The details are in {log}."
    begins, real, started = "Traceback (most recent call last):", gui_app.build_app, []

    def broken(**handed):
        raise RuntimeError("the window could not be built")

    def refused(backend):
        raise ImportError("the figure library has no backend here")

    monkeypatch.setattr(gui_app, "build_app", broken)
    out, err = sys.stdout, sys.stderr
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    with _names_kept(app):
        status = _main(entry)
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    written = log.read_text(encoding="utf-8")
    assert (status, native_boxes(), one_instance.current(), (tmp_path / "PRISM.lock").exists()) == (
        1, [said], None, False), "the start that failed said it otherwise, or kept its claim"
    assert ("PRISM could not start.\n" + begins in written, written.count(begins),
            "RuntimeError: the window could not be built\n" in written) == (True, 1, True), written
    again = one_instance.claim(settings.settings().fileName(), tries=1, pause_ms=0)
    try:
        assert again.case == "start", f"the next start was {again.case}"
    finally:
        again.release()

    def no_window(**told):
        raise RuntimeError("the window's parts could not be built")

    def through_main(argv=None, **handed):
        """The whole program's start as the entry point makes it: the build the entry point asks for is the real
        program's."""
        if handed:
            return real(argv, **handed)
        started.append(_main(entry))
        return app, None

    monkeypatch.setattr(gui_app, "build_app", through_main)
    monkeypatch.setattr(gui_app, "MainWindow", no_window)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    with whole_program() as built:
        pass
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    more = log.read_text(encoding="utf-8")[len(written):]
    assert (started, built, native_boxes(), one_instance.current()) == ([1], (app, None), [said], None), (
        "the real start whose window could not be built said it otherwise, or kept its claim")
    assert (more.count(begins), "RuntimeError: the window's parts could not be built\n" in more) == (1, True), more
    written = log.read_text(encoding="utf-8")
    capsys.readouterr()
    monkeypatch.setattr(matplotlib, "use", refused)
    with _names_kept(app):
        status = _main(entry)
    console = capsys.readouterr().err
    assert (status, native_boxes(), one_instance.current()) == (1, [said], None), "the failure before the application"
    assert ("ImportError: the figure library has no backend here" in log.read_text(encoding="utf-8")[len(written):],
            "ImportError: the figure library has no backend here" in console) == (True, True), console


def test_the_claim_is_made_before_the_heavy_imports_and_once_per_process(tmp_path, monkeypatch, brought_forward):
    """A second start of PRISM only knocks on the open one, so it must not first pay for the window's imports, which
    load torch and the engine for seconds. The entry module sets ``KMP_DUPLICATE_LIB_OK`` as its first
    statement and imports nothing but ``os`` and ``sys`` (read off its syntax tree, and in a fresh interpreter, where
    importing it loads neither torch, the figure library, the toolkit nor the window); its ``main`` claims before it
    imports the window's module, and imports nothing heavy before the claim (read off the syntax tree, and run in that
    fresh interpreter, its plain Windows message stood in for before anything else and its claim a hand-over: up to
    the claim it loads neither torch, the configuration nor the window); run as a module it hands over to itself
    imported under its own name. A process claims once: a second claim is handed back the claim it holds, trying
    nothing, where it would otherwise knock on its own server and hand over to itself; let go, the next claim is a
    new one; one made as another process's start that takes the lock, when the process holds none, is the process's
    own once that start is over. The program handed a claim claims no more, and its window answers that claim's
    knock."""
    import ast
    import os
    import subprocess
    from pathlib import Path
    from core.gui import __main__ as entry
    from core.gui import app as gui_app
    from core.gui import one_instance, settings
    from tests._fixtures import as_another_process, whole_program
    app = qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    light = {"faulthandler", "time", "tempfile", "traceback", "pathlib", "ctypes", "matplotlib", "PySide6.QtCore",
             "PySide6.QtWidgets", "core.gui.app_icon", "core.gui.one_instance", "core.gui.settings"}

    def imported(node):
        """The modules an import names, a module of ``core.gui`` named for each name it imports from there."""
        if isinstance(node, ast.Import):
            return [alias.name for alias in node.names]
        if node.module == "core.gui":
            return [f"core.gui.{alias.name}" for alias in node.names]
        return [node.module]

    tree = ast.parse(Path(entry.__file__).read_text(encoding="utf-8"))
    body = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
    leading = [node for node in body[:2] if isinstance(node, (ast.Import, ast.ImportFrom))]
    guard = body[-1]
    opening = "os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')"
    assert (sorted(name for node in leading for name in imported(node)), ast.unparse(body[len(leading)])) == (
        ["os", "sys"], opening), "the entry module does not import os and sys alone and then set the variable first"
    assert ast.unparse(guard) == ("if __name__ == '__main__':\n    from core.gui.__main__ import main as _main\n"
                                  "    raise SystemExit(_main())"), ast.unparse(guard)
    at_module = [node for node in body[:-1] if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert at_module == leading, "the entry module imports more than os and sys at its module level"
    functions = {node.name: node for node in body if isinstance(node, ast.FunctionDef)}
    heavy = sorted({(name, module) for name, function in functions.items() for node in ast.walk(function)
                    if isinstance(node, (ast.Import, ast.ImportFrom)) for module in imported(node)
                    if module not in light and (name, module) != ("main", "core.gui.app")})
    assert heavy == [], f"the entry module imports what a start before its claim must not pay for: {heavy}"
    main = functions["main"]
    claim_line = min(node.lineno for node in ast.walk(main)
                     if isinstance(node, ast.Call) and ast.unparse(node.func) == "one_instance.claim")
    window_line = min(node.lineno for node in ast.walk(main) if isinstance(node, (ast.Import, ast.ImportFrom))
                      and "core.gui.app" in imported(node))
    returns = [node.lineno for node in ast.walk(main) if isinstance(node, ast.Return) and node.lineno < window_line]
    assert (claim_line < window_line, bool(returns) and all(claim_line < line for line in returns)) == (True, True), (
        "the entry point imports the window before it claims, or a start handed over returns before its claim")
    code = ("import sys\nsys.path.insert(0, sys.argv[1])\nimport core.gui.__main__ as entry\n"
            "entry._native_box = lambda text: print('a plain Windows message:', text)\n"
            "print(sorted(name for name in ('torch', 'matplotlib', 'PySide6', 'core.gui.app')"
            " if name in sys.modules))\n"
            "from core.gui import one_instance, settings\n"
            "settings.use_ini_file(sys.argv[2])\n"
            "one_instance.claim = lambda settings_path, **told: one_instance.Claim('hand_over')\n"
            "print(entry.main())\n"
            "print(sorted(name for name in ('torch', 'core.config', 'core.gui.app') if name in sys.modules))\n")
    repo = str(Path(__file__).resolve().parents[1])
    env = {name: value for name, value in os.environ.items() if name.upper() != "PRISM_DETACHED"}
    env["QT_QPA_PLATFORM"] = "offscreen"
    fresh = subprocess.run([sys.executable, "-c", code, repo, str(tmp_path / "fresh" / "prism.ini")], cwd=repo,
                           env=env, capture_output=True, text=True, timeout=120)
    assert (fresh.returncode, fresh.stdout.splitlines()) == (0, ["[]", "0", "[]"]), (fresh.stdout, fresh.stderr)

    path = settings.settings().fileName()
    first = one_instance.claim(path)
    try:
        second = one_instance.claim(path, tries=1, pause_ms=0)
        assert (first.case, second is first, one_instance.current() is first, brought_forward) == (
            "start", True, True, []), "a second claim in the process was not handed the claim it holds"
    finally:
        first.release()
    third = one_instance.claim(path, tries=1, pause_ms=0)
    try:
        assert (third.case, third is not first, one_instance.current() is third) == ("start", True, True)
    finally:
        third.release()
    with as_another_process():
        inside = one_instance.claim(path, tries=1, pause_ms=0)
    try:
        assert (inside.case, one_instance.current() is inside) == ("start", True), (
            "a claim that took the lock as another process's start is not the process's own once that start is over")
    finally:
        inside.release()

    held, claims, claim, real = one_instance.claim(path), [], one_instance.claim, gui_app.build_app
    monkeypatch.setattr(gui_app, "build_app", lambda argv=None: real(argv, app=qt_app(), claimed=held))
    monkeypatch.setattr(one_instance, "claim", lambda *args, **kwargs: claims.append(args) or claim(*args, **kwargs))
    with whole_program() as (_app, window):
        assert (window is not None, claims, one_instance.current() is held) == (True, [], True), (
            "the program handed a claim built no window, claimed again, or holds another claim")
        with as_another_process():
            second = claim(path, tries=1, pause_ms=0)
        turn_until(app, lambda: brought_forward[-1:] == [("come_to_front", window)])
        assert (second.case, brought_forward[-1:]) == ("hand_over", [("come_to_front", window)]), (
            "the window does not answer the knock on the claim it was handed")


def test_main_hands_over_to_an_open_prism_and_builds_nothing(tmp_path, monkeypatch, brought_forward):
    """The entry point started beside an open PRISM -- one that holds the lock beside the same settings file and
    listens -- is handed over and ends with the status 0, having built nothing: no widget is made, the program is
    not built, no event loop runs, and nothing of the process is as it set it once it has ended; the open PRISM's
    process is let take the front first, and hears the knock when its loop runs."""
    import os
    from core.gui import __main__ as entry
    from core.gui import app as gui_app
    from core.gui import one_instance, settings
    from tests._fixtures import as_another_process, process_state
    app = qt_app()
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    built, ran, heard = [], [], []
    monkeypatch.setattr(gui_app, "build_app", lambda **handed: built.append(handed))
    monkeypatch.setattr(QApplication, "exec", lambda application: ran.append("a loop") or 0)
    held = one_instance.claim(settings.settings().fileName())            # the open PRISM
    held.knocked.connect(lambda: heard.append(True))
    try:
        found = process_state(app)                   # the collector run first: what an earlier test dropped is gone
        widgets = found["top-level widgets"]
        with _names_kept(app), as_another_process():
            status = _main(entry)
        left = sorted(key for key, value in process_state(app).items() if value != found[key])
        assert (status, built, ran, len(QApplication.topLevelWidgets()), left) == (0, [], [], widgets, []), (
            "the start that was handed over built something, ran a loop or left the process changed")
        assert brought_forward == [("allow_foreground", os.getpid())], "the open PRISM was not let take the front"
        turn_until(app, lambda: heard == [True])
        assert heard == [True], "the open PRISM did not hear the knock"
    finally:
        held.release()


@pytest.mark.skipif(sys.platform != "win32", reason="a junction is Windows' link to a folder")
def test_a_settings_path_written_through_a_junction_names_the_same_server(tmp_path, brought_forward):
    """A settings folder reached through a junction -- a link to a folder, which Windows makes for anyone, with no
    administrator -- is the same folder: its settings file names one server whichever way its path is written, as it
    names one lock file, so a second start through the other spelling is handed over to the open PRISM, never turned
    away after knocking where nobody listens."""
    import os
    import subprocess
    from core.gui import one_instance
    from tests._fixtures import as_another_process
    qt_app()
    real, joined = tmp_path / "real", tmp_path / "joined"
    real.mkdir()
    made = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(joined), str(real)], capture_output=True,
                          text=True, timeout=60)
    assert made.returncode == 0, made.stdout + made.stderr
    try:
        names = {one_instance.server_name(str(folder / "prism.ini")) for folder in (real, joined)}
        assert len(names) == 1, "one settings file, written through a junction, names two servers"
        first = one_instance.claim(str(real / "prism.ini"))
        try:
            with as_another_process():
                second = one_instance.claim(str(joined / "prism.ini"), tries=1, pause_ms=0)
            assert (first.case, second.case) == ("start", "hand_over"), (first.case, second.case)
        finally:
            first.release()
    finally:
        os.rmdir(joined)                      # the junction alone: the folder it names stays


def test_the_last_resort_error_says_where_the_full_error_is(tmp_path, monkeypatch):
    """While the standard streams are bound to the window's log, the question of last resort says beneath its
    sentence that the full error is in the window's log file, and the error's trace is written there -- not where the
    console's hook writes it, which during a run is the run's own text -- and a message too long to stand whole is cut
    to the room its question has with that line beneath it. Not bound, nothing stands beneath the sentence, and the
    error is written where it was before."""
    from core.gui import __main__ as entry
    from core.gui import app as gui_app
    from core.gui.widgets.ask import Ask
    from tests._fixtures import all_asked
    qt_app()
    written = []
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)       # the hook installed here is put back at the end
    monkeypatch.setattr(sys, "__excepthook__", lambda kind, error, trace: written.append(f"{kind.__name__}: {error}"))
    gui_app._install_excepthook(lambda: None)

    def unhandled(error):
        try:
            raise error
        except Exception as raised:                                 # noqa: BLE001 -- handed to the hook, as uncaught
            sys.excepthook(type(raised), raised, raised.__traceback__)

    unhandled(ValueError("the cell file could not be read"))
    unbound = all_asked()[-1]
    log = tmp_path / "window-log.txt"
    room = 600 - gui_app.FRAME
    whole = " ".join(["the cell file could not be read"] * 400)
    entry.bind_streams(log)
    try:
        unhandled(ValueError("the model file could not be read"))
        bound = all_asked()[-1]
        shown = gui_app._fitted(whole, room, gui_app.FULL_ERROR_IN_LOG)
        question = Ask(None, "Error", shown, "OK", marker="err", beneath=gui_app.FULL_ERROR_IN_LOG, detail=whole)
        try:
            height = question.sizeHint().height()
        finally:
            question.deleteLater()
    finally:
        entry.unbind_streams()
    assert ((unbound.sentence, unbound.beneath), (bound.sentence, bound.beneath)) == (
        ("The cell file could not be read.", ""),
        ("The model file could not be read.", "The full error is in the window's log file.")), (unbound, bound)
    assert written == ["ValueError: the cell file could not be read"], f"written by the console's hook: {written}"
    text = log.read_text(encoding="utf-8")
    assert ("Traceback (most recent call last):" in text, "ValueError: the model file could not be read\n" in text) == (
        True, True), text
    assert (shown.endswith("\u2026"), height <= room) == (True, True), (
        f"the question with its line beneath is {height} px in a room of {room} px")


# The window's entry run as ``python -m core.gui`` runs it, in a process of its own handed the repository's root and a
# folder of the test's own: it records each call that tells the figure library its backend, and, at the moment the
# window's module is imported, the backend the library has been told and the lock the one PRISM was claimed with; it
# ends there, before anything of the window is built. The settings file is in the test's own folder before the entry
# runs, so that the claim's lock and its server's name are made from it, and the plain Windows message is recorded,
# never shown. A start that ends before the window's module is imported ends the entry as it would end PRISM; what was
# recorded is printed all the same.
_AGG_FIRST = r'''
import importlib.abc
import json
import os
import runpy
import sys
import warnings

repo, own = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
import matplotlib

seen = {"use": [], "reached": False, "backend": None, "lock": None, "boxes": []}
told = matplotlib.use


def use(*args, **kwargs):
    seen["use"].append([str(arg) for arg in args])
    return told(*args, **kwargs)


matplotlib.use = use


class Reached(BaseException):
    """The window's module is being imported: what this process came to see is seen, and nothing more runs."""


class Watch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "core.gui.app":
            backend = matplotlib.rcParams._get("backend")
            claim = sys.modules["core.gui.one_instance"].current()
            lock = getattr(claim, "_lock", None)
            seen.update(reached=True, backend=backend.lower() if isinstance(backend, str) else None,
                        lock=None if lock is None else lock.fileName())
            raise Reached
        return None


sys.meta_path.insert(0, Watch())
from core.gui import __main__ as entry, settings

entry._native_box = seen["boxes"].append
settings.use_ini_file(os.path.join(own, "prism.ini"))
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # the entry's module was imported before it runs
        runpy.run_module("core.gui", run_name="__main__", alter_sys=True)
except (Reached, SystemExit):                                     # a start that ended before the window: its record
    pass
print(json.dumps(seen))
'''


def test_the_windows_entry_draws_with_agg_before_it_imports_the_window(tmp_path):
    """The window's entry, ``python -m core.gui``, tells the figure library to draw with Agg before the window's module
    is imported, so that no module that draws is loaded under another backend and a stray ``plt.show()`` on a run's
    thread does nothing. Seen as the entry runs, in a process of its own that ends at the moment the window's module is
    imported: by then the library has been told Agg, once, and nothing else. That process shows no window and no plain
    Windows message, takes its one-instance lock beside a settings file in this test's own folder, and has its records
    and its inputs pointed at folders of this test's own."""
    import json
    import os
    import subprocess
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE", "QT_QPA_PLATFORM": "offscreen",
           "PRISM_ARTIFACTS": str(tmp_path / "records"), "PRISM_RESOURCES": str(tmp_path / "inputs")}
    for name in ("PRISM_DETACHED", "MPLBACKEND"):
        env.pop(name, None)
    done = subprocess.run([sys.executable, "-c", _AGG_FIRST, str(repo), str(tmp_path)], cwd=str(repo), env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    seen = json.loads(done.stdout.strip().splitlines()[-1])
    lock = seen.pop("lock")
    assert seen == {"use": [["Agg"]], "reached": True, "backend": "agg", "boxes": []}, (
        "the window's entry imported its window before it told the figure library to draw with Agg, or did not "
        f"start, or showed a plain Windows message: {seen}")
    assert lock is not None and Path(lock).resolve().is_relative_to(tmp_path.resolve()), (
        f"the entry's one-instance lock was not taken beside the settings file of this test's own: {lock}")


# The folders the launcher reads and writes, each pointed into a test's own folder: the user's, the local and the
# shared application data, the roaming one that holds PRISM's settings folder and its shortcut's mark, and the folder
# the shortcut goes in.
_LAUNCHER_FOLDERS = ("USERPROFILE", "LOCALAPPDATA", "PROGRAMDATA", "APPDATA", "PRISM_DESKTOP")

# The user's home under its other names, each made the user's folder of the test: as a whole, and as the drive and the
# rest that Windows splits it into.
_LAUNCHER_HOMES = ("HOME", "HOMEDRIVE", "HOMEPATH")

# The SHA-256 of run.bat, its line ends read as LF, as git keeps them. The launcher's tests run a copy of run.bat only
# when it has this digest: an edit to the launcher must be read by a person before a test runs it, so this test file
# changes with it, in the same commit.
_LAUNCHER_DIGEST = "afd06e0b44403f59005947e4dfe648a09da3387324eaf3ba5ae4ce4cb0c29025"

# The two lines of run.bat that read its options, each whole and at the start of its line: with either gone, moved or
# setting another mode, a run with that option is a start with none, which starts PRISM.
_LAUNCHER_OPTIONS = ('if /i "%~1"=="--where" set "LAUNCH_MODE=where"',
                     'if /i "%~1"=="--make-shortcut" set "LAUNCH_MODE=shortcut"')

# Every line of run.bat that sets its mode, in their order and each whole: a start, then the two options' lines, all
# above the line that starts PRISM. With the mode set again after them, or the start's own setting moved below them, a
# run with an option is a start.
_LAUNCHER_MODES = ('set "LAUNCH_MODE=start"', *_LAUNCHER_OPTIONS)

# Where run.bat's one shortcut step makes the shortcut: in the folder PRISM_DESKTOP names, on Windows' own desktop
# only when that variable is not set. The one place the file may name that desktop.
_LAUNCHER_DESKTOP = ("$folder = $env:PRISM_DESKTOP; if (-not $folder) "
                     "{ $folder = [Environment]::GetFolderPath('Desktop') }; $path = Join-Path $folder 'PRISM.lnk'; "
                     "$link = (New-Object -ComObject WScript.Shell).CreateShortcut($path)")


def _windows_desktop():
    """Windows' own desktop folder, as the shell names it: listed, never written."""
    import ctypes
    from pathlib import Path
    named = ctypes.create_unicode_buffer(1024)
    assert ctypes.windll.shell32.SHGetFolderPathW(None, 0x10, None, 0, named) == 0, "the desktop folder has no name"
    return Path(named.value)


def _desktop_entries(desktop) -> set:
    """Each entry of the folder ``desktop`` by its name, its size and the time it was last written: read, never
    written, so that a file rewritten under its own name is seen as much as one added."""
    import os
    found = set()
    with os.scandir(desktop) as entries:
        for entry in entries:
            kept = entry.stat(follow_symlinks=False)
            found.add((entry.name, kept.st_size, kept.st_mtime_ns))
    return found


def _launcher_digest(data: bytes) -> str:
    """The SHA-256 of a copy of ``run.bat`` whose bytes are ``data``. When every line ends with CRLF, as git writes
    the file on Windows, each line end is read as LF, as git keeps the file, so that the two give one digest; any
    other copy is read byte for byte, so that a line end of the other kind among the rest is a change too."""
    import hashlib
    lf = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(lf if data == lf.replace(b"\n", b"\r\n") else data).hexdigest()


def _launcher_refused(text: str) -> str:
    """The second reading of a copy of ``run.bat``, after the pin of the whole file (``_launcher``): why its lines
    show that a test must not run it with ``--where`` or ``--make-shortcut``, or "" when they do not. Unless both
    options' lines stand whole at the start of their lines (``_LAUNCHER_OPTIONS``), and they and the start's own
    setting before them are the only lines that set the mode, all above the line that starts PRISM
    (``_LAUNCHER_MODES``), a run with an option is a start with none, and starts PRISM; unless its one line that
    starts PRISM, and its one line that shows the Windows message, are each held to a start with no option, a run
    with an option reaches them; unless the file names Windows' own desktop once, in any case of its letters as
    PowerShell reads them, and holds the text of its shortcut step (``_LAUNCHER_DESKTOP``), a run may write on the
    person's own desktop. Only the lines named are read, and the start and the message in the letters written here:
    a line that empties ``PRISM_DESKTOP`` ahead of the shortcut step, a start or a message in other letters, which
    cmd and PowerShell read alike, and any other edit are refused by the pin, not here."""
    lines = text.splitlines()
    unread = [option for option in _LAUNCHER_OPTIONS if option not in lines]
    if unread:
        return f"run.bat does not read {unread} whole at the start of its line, so it would start PRISM"
    starts = [line.strip() for line in lines if 'start "PRISM"' in line]
    if len(starts) != 1 or not starts[0].startswith('if "%LAUNCH_MODE%"=="start" start "PRISM" '):
        return f"run.bat starts PRISM otherwise than in a start with no option: {starts}"
    modes = [at for at, line in enumerate(lines) if "launch_mode=" in line.lower()]
    start = next(at for at, line in enumerate(lines) if 'start "PRISM"' in line)
    if [lines[at] for at in modes] != list(_LAUNCHER_MODES) or modes[-1] > start:
        return ("run.bat sets its mode otherwise than as a start and then by its two options, above the line that "
                f"starts PRISM: {[lines[at] for at in modes]}")
    popups = [at for at, line in enumerate(lines) if ".Popup(" in line]
    if len(popups) != 1 or [line.strip() for line in lines[max(popups[0] - 2, 0):popups[0]]] != [
            "if not defined LAUNCH_PYTHONW (", 'if "%LAUNCH_MODE%"=="start" (']:
        return "run.bat shows its Windows message otherwise than in a start with no option"
    if text.lower().count("getfolderpath") != 1 or _LAUNCHER_DESKTOP not in text:
        return "run.bat makes its shortcut otherwise than in the folder PRISM_DESKTOP names, when that is set"
    return ""


def _launcher(tmp_path, option, *, conda_prefix=None, **folders):
    """``run.bat``, copied byte for byte into ``tmp_path``, run there with ``option``: ``--where`` or
    ``--make-shortcut``, and nothing else, since without one it starts PRISM. Before it runs, and refused when any
    fails: the copy is the launcher pinned here, whole (``_LAUNCHER_DIGEST``); then its lines hold what keeps such a
    run from starting anything (``_launcher_refused``); then the folders it is handed are each a folder of
    ``tmp_path``: the five it reads and writes (``_LAUNCHER_FOLDERS``, given here by their names in small letters),
    and the user's home under its other names (``_LAUNCHER_HOMES``), made the user's folder given, its drive and the
    rest together naming that folder. The active environment is ``conda_prefix``, or none. Last, Windows' own desktop
    is listed before and after, each entry by its name, size and time of writing, and must be as it was. Handed back:
    the status the launcher ended with, the lines it printed, and the folder of the copy."""
    import os
    import shutil
    import subprocess
    from pathlib import Path
    assert option in ("--where", "--make-shortcut"), f"run.bat is never run here with {option!r}: it would start PRISM"
    copy = tmp_path / "launcher" / "run.bat"
    copy.parent.mkdir(exist_ok=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "run.bat", copy)
    assert _launcher_digest(copy.read_bytes()) == _LAUNCHER_DIGEST, (
        "run.bat has changed, and no test runs it: read what it now does, then write its new digest into "
        "_LAUNCHER_DIGEST in the same commit as the change (or, its text unchanged, its line ends are mixed: make "
        "every one CRLF or every one LF)")
    refused = _launcher_refused(copy.read_text(encoding="utf-8"))
    assert not refused, f"{refused}: it is not run"
    env = {name.upper(): value for name, value in os.environ.items()
           if name.upper() not in _LAUNCHER_FOLDERS + _LAUNCHER_HOMES + ("CONDA_PREFIX",)}
    env.update({name.upper(): str(value) for name, value in folders.items()})
    if env.get("USERPROFILE"):
        drive, rest = os.path.splitdrive(env["USERPROFILE"])
        env.update(HOME=env["USERPROFILE"], HOMEDRIVE=drive, HOMEPATH=rest)
    if conda_prefix is not None:
        env["CONDA_PREFIX"] = str(conda_prefix)
    own = tmp_path.resolve()
    for name in _LAUNCHER_FOLDERS + ("HOME",):
        assert env.get(name) and Path(env[name]).resolve().is_relative_to(own), (
            f"{name} is not a folder of the test's own, so the launcher would reach the person's own")
    home = Path(env.get("HOMEDRIVE", "") + env.get("HOMEPATH", ""))
    assert env.get("HOMEDRIVE") and home.is_absolute() and home.resolve().is_relative_to(own), (
        "HOMEDRIVE and HOMEPATH do not together name a folder of the test's own, so the launcher would reach the "
        "person's own")
    assert " " not in str(copy), f"the copy's path holds a space, which the command line would split: {copy}"
    desktop = _windows_desktop()
    before = _desktop_entries(desktop)
    try:
        ran = subprocess.run(["cmd.exe", "/d", "/c", str(copy), option], cwd=str(tmp_path), env=env,
                             capture_output=True, text=True, timeout=120)
    finally:
        changed = sorted({entry[0] for entry in before ^ _desktop_entries(desktop)})
        assert not changed, f"the launcher wrote on Windows' own desktop: {changed}"
    return ran.returncode, ran.stdout.splitlines(), copy.parent


def _environment(folder, *libraries):
    """A conda environment's folder as an earlier launcher read it: its ``pythonw.exe``, an empty file nothing runs,
    and a folder for each library named. Handed back: the interpreter's path."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "pythonw.exe").write_bytes(b"")
    for library in libraries:
        (folder / "Lib" / "site-packages" / library).mkdir(parents=True)
    return folder / "pythonw.exe"


def _venv(repo):
    """The environment uv builds in the repository's folder ``repo``, as the launcher reads it: the ``pythonw.exe`` in
    the ``Scripts`` folder of its ``.venv``, an empty file nothing runs. Handed back: the interpreter's path."""
    python = repo / ".venv" / "Scripts" / "pythonw.exe"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_bytes(b"")
    return python


@pytest.mark.skipif(sys.platform != "win32", reason="run.bat is the launcher for Windows")
def test_the_launcher_finds_the_environment_or_says_what_to_do(tmp_path):
    """Double-clicked, the launcher must start PRISM with PRISM's own Python, which on this computer is not the first
    on the path, and with no console it must never fail in silence. Read through its ``--where``, on a copy of it whose
    every folder is the test's own: the ``pythonw.exe`` of the ``.venv`` in the repository's folder, the environment
    uv builds there, and no other, whether or not a conda environment holding PySide6 and torch is active, and with
    ``biophys-env`` holding both under the user's ``anaconda3``; with no ``.venv``, neither of those two, but the
    words that say what to do and the status 1, with or without the active one. Whether the desktop shortcut would be
    made is said from its mark, with where the shortcut and its mark would go. Nothing is started -- the one line that
    starts PRISM, and the Windows message, belong to a start with no option, as every run's guard reads -- and nothing
    is written, the copy's folder included. Read off the file first, since no test runs either: an argument but the
    two options starts nothing and ends with the status 2, and a start is told PRISM runs detached, so that the window
    binds its streams to its log whatever streams it is handed, the variable kept out of the calling shell
    (``setlocal``)."""
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "run.bat").read_text(encoding="utf-8")
    assert not _launcher_refused(text), _launcher_refused(text)
    lines = text.splitlines()
    options = lines.index(_LAUNCHER_OPTIONS[-1]) + 1
    start = next(at for at, line in enumerate(lines) if 'start "PRISM"' in line)
    assert (lines[options:options + 5], lines[1], lines[start - 1]) == (
        ['if not "%~1"=="" if "%LAUNCH_MODE%"=="start" (',
         "    echo run.bat takes no argument but --where or --make-shortcut, and started nothing.", "    popd",
         "    exit /b 2", ")"], "setlocal", 'set "PRISM_DETACHED=1"'), (
        "an argument but the two options is not refused with the status 2 before anything is found, or a start is not "
        "told that PRISM runs detached", lines[options:options + 5], lines[1], lines[start - 1])
    root = tmp_path / "computer"
    user, local, shared, roaming, desktop = (root / name for name in ("user", "local", "shared", "roaming", "desktop"))
    for folder in (local, shared, roaming, desktop):
        folder.mkdir(parents=True)
    folders = {"userprofile": user, "localappdata": local, "programdata": shared, "appdata": roaming,
               "prism_desktop": desktop}
    active = _environment(root / "active", "PySide6", "torch")
    _environment(user / "anaconda3" / "envs" / "biophys-env", "PySide6", "torch")
    copy = tmp_path / "launcher" / "run.bat"

    def listing():
        return sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*")
                      if path not in (copy, copy.parent))

    def where(conda_prefix=None):
        status, lines, _ = _launcher(tmp_path, "--where", conda_prefix=conda_prefix, **folders)
        return status, lines

    mark = roaming / "PRISM" / "shortcut-made"

    def found(python, made=f"The desktop shortcut would be made now: \"{desktop / 'PRISM.lnk'}\", its mark \"{mark}\"."):
        return 0, [f"PRISM's Python: \"{python}\"", made]

    before = listing()
    got = [where(conda_prefix=active.parent), where()]
    assert got == [(1, ["PRISM's Python was not found: PRISM's folder holds no .venv. Install uv, type "
                        "uv sync --locked in that folder, then run run.bat again."])] * 2, got
    assert listing() == before, "the launcher's --where wrote something"
    python = _venv(copy.parent)
    before = listing()
    got = [where(conda_prefix=active.parent), where()]
    assert got == [found(python)] * 2, got
    assert listing() == before, "the launcher's --where wrote something"
    mark.parent.mkdir()
    mark.write_text("", encoding="utf-8")
    assert where() == found(python, f"The desktop shortcut was made once already, and is not made again: its mark is "
                                    f"\"{mark}\".")


@pytest.mark.skipif(sys.platform != "win32", reason="run.bat is the launcher for Windows")
def test_the_launcher_makes_the_desktop_shortcut_once(tmp_path):
    """The launcher puts a PRISM shortcut on the desktop once: the ``pythonw.exe`` of the ``.venv`` in the repository's
    folder, with ``-m core.gui``, started in that folder, with PRISM's icon -- each read back through Windows' own
    shell -- and a mark beside PRISM's settings file that says it was made. Run again after the shortcut was deleted,
    it makes none, and names the mark to delete for it to be made again: made once is made. With the mark deleted it
    tries again: where the shortcut cannot be saved -- its desktop folder is not there -- it says so with the status 1
    and leaves no mark, so that the next run tries again; and that run makes it. Every folder is the test's own,
    ``PRISM_DESKTOP`` naming the desktop; Windows' own desktop is listed before and after each run, and is as it
    was."""
    import os
    import subprocess
    root = tmp_path / "computer"
    user, local, shared, roaming, desktop = (root / name for name in ("user", "local", "shared", "roaming", "desktop"))
    for folder in (user, local, shared, roaming, desktop):
        folder.mkdir(parents=True)
    folders = {"userprofile": user, "localappdata": local, "programdata": shared, "appdata": roaming,
               "prism_desktop": desktop}
    python = _venv(tmp_path / "launcher")
    link, mark = desktop / "PRISM.lnk", roaming / "PRISM" / "shortcut-made"
    status, lines, repo = _launcher(tmp_path, "--make-shortcut", **folders)
    assert (status, lines, link.is_file(), mark.is_file()) == (
        0, [f"The desktop shortcut was made: {link}"], True, True), (status, lines)
    read = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                           "$link = (New-Object -ComObject WScript.Shell).CreateShortcut($env:LAUNCH_LINK); "
                           "$link.TargetPath; $link.Arguments; $link.WorkingDirectory; $link.IconLocation"],
                          env={**os.environ, "LAUNCH_LINK": str(link)}, capture_output=True, text=True, timeout=120)
    assert read.stdout.splitlines() == [str(python), "-m core.gui", str(repo),
                                        f"{repo}\\core\\gui\\assets\\app\\prism.ico,0"], (read.stdout, read.stderr)
    assert sorted(path.name for path in desktop.iterdir()) == ["PRISM.lnk"], "the shortcut is not alone on the desktop"
    link.unlink()
    status, lines, _ = _launcher(tmp_path, "--make-shortcut", **folders)
    assert (status, lines, link.exists(), mark.is_file()) == (
        0, [f"The desktop shortcut was made once already, and is not made again: delete its mark \"{mark}\" to make it "
            "again."], False, True), (status, lines)
    mark.unlink()
    gone = root / "gone"
    status, lines, _ = _launcher(tmp_path, "--make-shortcut", **{**folders, "prism_desktop": gone})
    assert (status, lines, gone.exists(), mark.exists()) == (
        1, ["The desktop shortcut could not be made."], False, False), (status, lines)
    status, lines, _ = _launcher(tmp_path, "--make-shortcut", **folders)
    assert (status, lines, link.is_file(), mark.is_file()) == (
        0, [f"The desktop shortcut was made: {link}"], True, True), (status, lines)


def test_the_launchers_guard_refuses_every_copy_that_could_start_something():
    """The launcher's tests run a copy of ``run.bat`` with ``--where`` or ``--make-shortcut`` alone, only when it is
    the file pinned whole, and read its lines as well (``_launcher_refused``). That reading refuses a copy with any of
    these edits, and reads only the lines it names (the rest is the pin's): an option's line gone, written in a
    remark, setting the mode of a start with no option, or read below the line that starts PRISM; the mode set to a
    start again above that line, or the start's own setting moved there; the line that starts PRISM held to no mode,
    or a second one beside it; the Windows message shown in another mode, or a second one; the shortcut put on
    Windows' own desktop whatever ``PRISM_DESKTOP`` says, or made elsewhere than in the folder that variable names,
    or that desktop named again, on a line of its own or on the shortcut's line. Each is made to today's file in
    memory, every one of its changes on a text found there once, and refused; today's file is not. Nothing is run."""
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "run.bat").read_text(encoding="utf-8")
    start = 'if "%LAUNCH_MODE%"=="start" start "PRISM" "%LAUNCH_PYTHONW%" -m core.gui\n'
    where, shortcut = (option + "\n" for option in _LAUNCHER_OPTIONS)
    popup = next(line + "\n" for line in text.splitlines() if ".Popup(" in line)
    desktop = "[Environment]::GetFolderPath('Desktop')"
    edits = {"an option's line gone": [(where, "")],
             "an option's line in a remark": [('if /i "%~1"=="--where"', 'REM if /i "%~1"=="--where"')],
             "an option setting a start": [('set "LAUNCH_MODE=shortcut"', 'set "LAUNCH_MODE=start"')],
             "an option read below the start": [(shortcut, ""), (start, start + shortcut)],
             "the mode set to a start again": [(start, 'set "LAUNCH_MODE=start"\n' + start)],
             "the start's own setting moved down": [('set "LAUNCH_MODE=start"\n', ""),
                                                    (start, 'set "LAUNCH_MODE=start"\n' + start)],
             "the start in every mode": [('if "%LAUNCH_MODE%"=="start" start "PRISM"', 'start "PRISM"')],
             "a second start": [(start, start + 'start "PRISM" "%LAUNCH_PYTHONW%" -m core.gui\n')],
             "the message in every mode but one": [('\n    if "%LAUNCH_MODE%"=="start" (\n',
                                                     '\n    if not "%LAUNCH_MODE%"=="where" (\n')],
             "a second message": [("        echo %LAUNCH_MISSING%\n", "        echo %LAUNCH_MISSING%\n" + popup)],
             "the desktop whatever the variable says": [(f"if (-not $folder) {{ $folder = {desktop} }}",
                                                         f"$folder = {desktop}")],
             "the shortcut made elsewhere": [("Join-Path $folder 'PRISM.lnk'", "Join-Path $HOME 'Desktop\\PRISM.lnk'")],
             "the desktop on a line of its own": [(start, f'powershell -NoProfile -Command "{desktop}"\n' + start)],
             "the desktop again on the shortcut's line": [
                 ("$link.Save();", "$link.Save(); Copy-Item $path ([environment]::getfolderpath('desktop'));")]}

    def made(changes):
        """Today's file with each change made in turn, or None when the text a change replaces is not found there
        exactly once: an edit that no longer applies is never taken for one refused."""
        edited = text
        for old, new in changes:
            if edited.count(old) != 1:
                return None
            edited = edited.replace(old, new)
        return edited

    assert _launcher_refused(text) == "", _launcher_refused(text)
    copies = {what: made(changes) for what, changes in edits.items()}
    passed = [what for what, copy in copies.items() if copy is None or not _launcher_refused(copy)]
    assert passed == [], f"the launcher's guard would run a copy with {passed}"


def test_the_launcher_runs_only_as_pinned_and_the_pin_is_todays_file():
    """The launcher's tests run a copy of ``run.bat`` only when it has the digest pinned here (``_LAUNCHER_DIGEST``),
    so that an edit to the launcher is read by a person before any test runs it, and this test changes with it. The
    pin is today's file's: as checked out here, and alike with every line end CRLF, as git writes it on Windows, or
    LF, as git keeps it. A copy one byte away is refused: the start in other letters, or one line end of the other
    kind among the rest, either way. The pin is checked in the function that runs the copy, as a statement of its own,
    before its lines are read and before the one call that starts a program, the call that runs it. Read in memory
    and off that function's syntax tree; nothing is run."""
    import ast
    import inspect
    import textwrap
    from pathlib import Path
    data = (Path(__file__).resolve().parents[1] / "run.bat").read_bytes()
    lf = data.replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    assert _launcher_digest(lf) == _LAUNCHER_DIGEST, (
        "run.bat is not the launcher its tests were pinned to: read what it now does, then write its new digest, "
        f"{_launcher_digest(lf)}, into _LAUNCHER_DIGEST in the same commit as the change")
    assert [_launcher_digest(form) for form in (data, crlf)] == [_LAUNCHER_DIGEST] * 2, (
        "run.bat's line ends are mixed: make every one CRLF, as it is checked out here, or every one LF, as git "
        "keeps it")
    end = lf.index(b"\n")
    away = {"the start in other letters": lf.replace(b'=="start" start "PRISM"', b'=="start" Start "PRISM"'),
            "one line end LF among CRLF": crlf[:end] + crlf[end + 1:],
            "one line end CRLF among LF": lf[:end] + b"\r" + lf[end:]}
    assert away["the start in other letters"] != lf, (
        "run.bat no longer holds the start this test writes in other letters: write here the start it now holds")
    passed = [what for what, copy in away.items() if _launcher_digest(copy) == _LAUNCHER_DIGEST]
    assert passed == [], f"the launcher's pin would let a copy through with {passed}"
    body = ast.parse(textwrap.dedent(inspect.getsource(_launcher))).body[0].body[1:]
    held = [ast.unparse(node) for node in body]
    pin = "_launcher_digest(copy.read_bytes()) == _LAUNCHER_DIGEST"
    at = [[n for n, node in enumerate(body) if isinstance(node, ast.Assert) and ast.unparse(node.test) == pin],
          [n for n, line in enumerate(held) if "_launcher_refused(" in line],
          [n for n, line in enumerate(held) if "subprocess.run(" in line]]
    starts = [ast.unparse(node.func) for node in ast.walk(ast.Module(body=body, type_ignores=[]))
              if isinstance(node, ast.Call) and ast.unparse(node.func) in (
                  "subprocess.run", "subprocess.Popen", "subprocess.call", "subprocess.check_call",
                  "subprocess.check_output", "os.system", "os.startfile", "os.popen")]
    assert ([len(found) for found in at], sorted(at) == at, starts) == ([1, 1, 1], True, ["subprocess.run"]), (
        "the pin is not checked once, as a statement of its own, before the copy's lines are read and before the one "
        "call that starts a program", at, starts)


def test_the_launcher_for_macos_and_linux_starts_prism_detached():
    """On macOS and Linux ``run.sh`` starts PRISM detached from the terminal that ran it, which may then be closed: it
    says in the one line it prints that PRISM starts in the background and where to look when no window opens, since
    the window says nothing in that terminal, even when it cannot start; it sets the variable that keeps a second copy
    of torch's OpenMP runtime from aborting the first simulation, says that PRISM runs detached (so that the window
    binds its streams to its log, since what it writes reaches no terminal), and starts the window under ``nohup``,
    its output thrown away, in the background, as the script's last line; it no longer replaces itself with the
    window. The window's Python is the environment uv builds in the repository's folder, ``.venv/bin/python``, when
    that can be run, else ``python3``: ``PY`` is set to ``python3`` and then to the ``.venv``'s, in that order, right
    after the ``cd`` into the script's folder, where the ``.venv`` is looked for, and before the line it prints; the
    window is started with ``"$PY"``. Read off the file, which no test runs."""
    from pathlib import Path
    lines = [line.strip() for line in (Path(__file__).resolve().parents[1] / "run.sh").read_text(
        encoding="utf-8").splitlines()]
    commands = [line for line in lines if line and not line.startswith("#")]
    wanted = ['echo "PRISM starts in the background; if no window opens, see window-log.txt beside its settings file '
              'or in the temporary folder."', "export KMP_DUPLICATE_LIB_OK=TRUE", "export PRISM_DETACHED=1",
              'nohup "$PY" -m core.gui >/dev/null 2>&1 &']
    assert commands[-4:] == wanted, commands
    assert [line for line in commands if "core.gui" in line or line.startswith(("exec ", "echo "))] == [
        wanted[0], wanted[-1]], commands
    cd = 'cd "$SCRIPT_DIR" || exit 1'
    assert cd in commands, commands
    assert commands[commands.index(cd) + 1:commands.index(cd) + 4] == [
        "PY=python3", "if [ -x .venv/bin/python ]; then PY=.venv/bin/python; fi", wanted[0]], commands


def _stand_in_step(window, monkeypatch):
    """A page of the look in the first step's place: a heading's button first in the widget order, two fields under it,
    the second of which it names for the keyboard to start at. It answers what a step answers. A second such page,
    ``neighbour``, stands in the fourth step's place, out of sight."""
    from PySide6.QtWidgets import QLineEdit, QVBoxLayout, QWidget
    from core.gui.widgets.page import Page

    class Step(Page):
        def __init__(self):
            super().__init__()
            self.heading_button, self.first_field, self.named = QPushButton("Help"), QLineEdit(), QLineEdit()
            self.add_fixed(self.heading_button)
            body = QWidget()
            column = QVBoxLayout(body)
            column.addWidget(self.first_field)
            column.addWidget(self.named)
            self.add_scrolling(body)
            self.locked = False

        def first_focus(self):
            return None if self.locked else self.named

        def refresh_local_gates(self):
            pass

    inference, step = window.part("inference"), Step()
    step.neighbour = Step()
    inference.pages.removeWidget(inference.config_panel)
    inference.pages.insertWidget(0, step)
    inference.pages.removeWidget(inference.validate_panel)
    inference.pages.insertWidget(3, step.neighbour)
    monkeypatch.setattr(inference, "panels", lambda: [step, step.neighbour])
    return step


def test_the_step_shown_hears_the_low_window_and_names_where_the_keyboard_starts(monkeypatch):
    """A step built on the look's page is told when the window is low and when it is not, through its screen, and the
    keyboard starts on the control it names, as the first step names its list of models and the narrowing round its
    first setting, its list of observations."""
    from core.gui.main_window import _first_control
    app = qt_app()
    window = build_window()
    window.setMinimumSize(1, 1)
    _shown_off_screen(window, 1300, 820)
    today = window.part("inference")
    assert today.first_focus() is today.config_panel.model_combo and today.pending() == frozenset()
    window.go_to("inference", "narrowing")
    named = today.tsnpe_panel.obs_picker.combo
    assert today.first_focus() is named
    assert window.focusWidget() is window._start_of(today) is named, "the round's keyboard does not start on its list"
    told, real = [], today.tsnpe_panel.set_small
    monkeypatch.setattr(today.tsnpe_panel, "set_small", lambda on: (told.append(on), real(on))[1])
    window.resize(1300, design.small_below() - 1)
    app.processEvents()
    window.resize(1300, 820)
    app.processEvents()
    assert told[-2:] == [True, False], "the round was not told the window is low, then high again"
    step = _stand_in_step(window, monkeypatch)
    window.go_to("inference", "model")
    assert window._start_of(today) is step.named and window.focusWidget() is step.named
    window.go_to("inference", "narrowing")
    assert today.first_focus() is named, "the screen answered for a step not shown"
    window.go_to("inference", "model")
    assert not step.is_small()
    window.resize(1300, design.small_below() - 1)
    app.processEvents()
    assert step.is_small(), "the step shown was not told the window is low"
    assert step.neighbour.is_small(), "a step not shown was not told the window is low"
    window.resize(1300, 820)
    app.processEvents()
    assert not step.is_small(), "the step shown was not told the window is high again"
    assert not step.neighbour.is_small(), "a step not shown was not told the window is high again"


def test_a_part_that_comes_up_low_tells_its_steps_at_once(monkeypatch):
    """A window already low when Parameter inference is first opened tells it so as it is added: a step of the look comes
    up in the low form."""
    from core.gui.screens import inference_screen
    qt_app()
    told = []
    monkeypatch.setattr(inference_screen.InferenceScreen, "set_small", lambda self, on: told.append(on))
    window = build_window()
    window.setMinimumSize(1, 1)
    _shown_off_screen(window, 1300, design.small_below() - 1)
    window.go_to("inference")
    assert told == [True], told


def test_a_page_whose_first_control_is_a_heading_button_starts_the_keyboard_at_its_first_setting(monkeypatch):
    """A page of the look may put a plain button first, its heading's. Moved to with a key, with Escape in the rail or
    with the key between the rail and the page, the keyboard lands on the control the page names, and never on that
    button, nor on the first field when the page names the second. While the page names none, its every setting locked by
    a run, the keyboard does not land on the button either: it stays on the rail."""
    app = qt_app()
    window = build_window()
    window.setMinimumSize(1, 1)
    _shown_off_screen(window, 1300, 820)
    window.go_to("inference", "prior")
    step = _stand_in_step(window, monkeypatch)
    rail = window.shell.rail
    with _in_front(window):
        window.go_to("inference", "model")
        assert window.focusWidget() is step.named, "a move took the keyboard elsewhere"
        rail.take_keyboard()
        assert rail.isAncestorOf(window.focusWidget())
        QTest.keyClick(window.focusWidget(), Qt.Key_Escape)
        assert window.focusWidget() is step.named, "Escape in the rail took the keyboard elsewhere"
        rail.take_keyboard()
        window._to_page()
        assert window.focusWidget() is step.named, "the key between the rail and the page took it elsewhere"
        step.locked = True
        step.first_field.setEnabled(False)
        step.named.setEnabled(False)
        rail.take_keyboard()
        held = window.focusWidget()
        window._to_page()
        app.processEvents()
        assert window.focusWidget() is not step.heading_button, "the keyboard landed on the heading's button"
        assert window.focusWidget() is held


def test_a_page_asks_the_window_to_go_somewhere_through_the_screen():
    """A step asks the window to go to another place through its screen's signal, which is ``go_to``: a step of Parameter
    inference by its name, and another part with no page."""
    qt_app()
    window = build_window()
    inference = window.part("inference")
    inference.navigate.emit("inference", "prior")
    assert window.current_place() == ("inference", "prior")
    inference.navigate.emit("help", None)
    assert window.current_place() == ("help", None)


def test_the_margin_of_parameter_inference_stands_on_no_page_of_the_look(monkeypatch):
    """The place's margin stands neither on the part nor on a page of the look: a page of the look brings its own
    margin, and takes none here, at either text size, though it hosts a run."""
    from PySide6.QtCore import QMargins
    from core.gui.screens.inference_screen import InferenceScreen
    from tests._look_helpers import text_size
    qt_app()
    today = InferenceScreen.panels
    for factor in (1.0, 1.5):
        with text_size(factor):
            step = build_step_page()
            with monkeypatch.context() as patched:
                patched.setattr(InferenceScreen, "panels", lambda screen, page=step: [page, *today(screen)])
                window = build_window()
                inference = window.part("inference")
            assert inference.contentsMargins() == QMargins(0, 0, 0, 0), "the part keeps a margin of its own"
            assert step.contentsMargins() == QMargins(0, 0, 0, 0), "a page of the look was given the margin"
            assert inference.config_panel.contentsMargins() == QMargins(0, 0, 0, 0), "the first step took the margin"


def _a_screen_of(width, height):
    """A stand-in for a screen of that many usable pixels, as the signal of a change of screen hands one."""
    from PySide6.QtCore import QRect
    return SimpleNamespace(availableGeometry=lambda: QRect(0, 0, width, height))


def test_the_window_reads_the_room_again_when_it_moves_to_another_screen():
    """Above the ordinary text size the look's two thresholds are held to the screen the window stands on, and move with
    it, with a margin left free as when the window is built, the low form and the two columns following at once, with no
    resize: a window on a large screen moved to a low one takes the usual form again, and a page that set its two blocks
    one above the other sets them side by side. A screen taken away with no other left comes as nothing, and changes
    nothing. With no screen named the room is the primary screen's, as when the window is built."""
    from core.gui import main_window
    from tests._look_helpers import text_size
    app = qt_app()
    window = build_window()
    with text_size(1.5):
        design.set_room((3400, 1380))
        window.setMinimumSize(1, 1)
        _shown_off_screen(window, 1500, 1000)
        home = window.part("home")
        assert (design.small_below(), design.two_columns_from(), home.page.is_small()) == (1050, 1410, True)
        window._screen_moved(_a_screen_of(1200, 900))
        app.processEvents()
        assert (design.small_below(), design.two_columns_from()) == (840, 1160), "the room was not read with its margin"
        assert (window.shell._small, home.page.is_small()) == (False, False), "the pages were not told"
        window._screen_moved(_a_screen_of(3440, 1440))
        app.processEvents()
        assert (design.small_below(), design.two_columns_from(), home.page.is_small()) == (1050, 1410, True)
        window._screen_moved(None)
        assert (design.small_below(), design.two_columns_from()) == (1050, 1410)
        # Two screens of one height, whose only difference is the width from which two columns stand side by side: no
        # form changes, nothing is resized, and the columns follow all the same.
        window.resize(1600, 1100)
        app.processEvents()
        columns = home.findChild(Columns)
        assert columns.stacked() and not window.shell._small, "the two blocks should stand one above the other here"
        window._screen_moved(_a_screen_of(1200, 1440))
        app.processEvents()
        assert design.two_columns_from() == 1160 and not columns.stacked(), "the two columns did not follow the screen"
        window._screen_moved(_a_screen_of(3440, 1440))
        app.processEvents()
        assert columns.stacked(), "the two columns did not follow it back"
        window.go_to("help")
        app.processEvents()
        window._screen_moved(_a_screen_of(1200, 1440))
        app.processEvents()
        assert not columns.stacked(), "a part not in sight was left with the other screen's columns"
        window._screen_moved(_a_screen_of(3440, 1440))
    assert main_window._room_on_screen(_a_screen_of(1200, 900)) == (1160, 840)
    primary = window.screen().availableGeometry()
    assert main_window._room_on_screen() == (primary.width() - 40, primary.height() - 60), "the built window's room moved"


def test_at_the_ordinary_text_size_a_move_to_another_screen_changes_nothing_a_person_sees(monkeypatch):
    """At the ordinary text size the table's numbers stand whatever the screen, so that moved between screens that can
    hold the table's least size the window keeps its size, its form and that least size, what it shows is the same to the
    pixel, and its parts are told no form but the one they were told before."""
    app = qt_app()
    window = build_window()
    window._screen_moved(_a_screen_of(3440, 1440))           # the screen the window stands on, whatever the test's has
    _shown_off_screen(window, 1300, 820)
    assert (window.minimumWidth(), window.minimumHeight()) == (900, 600), "the least size is not the table's"
    window.part("home").grab()
    app.processEvents()
    before, told = window.grab().toImage(), []
    kept = window.shell.set_small
    monkeypatch.setattr(window.shell, "set_small", lambda on: (told.append(on), kept(on))[1])
    for width, height in ((1920, 1080), (1000, 700), (3440, 1440)):
        window._screen_moved(_a_screen_of(width, height))
        app.processEvents()
        assert (window.width(), window.height(), window.minimumWidth(), window.minimumHeight()) == (1300, 820, 900, 600), (
            width, height, window.size(), window.minimumSize())
        assert (design.small_below(), design.two_columns_from(), window.shell._small) == (700, 940, False), (width, height)
    assert set(told) == {False}, f"a form was told that was not told before: {told}"
    assert window.grab().toImage() == before, "a move at the ordinary text size changed what the window shows"


def test_the_least_size_follows_the_screen_and_the_window_is_not_resized():
    """The window's least size is held to the screen it stands on, at every text size, as when it is built, and a move
    leaves the window the size it was: a window too large for a smaller screen can now be made to fit it, and is not made
    to. A window made small there and moved back stands below the larger least size, and the toolkit brings it up to
    that, which is what a least size is. A screen taken away changes nothing."""
    from tests._look_helpers import text_size
    qt_app()
    window = build_window()

    def sizes():
        return (window.width(), window.height()), (window.minimumWidth(), window.minimumHeight())

    with text_size(1.5):
        window.setMinimumSize(1, 1)
        _shown_off_screen(window, 1950, 1230)
        window._screen_moved(_a_screen_of(3440, 1440))
        assert sizes() == ((1950, 1230), (1350, 900)), sizes()
        window._screen_moved(_a_screen_of(1280, 720))
        assert sizes() == ((1950, 1230), (1240, 660)), "the move resized the window, or left its least size"
        window._screen_moved(None)
        assert sizes() == ((1950, 1230), (1240, 660)), sizes()
        window.resize(1240, 660)
        QApplication.processEvents()
        assert sizes() == ((1240, 660), (1240, 660)), "the window cannot be made to fit the smaller screen"
        window._screen_moved(_a_screen_of(3440, 1440))
        assert sizes() == ((1350, 900), (1350, 900)), "the larger least size did not bring the window up to it"
    window._screen_moved(_a_screen_of(800, 500))
    assert sizes() == ((1350, 900), (760, 440)), "at the ordinary text size the least size was not held to the screen"
    window._screen_moved(_a_screen_of(3440, 1440))
    assert sizes() == ((1350, 900), (900, 600)), "the table's least size did not come back"


def test_a_change_of_screen_is_heard_once_and_goes_with_the_window(monkeypatch):
    """The window listens to its native window's change of screen once, from its first show: however often it is hidden
    and shown again one connection stands, to a method of its own, and it goes with the native window as the window is
    deleted, so that nothing is left listening. A window first shown on the primary screen has not moved: what it read as
    it was built stands."""
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent, SIGNAL
    app = qt_app()
    moved = []
    monkeypatch.setattr(MainWindow, "_screen_moved", lambda self, screen: moved.append(screen))
    window = build_window()
    assert window.windowHandle() is None, "a window not shown has no native window to listen to"
    _shown_off_screen(window)
    assert moved == [], "a window first shown on the primary screen was taken to have moved"
    handle, signal = window.windowHandle(), SIGNAL("screenChanged(QScreen*)")
    listening = handle.receivers(signal)                 # the toolkit's own listeners among them
    window.hide()
    window.show()
    app.processEvents()
    assert window.windowHandle() is handle and handle.receivers(signal) == listening, "a second show listened again"
    handle.screenChanged.disconnect(window._screen_moved)
    assert handle.receivers(signal) == listening - 1, "the window's own listener is not the one that stands"
    handle.screenChanged.connect(window._screen_moved)
    window.hide()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert not shiboken6.isValid(window) and not shiboken6.isValid(handle), "the native window outlived the window"


# The child of the test below: a fresh interpreter, for the platform's screens are read as its application is made. The
# window is really shown and really moved, on a platform that shows nothing, with two screens of a file in the working
# folder, which is the first argument; the platform cannot read a path that holds a drive's colon.
_ON_TWO_SCREENS = r'''
import json, os, sys
folder = sys.argv[1]
root = os.getcwd()
import matplotlib
matplotlib.use("Agg")
from PySide6.QtWidgets import QApplication
from core.gui import design, fonts, settings, style, theming
settings.use_ini_file(os.path.join(folder, "prism.ini"))
os.chdir(folder)
app = QApplication(["two screens"])
os.chdir(root)
design.set_text_scale(1.5)
design.set_dark(False)
style.install(app)
fonts.load_app_font(app)
appearance = theming.Appearance(app)
appearance.set_mode("light")
from tests._fixtures import build_window


def state(window):
    return {"screen": window.windowHandle().screen().name(), "small_below": design.small_below(),
            "two_columns": design.two_columns_from(), "small": window.shell._small,
            "least": [window.minimumWidth(), window.minimumHeight()]}


window = build_window()
window.resize(1400, 1000)
window.show()
app.processEvents()
report = {"opened": state(window)}
window.move(2600, 10)
app.processEvents()
report["moved"] = state(window)
window.move(10, 10)
app.processEvents()
report["back"] = state(window)
window.hide()
other = build_window()
other.resize(1400, 1000)
other.move(2600, 10)
other.show()
app.processEvents()
report["opened there"] = state(other)
other.resize(1350, 840)
app.processEvents()
settings.settings().setValue("window/geometry", other.saveGeometry())
other.hide()
again = build_window()
report["closed there, built again"] = [[again.width(), again.height()], [again.minimumWidth(), again.minimumHeight()]]
again.show()
app.processEvents()
report["closed there, opened again"] = {**state(again), "size": [again.width(), again.height()]}
print(json.dumps(report), file=sys.__stdout__, flush=True)
'''


def test_a_real_change_of_screen_lays_the_window_out_for_the_screen_it_stands_on(tmp_path):
    """Moved by the toolkit's own route from a large screen to a small one and back, at one and a half times the ordinary
    text size, the window's thresholds and its least size are held to the screen it stands on, and its low form follows;
    a window first shown on the second screen, where a remembered place puts it, stands on that screen's room from the
    start; and one closed there as small as that screen lets it opens again at that size, which the primary screen's
    least size would have raised. What is proved here is the toolkit's signal, on a platform of two screens of one
    scaling: a real display of another scaling is a person's to read."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    (tmp_path / "screens.json").write_text(json.dumps({"screens": [
        {"name": "large", "x": 0, "y": 0, "width": 2560, "height": 1440, "logicalDpi": 96, "logicalBaseDpi": 96,
         "dpr": 1},
        {"name": "small", "x": 2560, "y": 0, "width": 1600, "height": 900, "logicalDpi": 96, "logicalBaseDpi": 96,
         "dpr": 1}]}), encoding="utf-8")
    (tmp_path / "Artifacts").mkdir()
    environment = {**os.environ, "QT_QPA_PLATFORM": "offscreen:configfile=screens.json", "CUDA_VISIBLE_DEVICES": "-1",
                   "KMP_DUPLICATE_LIB_OK": "TRUE", "PRISM_ARTIFACTS": str(tmp_path / "Artifacts")}
    environment.pop("QT_SCALE_FACTOR", None)
    environment.pop("PRISM_VRAM_CEILING_GIB", None)
    child = subprocess.run([sys.executable, "-c", _ON_TWO_SCREENS, str(tmp_path)],
                           cwd=Path(__file__).resolve().parents[1], env=environment, capture_output=True, text=True,
                           encoding="utf-8", timeout=120)
    assert child.returncode == 0, child.stderr[-2000:]
    report = json.loads(child.stdout.splitlines()[-1])
    large = {"small_below": 1050, "two_columns": 1410, "least": [1350, 900]}
    small = {"small_below": 840, "two_columns": 1410, "least": [1350, 840]}
    assert report["opened"] == {"screen": "large", **large, "small": True}, report
    assert report["moved"] == {"screen": "small", **small, "small": False}, report
    assert report["back"] == {"screen": "large", **large, "small": True}, report
    assert report["opened there"] == {"screen": "small", **small, "small": False}, report
    assert report["closed there, built again"] == [[1350, 840], [1350, 840]], report
    assert report["closed there, opened again"] == {"screen": "small", **small, "small": False,
                                                    "size": [1350, 840]}, report


def _ring_on(button) -> None:
    """The keyboard on ``button``, as a Tab brings it: the ring shows there."""
    from core.gui import style
    from tests._look_helpers import _arrive
    button.setFocus(Qt.TabFocusReason)
    _arrive(button, Qt.TabFocusReason)
    assert style.current_follower().target() is button, "the ring is not on the button"


def _a_repeat(widget, key=Qt.Key_Return) -> None:
    """One repeat of ``key`` held down, sent where a person's key goes."""
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent
    QApplication.sendEvent(widget, QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier, "\r", True))


@contextlib.contextmanager
def _the_whole_window(tmp_path, monkeypatch):
    """The whole program, its ring in force, its window shown off the screen and in front, on the test's own runs."""
    from tests._fixtures import whole_program
    monkeypatch.setenv("PRISM_ARTIFACTS", str(tmp_path / "Artifacts"))
    with whole_program() as (_app, window):
        _on_the_runs_clock(tmp_path)
        _shown_off_screen(window)
        with _in_front(window):
            yield window
        window.hide()


def _deep_in(panel, widget) -> None:
    """``widget`` stood deep in ``panel``: in the body of a page of the look, under its scrolling body and its stacks;
    in a page of the old frame, under its scrolling form and its splitter."""
    held = getattr(panel, "_body", None)
    (held if held is not None else panel.controls_layout).addWidget(widget)


def _button_in(panel):
    """A push button deep in ``panel``, under its scrolling body and stacks, and the list of its presses."""
    pressed, button = [], QPushButton("Deep in the page")
    _deep_in(panel, button)
    button.clicked.connect(lambda: pressed.append(1))
    QApplication.processEvents()
    return button, pressed


def test_enter_presses_the_button_that_shows_the_ring(tmp_path, monkeypatch):
    """Enter, of either key, presses a push button once where the keyboard has brought the ring to it, deep in a page as
    on Home, whose main button is such a button; and on the stop button of a live run it asks that button's question, as
    Space does, the safe answer first."""
    from core.gui.panels.inference_tabs import InferPanel
    from tests._fixtures import all_asked, forget_asked
    with _the_whole_window(tmp_path, monkeypatch) as window:
        panel = window.panel(InferPanel)
        window.go_to("inference", "infer")
        button, pressed = _button_in(panel)
        _ring_on(button)
        QTest.keyClick(button, Qt.Key_Return)
        assert pressed == [1], "Enter did not press the ringed button once"
        QTest.keyClick(button, Qt.Key_Enter, Qt.KeypadModifier)
        assert pressed == [1, 1], "the keypad's Enter did not press it"
        QTest.keyClick(button, Qt.Key_A)
        QTest.keyClick(button, Qt.Key_F2)
        assert pressed == [1, 1], "a key that is not Enter pressed the button"
        window.go_to("home")
        main = window.part("home").first_focus()
        assert isinstance(main, QPushButton)
        _ring_on(main)
        QTest.keyClick(main, Qt.Key_Return)
        assert window.current_place() != ("home", None), "Enter did not press Home's main button"
        stand_in = StandIn()
        window.go_to("inference", "infer")
        with running(panel, stand_in, spec=_training_spec(place=("inference", "infer"))):
            stop = panel.run_view.stop_button
            _ring_on(stop)
            forget_asked()
            QTest.keyClick(stop, Qt.Key_Return)
            by_enter = [box.sentence for box in all_asked()]
            assert len(by_enter) == 1, "Enter on the stop button did not ask its question"
            forget_asked()
            QTest.keyClick(stop, Qt.Key_Space)
            assert [box.sentence for box in all_asked()] == by_enter, "Enter and Space differ on the stop button"
            assert controller().is_live() and not controller().status.stop_requested


def test_enter_on_a_driven_recordings_remove_button_asks_when_the_row_holds_something(tmp_path, monkeypatch):
    """STANDING. Enter on the ring of a driven recording's remove button presses it as a click does: a row that holds
    nothing goes at once, asking nothing; one that holds a file or a frequency typed, or a frequency alone, asks first,
    "Remove this driven recording?", with "Keep it" preselected, so that Enter on the question keeps the row and what
    was typed in it, and only the other answer removes it. Enter keeps pressing the ringed button wherever it stands."""
    from types import SimpleNamespace
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.session import SbiSession
    from tests._dialogs import choose
    from tests._fixtures import all_asked, forget_asked, prior_stub
    with _the_whole_window(tmp_path, monkeypatch) as window:
        screen = window.part("inference")
        cfg = SimpleNamespace(model="NADROWSKI", params_dict={}, rescale_params={}, force_params_dict={},
                              has_forcing=False, chi_mode=True, chi_n_freqs=3, chi_k_pad=12, observation_mode="chi")
        screen.session = SbiSession(draft=screen.session.draft, cfg=cfg, inf_prior=prior_stub(),
                                    posterior=SimpleNamespace(kind="posterior", id="q1", name="retrain_posterior",
                                                              posterior=SimpleNamespace(x_obs_digest=None)))
        screen.refresh_gates()
        window.go_to("inference", "infer")
        panel = window.panel(InferPanel)
        panel.modes.set_value("recordings")
        table = panel.driven
        typed, blank = table.rows()[0], table.add_row()
        typed.path.edit.setText("C:/recordings/driven_0.npy")
        typed.hz.setText("12.5")
        QApplication.processEvents()
        forget_asked()
        _ring_on(table.remove_button(blank))
        QTest.keyClick(table.remove_button(blank), Qt.Key_Return)
        assert table.rows() == [typed] and all_asked() == [], "a blank row asked, or stayed"
        button = table.remove_button(typed)
        for answer in ("the guard's", "Enter on the question"):
            if answer == "Enter on the question":
                choose(monkeypatch, default=True)
            forget_asked()
            _ring_on(button)
            QTest.keyClick(button, Qt.Key_Return)
            asked = all_asked()
            assert [(said.title, said.sentence, said.safe, said.default) for said in asked] == [
                ("Remove this driven recording?", "The file and the frequency typed in this row go with it.",
                 "Keep it", "Keep it")], (answer, asked)
            assert table.rows() == [typed] and typed.value() == ("C:/recordings/driven_0.npy", 12.5), answer
        frequency = table.add_row()
        frequency.hz.setText("4.5")
        QApplication.processEvents()
        choose(monkeypatch, default=True)
        forget_asked()
        _ring_on(table.remove_button(frequency))
        QTest.keyClick(table.remove_button(frequency), Qt.Key_Return)
        assert [said.title for said in all_asked()] == ["Remove this driven recording?"], "a frequency alone went unasked"
        assert table.rows() == [typed, frequency] and frequency.value() == (None, 4.5)
        choose(monkeypatch, words="Remove it")
        _ring_on(table.remove_button(frequency))
        QTest.keyClick(table.remove_button(frequency), Qt.Key_Return)
        assert table.rows() == [typed]
        _ring_on(button)
        QTest.keyClick(button, Qt.Key_Return)
        assert table.rows() == [], "the other answer did not remove the row"
        assert window.focusWidget() is table.add_button, "the keyboard did not go to the button that adds one"


def test_a_held_enter_cannot_land_on_the_stop_button(tmp_path, monkeypatch):
    """A start pressed with Enter leaves the keyboard on the run's stop button, where the key's repeats land: they press
    nothing and ask nothing, so a run cannot be stopped by the key that started it, and the start is pressed once however
    long the key is held. A repeat on the button itself presses nothing either. The key let go and pressed again is a new
    press, and asks the stop's question, with the safe answer first."""
    from core.gui.panels.inference_tabs import InferPanel
    from tests._fixtures import all_asked, forget_asked
    with _the_whole_window(tmp_path, monkeypatch) as window:
        panel = window.panel(InferPanel)
        window.go_to("inference", "infer")
        stand_in = StandIn()
        button, pressed = _button_in(panel)
        _ring_on(button)
        _a_repeat(button)
        assert pressed == [], "a repeat pressed the button"
        button.clicked.connect(lambda: start_run(panel, stand_in, spec=_training_spec(place=("inference", "infer"))))
        forget_asked()
        QTest.keyClick(button, Qt.Key_Return)
        assert pressed == [1] and controller().is_live(), "Enter did not start the run"
        stop = panel.run_view.stop_button
        assert window.focusWidget() is stop, "the keyboard did not go to the stop button"
        for _ in range(5):
            _a_repeat(window.focusWidget())
        QApplication.processEvents()
        assert all_asked() == [] and pressed == [1], "a held Enter landed on the stop button"
        assert not controller().status.stop_requested
        QTest.keyClick(window.focusWidget(), Qt.Key_Return)
        assert len(all_asked()) == 1, "the key pressed again asked nothing"
        stand_in.release()
        turn_until(QApplication.instance(), lambda: not controller().is_live())


@pytest.mark.parametrize("control", ["with Ctrl", "with Shift", "with Alt", "a number field", "a line of text",
                                     "a closed list",
                                     "a tick box", "a radio button", "a button clicked with the mouse", "a greyed button",
                                     "a scrolling area"])
def test_enter_with_a_modifier_in_a_field_or_on_a_tick_box_presses_nothing(control, tmp_path, monkeypatch):
    """Enter presses nothing where no button shows the ring: with a modifier but the keypad's; in a field, on a closed
    list, on a tick box or a radio button, whose state it leaves as it was (Space answers those); on a button the mouse
    gave the keyboard, which wears no ring; on a greyed button; on a scrolling area."""
    from PySide6.QtWidgets import QCheckBox, QComboBox, QLineEdit, QRadioButton, QScrollArea
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.widgets.labeled_inputs import IntField
    from tests._look_helpers import _arrive
    with _the_whole_window(tmp_path, monkeypatch) as window:
        panel = window.panel(InferPanel)
        window.go_to("inference", "infer")
        button, pressed = _button_in(panel)
        modifiers = {"with Ctrl": Qt.ControlModifier, "with Shift": Qt.ShiftModifier,
                     "with Alt": Qt.AltModifier}.get(control, Qt.NoModifier)
        made = {"a number field": IntField("5"), "a line of text": QLineEdit("5"), "a closed list": QComboBox(),
                "a tick box": QCheckBox("Tick"), "a radio button": QRadioButton("One")}.get(control)
        target = button
        if made is not None:
            target = made
            _deep_in(panel, made)
            QApplication.processEvents()
            _arrive(target, Qt.TabFocusReason)
            target.setFocus(Qt.TabFocusReason)
        elif control == "a button clicked with the mouse":
            button.setFocus(Qt.MouseFocusReason)
            _arrive(button, Qt.MouseFocusReason)
        elif control == "a greyed button":
            _ring_on(button)
            button.setEnabled(False)
            target = window.focusWidget() or window
        elif control == "a scrolling area":
            target = panel.findChild(QScrollArea)
            target.setFocus(Qt.TabFocusReason)
        else:
            _ring_on(button)
        checked = target.isChecked() if made is not None and hasattr(made, "isChecked") else None
        place = window.current_place()
        QTest.keyClick(target, Qt.Key_Return, modifiers)
        assert pressed == [], f"Enter pressed the button: {control}"
        assert window.current_place() == place
        if checked is not None:
            assert target.isChecked() == checked, "Enter changed a tick"


def test_a_question_keeps_its_own_enter(tmp_path, monkeypatch):
    """A question is a window of its own and the window's handler does not hear it: with the keyboard on its other answer,
    Enter gives the safe answer, as it always has, whatever the ring shows. A repeat of the key, Enter held down as the
    question opened, answers nothing and leaves the question standing, until Enter is pressed afresh."""
    from PySide6.QtWidgets import QDialog
    from core.gui.widgets.ask import Ask
    from tests._look_helpers import _gone
    with _the_whole_window(tmp_path, monkeypatch) as window:
        heard = []
        monkeypatch.setattr(MainWindow, "keyPressEvent", lambda self, event: heard.append(event.key()))
        for press in (lambda button: QTest.keyClick(button, Qt.Key_Return), _a_repeat):
            question = Ask(window, "Stop?", "Stop it?", "Keep it", "Stop it")
            question.setAttribute(Qt.WA_DontShowOnScreen, True)
            question.setAttribute(Qt.WA_ShowWithoutActivating, True)
            answers = []
            question.finished.connect(answers.append)
            question.show()
            QApplication.processEvents()
            question.other_button.setFocus(Qt.TabFocusReason)
            press(question.other_button)
            QApplication.processEvents()
            if press is _a_repeat:
                assert answers == [] and question.isVisible(), "a held Enter answered the question"
                QTest.keyClick(question.other_button, Qt.Key_Return)
                QApplication.processEvents()
            assert answers == [QDialog.Rejected], "Enter on the other answer did not give the safe one"
            assert heard == [], "the window heard a key of its question"
            question.close()
            _gone(question)


# What a first opening during a run still reads of what it may not read then, by name and how often: nothing. The test
# below holds it exactly, and holds it empty, so that to grow it is to change two lines that say it must not.
_READ_DURING_A_RUN = {}


def _a_store_that_holds_a_set(tmp_path, monkeypatch) -> None:
    """A store of this test's own in force until it ends, holding one simulation set: in a store with no set a reading
    of the sets finds no file, and a test that counts such readings would count none whatever the page did."""
    from core.artifacts import ArtifactStore, store as stores
    from tests._fixtures import write_simulation_set
    store = ArtifactStore(tmp_path / "Artifacts")
    monkeypatch.setattr(stores, "_DEFAULT", store)
    write_simulation_set(store.kind_dir("simulation"), {"a": 1}, 4)


def test_a_first_opening_during_a_run_reads_nothing_and_reads_at_its_end(tmp_path, monkeypatch):
    """Parameter inference and Settings, first opened while a run is live, read no simulation set, no kept training, no
    run history, and of the card nothing but what is listed, and start no program. The Narrowing round and the Training
    page, built with the screen and shown during the run, say beside "Before you start" that they have read nothing yet,
    and Settings says so of the last run. When the run ends Settings, in sight, reads the last run once, and the steps,
    not in sight, read nothing then: the Narrowing round, shown again, reads once and says when it read."""
    from collections import Counter
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.run.controller import NOT_READ_YET_TEXT
    from tests._fixtures import readings_of_a_run
    app = qt_app()
    _on_the_runs_clock(tmp_path)
    _a_store_that_holds_a_set(tmp_path, monkeypatch)
    window = build_window()
    runner = build_run_host()
    _shown_off_screen(window)
    assert _READ_DURING_A_RUN == {}, "the list of what a first opening reads during a run grew"
    assert NOT_READ_YET_TEXT == "A run is live. Not read yet; read when it ends."
    with running(runner):
        calls = readings_of_a_run(monkeypatch)
        window.go_to("inference")
        app.processEvents()
        assert Counter(calls) == _READ_DURING_A_RUN, f"a first opening during a run read: {Counter(calls)}"
        calls.clear()
        inference = window.part("inference")
        for step, page in (("narrowing", inference.tsnpe_panel), ("training", inference.posterior_panel)):
            window.go_to("inference", step)
            app.processEvents()
            assert page.foot.reading.text() == NOT_READ_YET_TEXT, step
        assert calls == [], f"a step shown during a run read: {calls}"
        window.go_to("settings")
        app.processEvents()
        assert calls == [], f"Settings, first opened during a run, read: {calls}"
        assert window.part("settings").last_run.plain_text() == NOT_READ_YET_TEXT
    turn_until(app, lambda: not controller().is_live())
    app.processEvents()
    assert inference.posterior_panel.stale and inference.tsnpe_panel.stale, "a step not in sight at the run's end read"
    assert (calls.count("last_on"), calls.count("last_measured_on")) == (1, 1), calls
    assert window.part("settings").last_run.plain_text() != NOT_READ_YET_TEXT
    calls.clear()
    window.go_to("inference", "narrowing")
    app.processEvents()
    assert (calls.count("last_on"), calls.count("last_measured_on")) == (1, 1), f"the round's reading: {calls}"
    assert not inference.tsnpe_panel.stale and inference.tsnpe_panel.foot.reading.text() != NOT_READ_YET_TEXT


def test_no_module_of_the_window_binds_at_its_import_a_reading_the_tests_count():
    """The readings a run's tests count are stood in for on the modules that define them, the card's and the programs'
    among them, so a module of the window that took one by name at its own import, ``from .history import latest`` or
    ``from core.config import detect_device`` at its head, would read past the count unseen. None does: such a reading is
    imported where it is called, where the name is looked up then and finds the stand-in, or reached through its
    module. That is why only what stands at a module's head is walked."""
    import ast
    from pathlib import Path
    from tests._fixtures import CARD_READINGS, COUNTED_READINGS
    gui = Path(__file__).resolve().parents[1] / "core" / "gui"
    bound = {**COUNTED_READINGS, **CARD_READINGS}
    found = []
    for path in sorted(gui.rglob("*.py")):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.ImportFrom):
                counted = bound.get((node.module or "").rpartition(".")[2], ())
                found += [f"{path.relative_to(gui)}: {alias.name}" for alias in node.names if alias.name in counted]
    assert found == [], found


def test_a_store_change_during_a_run_changes_nothing_on_a_page_until_it_ends(tmp_path, monkeypatch):
    """What a page read before a run stands through the run: a record deleted or written from Records while a run is live
    reads nothing, and the facts of the Narrowing round, in sight, say what they said; and the run's end has it read
    once. A page's own gates, run for any reason during the run, read nothing either."""
    from core.gui.panels.inference_tabs import InferPanel
    from tests._fixtures import readings_of_a_run
    app = qt_app()
    _on_the_runs_clock(tmp_path)
    _a_store_that_holds_a_set(tmp_path, monkeypatch)
    window = build_window()
    runner = window.panel(InferPanel)
    _shown_off_screen(window)
    window.go_to("inference", "narrowing")
    app.processEvents()
    records = window.part("records")
    inference = window.part("inference")
    page = inference.tsnpe_panel

    def said():
        return [(row.kind, row.sentence.plain_text()) for row in page.foot.facts.rows()]

    before = said()
    assert before
    read, real = [], page.read_disk
    monkeypatch.setattr(page, "read_disk", lambda: (read.append(1), real())[1])
    with running(runner):
        calls = readings_of_a_run(monkeypatch)
        records.store_changed.emit()
        inference.refresh_gates()
        page.refresh_local_gates()
        app.processEvents()
        assert (calls, read) == ([], []), f"a change of the store during a run read: {calls}"
        assert said() == before
    turn_until(app, lambda: not controller().is_live())
    app.processEvents()
    assert read == [1], read
    window.hide()


def test_a_start_taken_back_leaves_what_a_page_said_as_it_was(tmp_path):
    """A start that fails after the pages were locked unlocks them with the run still called live, so they do not read:
    what the Narrowing round said before the start stands, and it does not say a run is live, for only a page built
    during a run can say so, and such a page has read by the end of that run."""
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.run.controller import NOT_READ_YET_TEXT
    qt_app()
    _on_the_runs_clock(tmp_path)
    window = build_window()
    runner = window.panel(InferPanel)
    window.go_to("inference", "narrowing")
    page = window.part("inference").tsnpe_panel

    def said():
        return page.foot.reading.text(), [(row.kind, row.sentence.plain_text()) for row in page.foot.facts.rows()]

    before = said()
    with pytest.raises(TypeError), a_worker_that_cannot_be_made():
        start_run(runner, StandIn(), spec=_training_spec(place=("inference", "infer")))
    assert not controller().is_live()
    assert said() == before
    assert before[0] != NOT_READ_YET_TEXT


def test_a_panel_with_a_problem_says_the_problem_while_a_run_is_live(tmp_path, typed_listed):
    """A box left blank is said under it as ever during a run, for that reads nothing, and a line that says the problem
    is no line a run keeps."""
    from core.gui.fields import label
    from core.gui.panels.inference_tabs import InferPanel
    qt_app()
    _on_the_runs_clock(tmp_path)
    window = build_window()
    runner = window.panel(InferPanel)
    window.go_to("inference", "narrowing")
    page = window.part("inference").tsnpe_panel
    with running(runner):
        page.form.rows["num_runs"].widget.setText("")
        page.redraw()
        line = page.form.rows["num_runs"].line
        assert (line.kind, line.words) == ("err", f"{label('num_runs')} is blank."), (line.kind, line.words)


# ══ a chain of loads in the whole window ══


def _a_launch_before(store, tmp_path, monkeypatch, *, plan=None, narrowed=False, **changed):
    """What a launch before this one left, for Home to read as this one opens: a prior retrain_prior made for Nadrowski
    on master.txt and a posterior zz_trained of today's design trained with it, which a Resume and a Continue of a run
    of today's design load; a prior typed_prior of the typed model on the master.txt of its twin's folder, the one the
    Prior step lists for it, which that step loads, and a posterior zz_sets of a training on sets of recordings of the
    typed model from that prior for the experiment development, which "Continue with these" loads; each posterior from
    a narrowing round when ``narrowed`` says so; all in the test's store. Remembered as in use last time: the typed
    model, that experiment, master.txt, typed_prior and zz_sets, as "Continue with these" reads them and the Prior step
    puts the two first back, and zz_trained as the Training step of today's design puts it back; and, with ``plan``,
    the plan zz_last holding that text in
    the test's own folder of plans of the typed model, remembered as last used with it. ``changed`` writes keys of the
    settings file otherwise (None leaves one out). The records' ids (``prior`` and ``posterior`` today's,
    ``sets_prior`` and ``sets_posterior`` the typed model's), the typed model's folder of plans, Nadrowski's
    (``nadrowski_folder``), and the test's own folder of plans they stand in."""
    from core.gui import plans as window_plans
    from core.gui import remembered
    from core.SBI import reparam, truncate
    from core.SBI.training_checkpoint import bijection_probe
    from tests._fixtures import (TYPED_MODEL, USUAL_EXPERIMENT, _nad_cfg, _posterior_artifact, _prior_artifact,
                                 set_posterior_record, typed_cfg)

    def narrowing(cfg) -> dict:
        if not narrowed:
            return {}
        count = len(cfg.params_dict) + len(cfg.rescale_params)
        probe = bijection_probe(reparam.build_inferred_bijection(cfg, log_params=[]), count)
        return {"amortized": False, "region": truncate.TruncationRegion(
            [0, 1], [-1.0, -1.0], [1.0, 1.0], n_latent=count, V=None, probe=probe, x_obs_digest="d" * 16)}

    cfg, typed = _nad_cfg(), typed_cfg()
    prior = _prior_artifact(store, cfg, name="retrain_prior").id
    posterior = _posterior_artifact(store, cfg, name="zz_trained", parents={"prior": prior}, **narrowing(cfg)).id
    sets_prior = _prior_artifact(store, typed, name="typed_prior").id
    sets_posterior = set_posterior_record(store, typed, prior=sets_prior, name="zz_sets", **narrowing(typed)).id
    root = tmp_path / "plans"
    monkeypatch.setattr(window_plans, "PLAN_FOLDER", root)
    folder = window_plans.model_folder(root, TYPED_MODEL)
    if plan is not None:
        folder.mkdir(parents=True)
        (folder / "zz_last.txt").write_bytes(plan.encode("utf-8"))
    written = {remembered.SETS_MODEL_KEY: TYPED_MODEL, remembered.EXPERIMENT_KEY: USUAL_EXPERIMENT,
               remembered.SETS_BOUNDS_KEY: "master.txt", remembered.SETS_PRIOR_KEY: sets_prior,
               remembered.SETS_POSTERIOR_KEY: sets_posterior, remembered.POSTERIOR_KEY: posterior,
               remembered.LAST_USED_KEY.format(TYPED_MODEL.lower()): "zz_last" if plan is not None else None}
    written.update(changed)
    remembered.put_many([(key, value) for key, value in written.items() if value is not None])
    return SimpleNamespace(prior=prior, posterior=posterior, sets_prior=sets_prior, sets_posterior=sets_posterior,
                           folder=folder, nadrowski_folder=window_plans.model_folder(root, "NADROWSKI"), root=root)


def _the_loads(monkeypatch, store, held, *, release=True, sets=False):
    """The stages of a prior's load and a posterior's load replaced by stand-in runs, each released with the record of
    last time as it would come back, unless ``release`` is False: the test then ends each (``_records_of`` gives
    them). Today's retrain_prior and zz_trained, or with ``sets`` typed_prior and zz_sets, which "Continue with these"
    loads. The prior's stand-in takes the place of the prior stage and of the load a set training's prior is read by,
    which the chain of the typed model, a model trained on sets of recordings, runs. (prior's, posterior's)."""
    from core import orchestrator
    from core.SBI import set_records
    prior, posterior = StandIn(word="Prior load"), StandIn(word="Posterior load")
    if release:
        made, trained = _records_of(store, held, sets=sets)
        prior.release(made)
        posterior.release(trained)
    monkeypatch.setattr(orchestrator, "build_prior", prior)
    monkeypatch.setattr(set_records, "load_training_prior", prior)
    monkeypatch.setattr(orchestrator, "build_posterior", posterior)
    return prior, posterior


def _records_of(store, held, *, sets=False):
    """The prior and the posterior of last time as their loads give them back: today's retrain_prior and zz_trained,
    or with ``sets`` typed_prior and zz_sets."""
    prior, posterior = (held.sets_prior, held.sets_posterior) if sets else (held.prior, held.posterior)
    return (SimpleNamespace(kind="prior", id=prior, name="typed_prior" if sets else "retrain_prior",
                            manifest=store.get("prior", prior)),
            SimpleNamespace(kind="posterior", id=posterior, name="zz_sets" if sets else "zz_trained",
                            manifest=store.get("posterior", posterior), posterior=SimpleNamespace(truncation=None)))


def _home_of_last_time(tmp_path):
    """The whole window on the test's own clock and folder of runs, shown where no screen shows it: (window, Home)."""
    _on_the_runs_clock(tmp_path)
    window = build_window()
    _shown_off_screen(window, 1300, 820)
    return window, window.part("home")


def test_one_chain_of_loads_goes_at_a_time(store, tmp_path, monkeypatch, typed_listed):
    """A chain asked for while another goes starts nothing, applies nothing and says its link did not start; the chain
    that goes goes on to its end."""
    from core.gui.load_chain import NOT_STARTED
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held, release=False)
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    inference.load_chain("NADROWSKI", {"chi_mode": False}, "master.txt", held.prior, held.posterior)
    turn_until(app, prior_load.started.is_set)
    from tests._fixtures import readings_of_a_run
    calls = readings_of_a_run(monkeypatch)
    going, heard = inference.loads, []
    second = inference.load_chain("HOPF", {"chi_mode": False}, None, None)
    second.stopped.connect(heard.append)
    turn_until(app, lambda: bool(heard))
    assert (heard, inference.loads is going, going.is_going()) == ([NOT_STARTED], True, True), heard
    assert inference.session.draft.model == "NADROWSKI" and inference.config_panel.model_combo.currentText() == (
        "NADROWSKI")
    for _ in range(3):
        app.processEvents()
    assert calls == [], f"a chain read while one of its loads was live: {calls}"
    prior_load.release(SimpleNamespace(kind="prior", id=held.prior, name="retrain_prior",
                                       manifest=store.get("prior", held.prior)))
    turn_until(app, posterior_load.started.is_set)
    posterior_load.release(SimpleNamespace(kind="posterior", id=held.posterior, name="zz_trained",
                                           manifest=store.get("posterior", held.posterior),
                                           posterior=SimpleNamespace(truncation=None)))
    turn_until(app, lambda: not going.is_going() and not controller().is_live())
    assert going.why == "" and inference.session.posterior.id == held.posterior


def test_one_chain_of_loads_goes_at_a_time_between_two_loads(store, tmp_path, monkeypatch, typed_listed):
    """A second chain asked for while the first waits a turn between its two loads, no run live: it starts nothing and
    applies nothing, and the first goes on to load its posterior."""
    from core.gui.load_chain import NOT_STARTED
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    seconds, heard = [], []

    def ask_again(status):
        if not seconds:
            second = inference.load_chain("HOPF", {"chi_mode": False}, None, None)
            second.finished.connect(lambda: heard.append("finished"))
            second.stopped.connect(heard.append)
            seconds.append(second)

    first = inference.load_chain("NADROWSKI", {"chi_mode": False}, "master.txt", held.prior, held.posterior)
    controller().run_ended.connect(ask_again)          # heard after the chain, which then waits for its turn
    try:
        turn_until(app, lambda: bool(heard) and not first.is_going() and not controller().is_live())
        for _ in range(5):
            app.processEvents()
    finally:
        controller().run_ended.disconnect(ask_again)
    assert (heard, inference.loads is first, first.why) == ([NOT_STARTED], True, ""), (heard, first.why)
    assert inference.session.draft.model == "NADROWSKI" and inference.session.posterior.id == held.posterior


def test_the_window_closed_between_two_loads_starts_no_later_load(store, tmp_path, monkeypatch, typed_listed):
    """The window closed while the chain waits a turn for its next load, the prior's having ended: the chain ends there
    and says so once, and no load starts on a window that has closed."""
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held)
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    closed, heard = [], []

    def close_at_the_end(status):
        if not closed:
            closed.append(window.close())

    inference = window.part("inference")
    loads = inference.load_chain("NADROWSKI", {"chi_mode": False}, "master.txt", held.prior, held.posterior)
    loads.finished.connect(lambda: heard.append("finished"))
    loads.stopped.connect(heard.append)
    controller().run_ended.connect(close_at_the_end)          # heard after the chain, which then waits for its turn
    try:
        turn_until(app, lambda: bool(closed) and bool(heard) and not controller().is_live())
        for _ in range(5):
            app.processEvents()
    finally:
        controller().run_ended.disconnect(close_at_the_end)
    assert (closed, len(prior_load.calls), heard) == ([True], 1, ["closed"]), heard
    assert not controller().is_live() and posterior_load.calls == [], "a load started on a window that had closed"


def test_windows_end_of_a_session_between_two_loads_starts_no_later_load(store, tmp_path, monkeypatch, typed_listed):
    """Windows says the session will end while the chain waits a turn for its next load, the prior's having ended: the
    chain ends there and says so once, and no load starts on a window Windows is ending."""
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held)
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    ending, heard = [], []

    def end_at_the_end(status):
        if not ending:
            ending.append(window.session_ending(True))

    inference = window.part("inference")
    loads = inference.load_chain("NADROWSKI", {"chi_mode": False}, "master.txt", held.prior, held.posterior)
    loads.finished.connect(lambda: heard.append("finished"))
    loads.stopped.connect(heard.append)
    controller().run_ended.connect(end_at_the_end)            # heard after the chain, which then waits for its turn
    try:
        turn_until(app, lambda: bool(ending) and bool(heard) and not controller().is_live())
        for _ in range(5):
            app.processEvents()
    finally:
        controller().run_ended.disconnect(end_at_the_end)
    assert (len(prior_load.calls), heard, loads.why) == (1, ["closed"], "closed"), heard
    assert not controller().is_live() and posterior_load.calls == [], "a load started on a window Windows was ending"


def test_a_close_while_a_links_question_stands_ends_the_chain_once(store, tmp_path, monkeypatch, typed_listed):
    """The window closed while the question of a posterior from a narrowing round stands, inside its link, and the
    question then answered "Cancel": the chain ends once, by the close, and says so once."""
    from core.gui.load_chain import CLOSED
    from tests._dialogs import all_asked, choose, forget_asked
    held = _a_launch_before(store, tmp_path, monkeypatch, narrowed=True)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held)
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    closed, heard = [], []
    forget_asked()
    choose(monkeypatch, words="Cancel", during=lambda: closed.append(window.close()))
    loads = inference.load_chain("NADROWSKI", {"chi_mode": False}, "master.txt", held.prior, held.posterior)
    loads.finished.connect(lambda: heard.append("finished"))
    loads.stopped.connect(heard.append)
    turn_until(app, lambda: bool(closed) and bool(heard) and not controller().is_live())
    for _ in range(5):
        app.processEvents()
    assert [one.title for one in all_asked()] == ["Load a posterior from a narrowing round?"], all_asked()
    assert (closed, heard, loads.why, posterior_load.calls) == ([True], [CLOSED], CLOSED, []), heard


def test_a_chain_loads_no_posterior_without_its_prior(store, tmp_path, monkeypatch, typed_listed):
    """A chain handed a posterior and no prior applies step 1 and loads nothing: a posterior is loaded only once the prior
    it was trained with has come back, and the Training step is left as it was."""
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held)
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    loads = inference.load_chain("NADROWSKI", {"chi_mode": False}, "master.txt", None, held.posterior)
    turn_until(app, lambda: not loads.is_going())
    assert (loads.why, prior_load.calls, posterior_load.calls) == ("", [], [])
    assert inference.session.draft.model == "NADROWSKI" and inference.posterior_panel.view == "training"


def test_a_chain_asked_for_during_another_run_applies_nothing(store, tmp_path, monkeypatch, typed_listed):
    """A chain asked for while a run of another page is live applies nothing, selects no bounds file and loads nothing:
    the session and the forms of steps 1 and 2 are as they were, and the chain says its link did not start."""
    from core.gui.load_chain import NOT_STARTED
    from core.gui.panels.inference_tabs import InferPanel
    from tests._fixtures import TYPED_MODEL
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held)
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    first = inference.config_panel
    first.experiment_choice.setCurrentIndex(first.experiment_choice.findData("largest"))
    bounds = inference.prior_panel.bounds_picker
    bounds.refresh()
    bounds.restore_key("master_tier1.txt")
    session = inference.session
    with running(window.panel(InferPanel)):
        loads = inference.load_chain("NADROWSKI", {"chi_mode": True}, "master.txt", held.prior, held.posterior)
        heard = []
        loads.stopped.connect(heard.append)
        turn_until(app, lambda: bool(heard))
        assert heard == [NOT_STARTED] and inference.session is session and session.draft is None
        assert (first.model_combo.currentText(), first.experiment_choice.currentData()) == (TYPED_MODEL, "largest")
        assert bounds.key() == "master_tier1.txt", bounds.key()
    assert (prior_load.calls, posterior_load.calls) == ([], [])


def test_the_press_during_a_run_reads_nothing_and_changes_nothing(store, tmp_path, monkeypatch, typed_listed):
    """What was in use last time, asked to be applied and loaded while a run of another page is live: nothing is read,
    neither the plan nor its folder, nothing on the forms changes, no plan comes into use, and the chain handed back
    stops at once, its link not started."""
    from core.gui import remembered
    from core.gui.load_chain import NOT_STARTED
    from core.gui.panels.inference_tabs import InferPanel
    from tests._fixtures import readings_of_a_run
    held = _a_launch_before(store, tmp_path, monkeypatch, plan=_ZZ_LAST)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held)
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    picks = remembered.remembered_picks(store=store, plans_folder=held.root)
    assert picks.plan == "zz_last"
    forms = [(page.step, {key: row.value() for key, row in page.plan_fields().items()})
             for page in inference.step_pages()]
    assert [step for step, _values in forms] == ["model", "prior", "training", "checks", "infer", "narrowing"]
    assert all(values for _step, values in forms), "a step's form a plan fills was left out"
    with running(window.panel(InferPanel)):
        calls = readings_of_a_run(monkeypatch)
        loads = inference.continue_with(picks)
        heard = []
        loads.stopped.connect(heard.append)
        turn_until(app, lambda: bool(heard))
        assert calls == [], f"the press read while a run was live: {calls}"
        assert (heard, inference.plan_source, inference.session.draft) == ([NOT_STARTED], None, None), heard
        assert [(page.step, {key: row.value() for key, row in page.plan_fields().items()})
                for page in inference.step_pages()] == forms
    assert (prior_load.calls, posterior_load.calls) == ([], [])


def test_step_one_applied_by_code_refuses_what_its_press_refuses(store, tmp_path, monkeypatch, typed_listed):
    """Step 1 applied by code, asking nothing: a model the list does not hold, and one neither the new design trains
    nor today's design was made with, answer False and apply nothing, the form's model as it was; a choice the rules
    refuse is told as the press tells it, and nothing is applied; a units file that cannot be read is told by its name,
    and nothing is applied. An observation handed with no posterior to load before it is no link of the chain: its load
    follows the posterior's."""
    from core.gui import fields
    from core.gui.panels.inference.config_tab import NOTHING_TO_READ_TEXT
    from tests._dialogs import all_asked, forget_asked
    from tests._fixtures import TYPED_MODEL
    _a_launch_before(store, tmp_path, monkeypatch)
    window, _home = _home_of_last_time(tmp_path)
    inference = window.part("inference")
    first = inference.config_panel
    forget_asked()
    assert first.apply_quietly(TYPED_MODEL, {"sets": (), "learned": False}) is False
    assert [(one.title, one.sentence, one.beneath) for one in all_asked()] == [(
        "Check your inputs", NOTHING_TO_READ_TEXT, fields.fix_sentence("learned", here="model"))], all_asked()
    assert inference.session.draft is None
    first.experiment_choice.setCurrentIndex(first.experiment_choice.findData("largest"))
    assert first.apply_quietly("OWN_GONE", {"chi_mode": False}) is False
    assert (first.model_combo.currentText(), first.experiment_choice.currentData(), inference.session.draft) == (
        TYPED_MODEL, "largest", None)
    forget_asked()
    gone = tmp_path / "units of a rig since moved.txt"
    assert first.apply_quietly("HOPF", {"chi_mode": False, "units_override": str(gone)}) is False
    said = [(one.title, one.sentence.startswith(f"The units file {gone.name} cannot be read: ")) for one in all_asked()]
    assert said == [("Check your inputs", True)], all_asked()
    assert inference.session.draft is None
    loaded = []
    monkeypatch.setattr(inference.tsnpe_panel, "load_observation", lambda ident: loaded.append(ident) or True)
    inference.load_chain("NADROWSKI", {"chi_mode": False}, None, None, observation="o1")
    assert loaded == [], "an observation was loaded with no posterior loaded before it"


def test_a_press_by_code_with_no_model_of_last_time_builds_nothing(store, tmp_path):
    """Asked for by code with no model read from last time, "Continue with these" builds nothing and loads nothing."""
    window, home = _home_of_last_time(tmp_path)
    window._action("continue_with_these")
    assert "inference" not in window.built_parts() and not controller().is_live()


# ══ Home: what was in use last time ══
#: Home's sentence for what ``_a_launch_before`` leaves, without the plan, and its last words.
_LAST_TIME = ("Last time: the model HAIRBUNDLEGATINGSPRING3D, the experiment development, the bounds file master.txt, "
              "the prior typed_prior, the posterior zz_sets")
_UNTIL_PRESSED = ". Nothing is loaded until you press the button."
#: A plan last used with the typed model: the hand-made features beside the generic numbers, no learned part, units
#: typed, another bounds file than the one in use last time, and a setting of each later step that differs from its
#: usual value.
_ZZ_LAST = ("# Model and options\nsets = generic features\nlearned = off\nunits = nm ms pN kHz\n\n"
            "# Prior\nbounds = master_tier1.txt\nnum_iterations = 40\n\n"
            "# Training\nnum_runs = 7000\nhidden_features = 192\n")


def _press_continue(window, home) -> None:
    """Home's "Continue with these" pressed, and the event loop turned until the chain of loads it starts has ended and
    a few turns more."""
    from PySide6.QtCore import QTimer
    app = qt_app()
    assert home.next_button.text() == "&Continue with these", home.next_button.text()
    home.next_button.click()
    inference = window.part("inference")
    turn_until(app, lambda: inference.loads is not None and not inference.loads.is_going() and not controller().is_live())
    for _ in range(3):
        done = []
        QTimer.singleShot(0, lambda: done.append(True))
        turn_until(app, lambda: bool(done))


def test_nothing_is_loaded_before_the_press(store, tmp_path, monkeypatch, typed_listed):
    """A launch with what was in use last time remembered: Home names it and offers one press, and nothing is applied,
    loaded or started before that press. The launch asks the card nothing and starts no program; Parameter inference,
    opened, holds nothing, "Prior" reading "In use: nothing yet."; and Home, opened again, offers the same."""
    from core.gui.run.controller import RunController
    from core.gui.screens.inference_screen import InferenceScreen
    held = _a_launch_before(store, tmp_path, monkeypatch, plan=_ZZ_LAST)
    calls = _card_and_programs(monkeypatch)
    chains, started = [], []
    monkeypatch.setattr(InferenceScreen, "load_chain", lambda self, *args, **kwargs: chains.append(args))
    monkeypatch.setattr(RunController, "dispatch", lambda self, *args, **kwargs: started.append(args) or False)
    window, home = _home_of_last_time(tmp_path)
    assert (home.next_heading.label.text(), home._next_sentence.plain_text(), home.next_button.text()) == (
        "Next: continue with what was in use last time", f"{_LAST_TIME}, the plan zz_last{_UNTIL_PRESSED}",
        "&Continue with these")
    assert calls == [] and "inference" not in window.built_parts()
    window.go_to("inference", "prior")
    inference = window.part("inference")
    prior = inference.prior_panel
    assert prior.in_use.line.text() == "In use: nothing yet."
    assert (inference.session.draft, inference.session.inf_prior, inference.session.posterior) == (None, None, None)
    assert inference.plan_source is None and prior.prior_picker.key() == held.sets_prior
    window.go_to("home")
    assert home.next_button.text() == "&Continue with these"
    assert (chains, started) == ([], []), "something was loaded or started before the press"


def test_one_press_applies_step_one_and_loads_the_prior_and_the_posterior(store, tmp_path, monkeypatch, typed_listed):
    """One press applies step 1 with the model and the experiment of last time, selects the bounds file, and loads the
    prior and then the posterior, each by its own step's load: the configuration in use is the one the Prior step built
    on the bounds file, the prior and the posterior the records of last time. A load writes no history, leaves nothing
    to acknowledge, and Home shows the real next step. What comes into use is remembered as it comes, as the press
    writes it, over what was written otherwise before. With no plan, step 1's list of plans shows none."""
    from pathlib import Path
    from core.gui import remembered, settings
    from tests._fixtures import TYPED_MODEL
    folder = TYPED_MODEL.lower()
    held = _a_launch_before(store, tmp_path, monkeypatch, **{
        remembered.EXPERIMENT_KEY: "development", remembered.LAST_USED_KEY.format(folder): "zz_stale"})
    prior_load, posterior_load = _the_loads(monkeypatch, store, held, sets=True)
    window, home = _home_of_last_time(tmp_path)
    assert home._next_sentence.plain_text() == f"{_LAST_TIME}{_UNTIL_PRESSED}"
    _press_continue(window, home)
    inference = window.part("inference")
    session = inference.session
    assert (session.draft.model, session.draft.experiment) == (TYPED_MODEL, "development")
    assert session.inf_prior.id == held.sets_prior and session.posterior.id == held.sets_posterior
    assert Path(session.cfg.sources["bounds"]).name == "master.txt" and session.cfg.model == TYPED_MODEL
    (read_from, cfg, ref), _kwargs = prior_load.calls[0]
    assert (read_from is store, cfg is session.cfg, ref, len(prior_load.calls)) == (True, True, held.sets_prior, 1)
    (cfg, prior, ref, train), kwargs = posterior_load.calls[0]
    assert (cfg is session.cfg, prior is session.inf_prior, ref, train) == (True, True, held.sets_posterior, False)
    assert len(posterior_load.calls) == 1
    status = controller().status
    assert (status.live, status.unacknowledged_end, status.state) == (False, False, "idle"), status
    assert not (tmp_path / "runs").exists() or list((tmp_path / "runs").iterdir()) == [], "a load wrote a history"
    assert (home.next_heading.label.text(), home._next_sentence.plain_text(), home.next_button.text()) == (
        "Next: check the posterior", "0 of 3 deciding checks passed; 3 do not apply to this posterior",
        "&Open Checks")
    first = inference.config_panel
    assert (first.plan_choice.currentText(), first.form.rows["plan"].line.words, first.fill_button.text()) == (
        "No plan", "", "Return the forms to the usual values")
    qs = settings.settings()
    assert {key: settings.get_str(qs, key, "") for key in (
        remembered.SETS_MODEL_KEY, remembered.EXPERIMENT_KEY, remembered.SETS_BOUNDS_KEY, remembered.SETS_PRIOR_KEY,
        remembered.POSTERIOR_KEY, remembered.LAST_USED_KEY.format(folder), "inference_prior/bounds",
        "inference_prior/bounds_model", "inference_prior/prior")} == {
        remembered.SETS_MODEL_KEY: TYPED_MODEL, remembered.EXPERIMENT_KEY: "development",
        remembered.SETS_BOUNDS_KEY: "master.txt", remembered.SETS_PRIOR_KEY: held.sets_prior,
        remembered.POSTERIOR_KEY: held.sets_posterior, remembered.LAST_USED_KEY.format(folder): "",
        "inference_prior/bounds": "", "inference_prior/bounds_model": "", "inference_prior/prior": ""}


def test_continue_with_these_brings_back_the_observation(store, tmp_path, monkeypatch, typed_listed):
    """The observation that came into use last time, while the posterior of last time stands, is named last in Home's
    sentence, and the one press loads it after the posterior, as the chain's third link: the narrowing round's own load
    of it on the configuration in use, a run that only loads and writes no history, which puts it in use. One its load
    would refuse is not named, and nothing loads it: one of today's design, recorded for another model, or over the
    parameters in another order; nor one with no posterior of last time standing."""
    import json
    from core.artifacts import ArtifactStore
    from core.artifacts.store import MANIFEST
    from core.gui import remembered
    from core.gui.panels.inference.tsnpe_tab import TSNPEPanel
    from tests._fixtures import typed_cfg, write_observation
    observed = write_observation(store, typed_cfg(), name="cell_b", mode="sets")
    held = _a_launch_before(store, tmp_path, monkeypatch, **{remembered.SETS_OBSERVATION_KEY: observed})
    _the_loads(monkeypatch, store, held, sets=True)
    loaded = []
    monkeypatch.setattr(ArtifactStore, "load_observation", lambda _store, cfg, ref: loaded.append((cfg, ref)) or (
        SimpleNamespace(kind="observation", id=ref, name="cell_b", manifest=None)))
    window, home = _home_of_last_time(tmp_path)
    assert home._next_sentence.plain_text() == f"{_LAST_TIME}, the observation cell_b{_UNTIL_PRESSED}"
    _press_continue(window, home)
    inference = window.part("inference")
    assert inference.loads.why == "" and [ref for _cfg, ref in loaded] == [observed], (inference.loads.why, loaded)
    assert loaded[0][0] is inference.session.cfg and inference.session.observation.id == observed
    spec = TSNPEPanel.run_spec(inference.tsnpe_panel, ArtifactStore.load_observation, store, None, observed)
    assert (spec.word, spec.loads_only, spec.keeps_files) == ("Observation load", True, False)
    assert not (tmp_path / "runs").exists() or list((tmp_path / "runs").iterdir()) == [], "a load wrote a history"
    other = write_observation(store, typed_cfg(), name="cell_c", mode="spontaneous")
    remembered.put(remembered.SETS_OBSERVATION_KEY, other)
    assert remembered.remembered_picks(store=store).observation is None
    for name, change in (("cell_d", lambda config: config.update(model="HOPF")),
                         ("cell_e", lambda config: config.update(param_keys=config["param_keys"][::-1]))):
        ident = write_observation(store, typed_cfg(), name=name, mode="sets")
        path = store.path("observation", ident) / MANIFEST
        manifest = json.loads(path.read_text(encoding="utf-8"))
        change(manifest["config"])
        path.write_bytes(json.dumps(manifest).encode("utf-8"))
        remembered.put(remembered.SETS_OBSERVATION_KEY, ident)
        assert remembered.remembered_picks(store=store).observation is None, name
    remembered.put(remembered.SETS_OBSERVATION_KEY, observed)
    assert remembered.remembered_picks(store=store).observation == observed
    store.delete("posterior", held.sets_posterior, force=True)
    picks = remembered.remembered_picks(store=store)
    assert (picks.prior, picks.posterior, picks.observation) == (held.sets_prior, None, None), picks


def test_continue_with_these_takes_the_prior_the_twins_screen_made(store, tmp_path, monkeypatch, typed_listed):
    """The prior of last time made as the Prior step builds one for the typed model, by the prior stage run for its twin
    over the box of the twin's file, is no prior of another model: Home names it, and the one press goes through step 2,
    which loads it as the typed model's set training takes it, and on to the posterior trained from it."""
    from matplotlib import pyplot as plt
    from core import cli, config, orchestrator
    from core.gui import remembered
    from core.SBI import set_records
    from tests._fixtures import _tiny_nadrowski_gen_prior, set_posterior_record, typed_cfg
    monkeypatch.setattr(orchestrator.pipeline, "gen_prior", _tiny_nadrowski_gen_prior)
    monkeypatch.setattr(cli, "detect_device", config.cpu_device)
    typed = typed_cfg()
    twins = orchestrator.build_prior(set_records.twin_config(typed), None, True, name="twins_prior", store=store,
                                     fig_sink=lambda _title, fig: plt.close(fig), num_iterations=1,
                                     stability_units=25).id
    trained = set_posterior_record(store, typed, prior=twins, name="zz_twins", prior_model="NADROWSKI").id
    held = _a_launch_before(store, tmp_path, monkeypatch, **{remembered.SETS_PRIOR_KEY: twins,
                                                             remembered.SETS_POSTERIOR_KEY: trained})
    assert remembered.remembered_picks(store=store).prior == twins
    posterior_load = StandIn(word="Posterior load")
    posterior_load.release(SimpleNamespace(kind="posterior", id=trained, name="zz_twins",
                                           manifest=store.get("posterior", trained),
                                           posterior=SimpleNamespace(truncation=None)))
    monkeypatch.setattr(orchestrator, "build_posterior", posterior_load)
    window, home = _home_of_last_time(tmp_path)
    assert "twins_prior" in home._next_sentence.plain_text(), home._next_sentence.plain_text()
    _press_continue(window, home)
    inference = window.part("inference")
    session = inference.session
    assert inference.loads.why == "", inference.loads.why
    assert (session.inf_prior.id, session.inf_prior.manifest.config["model"]) == (twins, "NADROWSKI")
    assert session.cfg.model == "HAIRBUNDLEGATINGSPRING3D" and session.posterior.id == trained
    assert held.sets_prior != twins


@pytest.mark.parametrize("plan", [None, _ZZ_LAST], ids=["no plan", "a plan"])
def test_the_remembered_experiment_is_passed_and_every_other_option_is_usual_or_the_plans(plan, store, tmp_path,
                                                                                          monkeypatch, typed_listed):
    """Step 1 is applied with the experiment of last time, and every other setting at its usual value, or at the plan's
    when a plan was last used, whatever step 1's form held before the press. The plan's other steps are filled, but for
    the batches, which were remembered and are kept."""
    from core.gui import remembered
    from core.gui.session import HYBRID
    held = _a_launch_before(store, tmp_path, monkeypatch, plan=plan, **{remembered.NUM_RUNS_KEY: "6000"})
    _the_loads(monkeypatch, store, held, sets=True)
    window, home = _home_of_last_time(tmp_path)
    inference = window.part("inference")
    first = inference.config_panel
    first.experiment_choice.setCurrentIndex(first.experiment_choice.findData("largest"))
    first.sets_choice.features_box.setChecked(True)
    first.sets_choice.learned_box.setChecked(False)
    first.units_choice.setCurrentIndex(first.units_choice.findData("typed"))
    first.units_text.setText("kHz ms nm pN")
    choose(monkeypatch, words="Continue with these")
    _press_continue(window, home)
    assert [one.title for one in all_asked()] == ["Continue with these?"], all_asked()
    draft = inference.session.draft
    assert draft.experiment == "development"
    if plan is None:
        assert (draft.sets, draft.learned, draft.units_override, inference.plan_source) == (HYBRID, True, None, None)
        assert inference.posterior_panel.form.rows["num_runs"].value() == 6000
        return
    assert (draft.sets, draft.learned, draft.units_override, inference.plan_source.name) == (
        (("generic", None), ("features", None)), False, ("nm", "ms", "pN", "kHz"), "zz_last")
    assert inference.prior_panel.form.rows["num_iterations"].value() == 40
    training = inference.posterior_panel.form.rows
    assert (training["num_runs"].value(), training["hidden_features"].value()) == (6000, 192)
    assert training["num_runs"].origin.text().replace("\u200b", "") == "changed from the plan"


@pytest.mark.parametrize("bounds", ["master.txt", None], ids=["a bounds file of last time", "none"])
def test_the_plans_values_its_waiting_bounds_file_and_its_line_survive_the_press(bounds, store, tmp_path, monkeypatch,
                                                                                 typed_listed):
    """Step 1's form shows another model than last time's as the press comes: the model of last time is put on the form
    first, which lets any plan in use go, and only then is the plan filled, so that its values, its bounds file and its
    line stand after the press, the form shows the model applied with nothing to apply, and step 1's list of plans
    stands on the plan as a fill from it leaves it. The bounds file of last time is selected over the plan's, which
    reads as changed from the plan; with none of last time, the plan's own file is selected once step 1 is applied, and
    no prior is loaded."""
    from core.gui import remembered
    from tests._fixtures import TYPED_MODEL
    hopf_listed(monkeypatch)
    held = _a_launch_before(store, tmp_path, monkeypatch, plan=_ZZ_LAST, **{remembered.SETS_BOUNDS_KEY: bounds})
    prior_load, _posterior_load = _the_loads(monkeypatch, store, held, sets=True)
    window, home = _home_of_last_time(tmp_path)
    inference = window.part("inference")
    inference.config_panel.model_combo.setCurrentText("HOPF")
    choose(monkeypatch, words="Continue with these")
    _press_continue(window, home)
    assert all_asked()[-1].items[0] == f"Model: Hopf becomes {TYPED_MODEL}", all_asked()[-1].items
    prior = inference.prior_panel
    assert inference.plan_source.name == "zz_last" and inference.session.draft.model == TYPED_MODEL
    assert inference.prior_panel.form.rows["num_iterations"].value() == 40
    origin = prior.form.rows["bounds"].origin.text().replace("\u200b", "")
    if bounds is None:
        assert (prior.bounds_picker.key(), origin, prior_load.calls) == ("master_tier1.txt", "from plan zz_last", [])
        assert prior.plan_line.text().replace("\u200b", "") == "Plan: zz_last"
    else:
        assert (prior.bounds_picker.key(), origin) == ("master.txt", "changed from the plan"), origin
        assert prior.plan_line.text().replace("\u200b", "") == "Plan: zz_last, 1 change"
    assert inference.config_panel.plan_line.text().replace("\u200b", "") == "Plan: zz_last"
    first = inference.config_panel
    assert (first.model_combo.currentText(), first.nothing_to_apply()) == (TYPED_MODEL, True)
    assert (first.plan_choice.currentData(), first.form.rows["plan"].line.words, first.fill_button.text()) == (
        "zz_last", "", "Fill the forms from this plan")


def test_the_plan_in_use_after_the_press_holds_its_files_hash_and_the_moment_of_the_fill(store, tmp_path,
                                                                                         monkeypatch, typed_listed):
    """The press fills the plan last used: the plan in use holds that file's own hash, as the press read it, and the
    moment of the fill on the window's clock, as a fill from step 1's button does."""
    import hashlib
    held = _a_launch_before(store, tmp_path, monkeypatch, plan=_ZZ_LAST)
    _the_loads(monkeypatch, store, held, sets=True)
    window, home = _home_of_last_time(tmp_path)
    _press_continue(window, home)
    source = window.part("inference").plan_source
    assert (source.name, source.sha256, source.at) == (
        "zz_last", hashlib.sha256(_ZZ_LAST.encode("utf-8")).hexdigest(), controller().now()), source


def test_one_press_with_another_model_last_time_fills_its_own_plan(store, tmp_path, monkeypatch, typed_listed):
    """Hopf in use last time, listed as a model a training on sets of recordings trains, with the plan last used with
    it, which names a bounds file of Hopf's own: the press reads that plan from Hopf's own folder of plans, checked
    against Hopf's own folder of bounds files, and fills it, step 2's list on that file, and applies step 1 with
    Hopf."""
    from core.gui import plans as window_plans
    from core.gui import remembered
    from tests._fixtures import _nad_cfg, _prior_artifact
    hopf_listed(monkeypatch)
    _prior_artifact(store, _nad_cfg(), name="zz_made")
    root = tmp_path / "plans"
    monkeypatch.setattr(window_plans, "PLAN_FOLDER", root)
    folder = window_plans.model_folder(root, "HOPF")
    folder.mkdir(parents=True)
    (folder / "zz_hopf.txt").write_bytes(b"# Prior\nbounds = cell.txt\n# Training\nnum_runs = 7000\n")
    remembered.put_many([(remembered.SETS_MODEL_KEY, "HOPF"), (remembered.EXPERIMENT_KEY, "development"),
                         (remembered.LAST_USED_KEY.format("hopf"), "zz_hopf")])
    window, home = _home_of_last_time(tmp_path)
    assert home._next_sentence.plain_text() == (
        "Last time: the model Hopf, the experiment development, the plan zz_hopf. Nothing is loaded until you press "
        "the button.")
    _press_continue(window, home)
    inference = window.part("inference")
    assert (inference.session.draft.model, inference.plan_source.name) == ("HOPF", "zz_hopf")
    assert inference.posterior_panel.form.rows["num_runs"].value() == 7000
    assert inference.prior_panel.bounds_picker.key() == "cell.txt", "Hopf's own bounds file was not filled"


@pytest.mark.parametrize("failing", ["prior", "posterior"])
def test_a_load_that_fails_ends_the_chain_and_that_step_is_homes_next(failing, store, tmp_path, monkeypatch,
                                                                      typed_listed):
    """A load that fails ends the chain: what came before stays in use, the failure is told in the shared question, a
    load leaves nothing to acknowledge, and Home's next step is the step whose load failed."""
    from tests._dialogs import all_asked, forget_asked
    from tests._fixtures import TYPED_MODEL
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held, release=False)
    loaded, _trained = _records_of(store, held, sets=True)
    if failing == "prior":
        prior_load.fail(OSError("prior.pt cannot be read"))
    else:
        prior_load.release(loaded)
        posterior_load.fail(OSError("posterior.pt cannot be read"))
    window, home = _home_of_last_time(tmp_path)
    forget_asked()
    _press_continue(window, home)
    session = window.part("inference").session
    assert session.draft.model == TYPED_MODEL and session.posterior is None
    assert [(one.title, one.sentence) for one in all_asked()] == [("Error", f"{failing}.pt cannot be read")]
    assert not controller().status.unacknowledged_end
    if failing == "prior":
        assert session.inf_prior is None and posterior_load.calls == []
        assert home.next_heading.label.text() == "Next: build or load a prior"
    else:
        assert session.inf_prior.id == held.sets_prior
        assert home.next_heading.label.text() == "Next: start a training"


@pytest.mark.parametrize("when", ["before Home reads", "between Home's reading and the press"])
@pytest.mark.parametrize("cause", ["gone", "a problem"])
def test_a_plan_gone_or_with_problems_is_left_out_and_the_press_goes_on(cause, when, store, tmp_path, monkeypatch,
                                                                        typed_listed):
    """A plan whose file is gone, or has a problem, when Home reads is not named; one that goes, or breaks, between Home's
    reading and the press is read again at the press: either way it is not filled, and the rest goes on."""
    held = _a_launch_before(store, tmp_path, monkeypatch, plan=_ZZ_LAST)
    _the_loads(monkeypatch, store, held, sets=True)
    plan = held.folder / "zz_last.txt"

    def spoil() -> None:
        if cause == "gone":
            plan.unlink()
        else:
            plan.write_bytes(b"# Training\nnum_runs = many\n")

    if when == "before Home reads":
        spoil()
    window, home = _home_of_last_time(tmp_path)
    named = "" if when == "before Home reads" else ", the plan zz_last"
    assert home._next_sentence.plain_text() == f"{_LAST_TIME}{named}{_UNTIL_PRESSED}"
    if when != "before Home reads":
        spoil()
    _press_continue(window, home)
    inference = window.part("inference")
    assert inference.plan_source is None and inference.session.posterior.id == held.sets_posterior
    assert inference.prior_panel.form.rows["num_iterations"].value() != 40
    assert home.next_heading.label.text() == "Next: check the posterior"


def test_the_person_stays_on_home_through_the_first_press(store, tmp_path, monkeypatch, typed_listed):
    """The first press builds Parameter inference with Home in sight, under the wait cursor, which is gone once the press
    returns; Home stays in sight through every load, the keyboard on its main button, the rail's foot saying each
    load, once a load; and the first opening of Parameter inference afterwards opens at the step in hand."""
    from PySide6.QtCore import Qt
    from core.gui.screens.inference_screen import InferenceScreen
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held, sets=True)
    window, home = _home_of_last_time(tmp_path)
    home.next_button.setFocus(Qt.TabFocusReason)
    under, places, feet = [], [], []
    real = InferenceScreen.continue_with

    def continue_with(self, picks):
        cursor = QApplication.overrideCursor()
        under.append(None if cursor is None else cursor.shape())
        return real(self, picks)

    monkeypatch.setattr(InferenceScreen, "continue_with", continue_with)
    controller().status_changed.connect(home_watch := (lambda status: (places.append(window.current_place()),
                                                                        feet.append(status.state_word))))
    try:
        _press_continue(window, home)
    finally:
        controller().status_changed.disconnect(home_watch)
    assert under == [Qt.WaitCursor] and QApplication.overrideCursor() is None
    assert set(places) == {("home", None)} and feet.count("loading") == 2, (places, feet)
    assert window.current_place() == ("home", None) and window.focusWidget() is home.next_button
    assert window._inference_opened is False
    window.go_to("inference")
    assert window.current_place() == ("inference", "checks")


def test_a_double_click_on_continue_with_these_does_what_one_click_does(store, tmp_path, monkeypatch, typed_listed):
    """A double-click on "Continue with these", as Windows sends one (a press, a release, then a double-click and a
    release), presses it once: its second click does not press the button Home has drawn again by then, "Go to the
    run" while the prior loads, and the person stays on Home while the chain goes. A click made after it presses that
    button as one click does."""
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held, release=False)
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    button = home.next_button
    inside = QPointF(button.rect().center())

    def mouse(*kinds) -> None:
        for kind in kinds:
            held_down = Qt.NoButton if kind == QEvent.MouseButtonRelease else Qt.LeftButton
            QApplication.sendEvent(button, QMouseEvent(kind, inside, QPointF(button.mapToGlobal(inside.toPoint())),
                                                       Qt.LeftButton, held_down, Qt.NoModifier))

    assert button.text() == "&Continue with these"
    mouse(QEvent.MouseButtonPress, QEvent.MouseButtonRelease, QEvent.MouseButtonDblClick, QEvent.MouseButtonRelease)
    turn_until(app, prior_load.started.is_set)
    inference = window.part("inference")
    assert (window.current_place(), button.text(), inference.loads.is_going()) == (
        ("home", None), "&Go to the run", True)
    mouse(QEvent.MouseButtonPress, QEvent.MouseButtonRelease)
    assert window.current_place() == ("inference", "prior")
    made, trained = _records_of(store, held, sets=True)
    prior_load.release(made)
    turn_until(app, posterior_load.started.is_set)
    posterior_load.release(trained)
    turn_until(app, lambda: not inference.loads.is_going() and not controller().is_live())
    assert (inference.loads.why, len(prior_load.calls), len(posterior_load.calls)) == ("", 1, 1)


def test_home_reads_the_picks_once_until_something_changes(store, tmp_path, monkeypatch, typed_listed):
    """Home reads what was in use last time once, as it is built, and again only after a run has ended, as it is opened
    with no run live, when the store changes, and when a chain of loads has ended: never at a change of the run's
    status, and not when it is opened during a run, which keeps the last reading and reads no plan and no record's
    manifest for it. The readings of a run are counted during the run alone: their stand-ins answer as a card would,
    and the press after the run makes the Prior step's configuration on the device the computer really has. With a
    kept training in the store, Home opened during the run reads neither the kept trainings, nor the run history, nor a
    simulation set for what it offers."""
    from core.gui import remembered
    from core.gui.run.model import RunSpec
    from tests._fixtures import readings_of_a_run
    app = qt_app()
    held = _a_launch_before(store, tmp_path, monkeypatch, plan=_ZZ_LAST)
    _the_loads(monkeypatch, store, held, sets=True)
    _a_kept_training(store, held, set_whole=False)            # in the store, offered by no button
    reads, real = [], remembered.remembered_picks
    monkeypatch.setattr(remembered, "remembered_picks",
                        lambda **kwargs: (reads.append("picks"), real(**kwargs))[1])
    window, home = _home_of_last_time(tmp_path)
    runner = build_run_host()
    assert reads == ["picks"]
    elsewhere = RunSpec("Training", ("inference", "infer"), stop_button="Stop the run…")
    with running(runner, spec=elsewhere) as stand_in, pytest.MonkeyPatch.context() as during:
        calls = readings_of_a_run(during)
        stand_in.say("a line of the run")
        window.go_to("records")
        window.go_to("home")
        assert reads == ["picks"] and home.next_button.text() == "&Go to the run"
        assert not {"read_checked", "taken", "a record's manifest", "kept_fits", "runs_of", "peek"} & set(calls), calls
        window._action("continue_with_these")
        assert "inference" not in window.built_parts(), "a press by code during a run built Parameter inference"
    turn_until(app, lambda: not controller().is_live())
    assert reads == ["picks", "picks"], reads
    controller().acknowledge(controller().status.run)
    assert reads == ["picks", "picks"], "Home read what was in use last time at a change of the run's status"
    window._store_changed()
    window.go_to("inference", "infer")
    window.go_to("home")
    assert reads == ["picks"] * 4, reads
    _press_continue(window, home)
    assert reads == ["picks"] * 6, reads
    assert home.next_heading.label.text() == "Next: check the posterior"


@pytest.mark.parametrize("why", ["the prior deleted since Home read", "the posterior deleted during the prior's load",
                                 "a narrowed posterior answered Cancel", "a narrowed posterior answered Load"])
def test_a_link_that_does_not_start_leaves_home_on_its_step(why, store, tmp_path, monkeypatch, typed_listed):
    """A load that starts no run ends the chain, and what came before stays: a prior deleted since Home read it is no
    longer in the Prior step's list; a posterior deleted while the prior loads is no longer in the Training step's; a
    posterior from a narrowing round asks its question over Home, inside its link, and "Cancel" starts nothing. Home's
    next step is that step's, and the step says why it waits."""
    from tests._dialogs import all_asked, choose, forget_asked
    narrowed = why.startswith("a narrowed")
    held = _a_launch_before(store, tmp_path, monkeypatch, narrowed=narrowed)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held, sets=True,
                                            release=why != "the posterior deleted during the prior's load")
    window, home = _home_of_last_time(tmp_path)
    forget_asked()
    if why == "the prior deleted since Home read":
        for ident in (held.sets_prior, held.prior):
            store.delete("prior", ident, force=True)
    elif why == "a narrowed posterior answered Load":
        choose(monkeypatch, words="Load this posterior")
    app = qt_app()
    if why == "the posterior deleted during the prior's load":
        home.next_button.click()
        turn_until(app, prior_load.started.is_set)
        made = _records_of(store, held, sets=True)[0]
        for ident in (held.sets_posterior, held.posterior):
            store.delete("posterior", ident)
        prior_load.release(made)
        inference = window.part("inference")
        turn_until(app, lambda: not inference.loads.is_going() and not controller().is_live())
        window.go_to("inference", "infer")
        window.go_to("home")
    else:
        _press_continue(window, home)
    inference = window.part("inference")
    session = inference.session
    heading = home.next_heading.label.text()

    def said(page):
        return [row.sentence.plain_text() for row in page.foot.facts.rows()]

    if why == "the prior deleted since Home read":
        assert (session.inf_prior, prior_load.calls, heading) == (None, [], "Next: build or load a prior")
        assert "Error. No prior is saved yet: build one with 'Build a new prior instead…'." in said(
            inference.prior_panel), said(inference.prior_panel)
    elif why == "a narrowed posterior answered Load":
        assert session.posterior.id == held.sets_posterior
        assert all_asked()[-1].title == "Load a posterior from a narrowing round?"
    else:
        assert session.inf_prior.id == held.sets_prior and session.posterior is None and posterior_load.calls == []
        assert heading == "Next: start a training", heading
        if why == "the posterior deleted during the prior's load":
            assert ("Error. No posterior is saved yet: start a training with 'Set up a training instead…'." in
                    said(inference.posterior_panel)), said(inference.posterior_panel)
        if narrowed:
            assert all_asked()[-1].title == "Load a posterior from a narrowing round?", all_asked()


@pytest.mark.parametrize("plan", [None, _ZZ_LAST], ids=["no plan", "a plan"])
def test_what_was_typed_before_the_press_is_what_the_press_sets(plan, store, tmp_path, monkeypatch, typed_listed):
    """The press asks first, naming each value a person typed on the forms before it and did not apply that it would
    set to another; answered, what was typed is set as the press sets it: on step 1 every setting is put back to its
    usual value, or the plan's; on steps 2 and 3, with a plan, every setting the plan holds takes its value and every
    other, one the plan does not hold among them, its usual one, and with none they stay as typed and are not named. A
    value put back from last time and not touched since is kept, with a plan or without, and is not named."""
    from core.gui import remembered
    held = _a_launch_before(store, tmp_path, monkeypatch, plan=plan, **{remembered.NUM_RUNS_KEY: "6000"})
    _the_loads(monkeypatch, store, held, sets=True)
    window, home = _home_of_last_time(tmp_path)
    inference = window.part("inference")
    first, prior, training = inference.config_panel, inference.prior_panel, inference.posterior_panel
    first.sets_choice.features_box.setChecked(True)
    prior.form.rows["num_iterations"].set_value(45)
    usual_sets = prior.form.rows["max_sets"].usual()
    prior.form.rows["max_sets"].set_value(usual_sets - 25000)
    training.form.rows["hidden_features"].set_value(128)
    choose(monkeypatch, words="Continue with these")
    _press_continue(window, home)
    named = all_asked()[-1].items
    if plan is None:
        assert named == ("Statistic sets: the generic numbers and today's hand-made features becomes the generic "
                         "numbers",), named
    else:                                               # the network width typed is its usual value: no choice
        assert named == ("Sweep rounds: 45 becomes 40", f"Stable sets to collect: {usual_sets - 25000:,} becomes "
                         f"{usual_sets:,}"), named
    draft = inference.session.draft
    typed = ((draft.sets, draft.learned), prior.form.rows["num_iterations"].value(),
             prior.form.rows["max_sets"].value(), training.form.rows["hidden_features"].value(),
             training.form.rows["num_runs"].value())
    if plan is None:
        from core.gui.session import HYBRID
        assert typed == ((HYBRID, True), 45, usual_sets - 25000, 128, 6000), typed
    else:
        assert typed == (((("generic", None), ("features", None)), False), 40, usual_sets, 192, 6000), typed


def test_an_error_inside_the_press_goes_where_every_error_goes(store, tmp_path, monkeypatch, typed_listed):
    """An error raised inside the press goes to the program's last resort, as every error does, and the wait cursor goes
    with the press."""
    import sys
    from core.gui.screens.inference_screen import InferenceScreen
    _a_launch_before(store, tmp_path, monkeypatch)
    window, home = _home_of_last_time(tmp_path)
    shown = []
    monkeypatch.setattr(sys, "excepthook", lambda kind, error, trace: shown.append((kind, str(error))))

    def raises(self, picks):
        raise RuntimeError("the forms could not be filled")

    monkeypatch.setattr(InferenceScreen, "continue_with", raises)
    home.next_button.click()
    assert shown == [(RuntimeError, "the forms could not be filled")], shown
    assert QApplication.overrideCursor() is None and not controller().is_live()


def test_the_first_time_page_stands_before_what_was_in_use_last_time(store, tmp_path, monkeypatch, typed_listed):
    """A model applied last time and nothing made since, no record and no run: Home opens on its first-time page, its four
    choices, and offers no "Continue with these"; with one record made, it offers it."""
    from core.gui import remembered
    from tests._fixtures import TYPED_MODEL, _nad_cfg, _prior_artifact
    remembered.put_many([(remembered.SETS_MODEL_KEY, TYPED_MODEL), (remembered.EXPERIMENT_KEY, "largest")])
    window, home = _home_of_last_time(tmp_path)
    assert home.is_first_time() and not home._next_block.isVisibleTo(home)
    _prior_artifact(store, _nad_cfg(), name="zz_made")
    window.go_to("inference", "infer")
    window.go_to("home")
    assert not home.is_first_time() and home.next_button.text() == "&Continue with these"
    assert home._next_sentence.plain_text() == (
        "Last time: the model HAIRBUNDLEGATINGSPRING3D, the experiment largest. Nothing is loaded until you press the "
        "button.")


# ── after a reopening: Continue and Resume ──
_REOPENED = "20261003T030211-training"
#: The rows of the Training page a failed training's history holds, each off its usual value.
_HISTORY_ROWS = ({"name": "num_runs", "value": 7_000}, {"name": "hidden_features", "value": 64},
                 {"name": "learning_rate", "value": "1,5e-3"}, {"name": "max_num_epochs", "value": None})


def _a_failed_training(store, tmp_path, held, *, batches=236, outcome="failed", acknowledged=True, rows=_HISTORY_ROWS,
                       settings=True, kept=None, handed=None, folder=None, ident=_REOPENED, day=3, stage=None,
                       passes=None):
    """A training of the records folder in use that ended ``outcome`` at 09:00 on ``day`` October, in ``stage`` when
    one is handed, its history in the test's folder of runs and its simulation set in the test's store holding
    ``batches`` of its 10,000, or the set ``folder`` when one is handed, named as the run's own line names it, by its
    whole path; its settings those the Training page hands (Nadrowski, its options, master.txt, the prior of ``held``,
    its name and note and ``rows``, each of ``handed`` replacing its own), or none (``settings=False``), as a history
    written before they were kept; ``kept`` the kept training it names, kept up to the epoch ``passes`` when one is
    handed."""
    from tests._fixtures import write_history, write_simulation_set
    if folder is None:
        folder = write_simulation_set(store.kind_dir("simulation"), {"reopened": "continue"}, batches,
                                      complete=batches >= 10_000)
    given = {"model": "NADROWSKI", "chi_mode": False,
             "options": {"chi_mode": False, "reparam_rotate": False, "units_override": None},
             "bounds": "master.txt", "prior": held.prior, "resume": "auto", "name": "retrain_3", "note": "a note",
             "rows": [{"step": "training", "label": "", "origin": "", "plan": None, "usual": None, **row}
                      for row in rows], **(handed or {})}
    return write_history(tmp_path / "runs", id=ident, word="Training", name="retrain_3",
                         place=["inference", "training"], records_root=str(store.root), started=_at(day, 3, 2, 11),
                         ended=_at(day, 9, 0), outcome=outcome, acknowledged=acknowledged, stage=stage,
                         simulation_set={"folder": str(folder), "batches": 10_000, "at_start": 0, "at_end": 5},
                         settings=given if settings else None,
                         fit=None if kept is None else {"kept_id": kept, **({"passes": passes} if passes else {})})


def _a_kept_training(store, held, *, name="retrain_3", passes=7, stopped="on_purpose", cfg=None, config=None,
                     identity=None, set_whole=True, region=None, batches=4, saved_at=None, parents=None):
    """A kept training of ``held``'s prior written as the training stage writes one: its record's configuration block
    and inputs those of ``cfg`` (Nadrowski on master.txt, the processor, unless one is handed) with the fit's settings,
    an identity whose code, constants and libraries are this process's, on a simulation set of its ``batches``, whole
    unless ``set_whole`` is False, last saved at ``saved_at`` (now for None); ``config`` and ``identity`` change what
    they name; a narrowing round's with a ``region``, ``parents`` naming its parent posterior and its observation. Its
    id."""
    from core.artifacts import write_fit_manifest
    from core.artifacts.manifest import config_from_cfg
    from core.SBI import fit_state
    from tests._fixtures import _fit_body, _nad_cfg, write_simulation_set
    cfg = cfg if cfg is not None else _nad_cfg()
    folder = write_simulation_set(store.kind_dir("simulation"), {"reopened": "kept", "name": name}, batches,
                                  complete=set_whole)
    block = {**config_from_cfg(cfg), "num_runs": 4, "run_size": 64, "run_size_cap": 0, "hidden_features": 8,
             "num_transforms": 2, "learning_rate": 5e-4, "stop_after_epochs": 3, "max_num_epochs": None,
             "checkpoint_every": 1, **(config or {})}
    whole = {"simulation": {"reopened": "kept"}, "batches": batches, "settings": {}, "code": fit_state.loaded_code(),
             "constants": fit_state.constants(), "libraries": fit_state.libraries(), "network": "0" * 16,
             **(identity or {})}
    path = store.new_fit_dir()
    path.mkdir(parents=True)
    body = {**_fit_body(passes=passes, stopped=stopped, posterior_name=name, identity=whole, saved_at=saved_at),
            "region": region}
    return write_fit_manifest(path, body=body, cfg=cfg, config=block,
                              parents={"prior": held.prior, "simulation": folder.name, **(parents or {})},
                              hw=cfg.hw).id


def _settle(app, inference, then=None) -> None:
    """The event loop turned until the chain of loads the press started has ended and no run is live, and a few turns
    more; with ``then``, the stand-in run the chain's end starts, until it has been called and its run has ended."""
    from PySide6.QtCore import QTimer
    turn_until(app, lambda: inference.loads is not None and not inference.loads.is_going()
               and not controller().is_live())
    if then is not None:
        turn_until(app, lambda: then.started.is_set() and not controller().is_live())
    for _ in range(3):
        done = []
        QTimer.singleShot(0, lambda: done.append(True))
        turn_until(app, lambda: bool(done))


def _row_of(page, kept):
    """The widgets of the kept training ``kept``'s row in the Training step's list."""
    return next(parts for offer, parts in page._kept_rows if offer.kept == kept)


def test_home_offers_continue_from_batch_n_in_a_fresh_window(store, tmp_path, monkeypatch, typed_listed):
    """A training that failed with its simulation set unfinished, after a reopening: Home's next step is to continue
    it from the batch its set holds, named in the button, and the rail's Training row says the batch; while nobody has
    seen how it ended, the same button stands under its end's sentence with "See what happened" beside it, which opens
    its page and sees its end. A Training history written before its settings were kept offers neither."""
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    _a_failed_training(store, tmp_path, held)
    window, home = _home_of_last_time(tmp_path)
    assert (home.next_heading.label.text(), home._next_sentence.plain_text(), home.next_button.text(),
            home.next_link.isVisibleTo(home)) == (
        "Next: continue the training", "The training retrain_3 failed on 3 Oct 2026, 09:00. The simulations up to "
        "batch 236 are saved.", "&Continue from batch 236", False)
    assert window.shell.rail.row("training").accessibleName() == (
        "Step 3, Training. Unfinished: simulations saved to batch 236")
    window.close()
    _a_failed_training(store, tmp_path, held, acknowledged=False)
    window, home = _home_of_last_time(tmp_path)
    assert (home.next_heading.label.text(), home.next_button.text(), home.next_link.isVisibleTo(home),
            home.next_link.text()) == ("Next: see what happened to the training", "&Continue from batch 236", True,
                                       "See what happened")
    home.next_link.click()
    assert window.current_place() == ("inference", "training") and not controller().status.unacknowledged_end


def test_older_files_are_read_as_holding_no_settings(store, tmp_path, monkeypatch, typed_listed):
    """A failed training whose history holds no settings, as one written before they were kept: Home says how it ended
    and offers to see it, with no link beside; once seen, Home's next step is the ordinary one, and the rail's Training
    row says nothing of its batches."""
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _a_failed_training(store, tmp_path, held, acknowledged=False, settings=False)
    window, home = _home_of_last_time(tmp_path)
    assert (home.next_heading.label.text(), home.next_button.text(), home.next_link.isVisibleTo(home)) == (
        "Next: see what happened to the training", "&See what happened", False)
    controller().acknowledge(_REOPENED)
    window.go_to("home")
    assert home.next_button.text() == "&Continue with these"
    assert "Unfinished" not in window.shell.rail.row("training").accessibleName()


def test_the_page_it_opens_has_name_and_note_blank_and_the_earlier_name_as_a_hint(store, tmp_path, monkeypatch,
                                                                                  typed_listed):
    """"Continue from batch N" pressed after a reopening: step 1 applied with the run's model and options, its bounds
    file selected and its prior loaded by step 2's own load, then the Training step shown with the values the run was
    started with (a value its history holds as text stays text, and the field's own rule says so), "Only continue"
    chosen, the name and the note blank and the earlier name as the hint; step 1's list of plans stands on "No plan"
    and says the run's settings are in use, though a plan of the run's name stands in the model's folder; the plan
    line names the run. Nothing is asked."""
    from tests._fixtures import all_asked, forget_asked
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    _a_failed_training(store, tmp_path, held)
    held.folder.mkdir(parents=True)
    (held.folder / "retrain_3.txt").write_bytes(b"# Training\nnum_runs = 9000\n")     # a plan named as the run
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    forget_asked()
    home.next_button.click()
    inference = window.part("inference")
    _settle(app, inference)
    page, step_one = inference.posterior_panel, inference.config_panel
    rows = page.form.rows
    assert (window.current_place(), inference.loads.why, inference.session.draft.model,
            inference.session.inf_prior.id) == (("inference", "training"), "", "NADROWSKI", held.prior)
    assert ([rows[key].widget.text() for key in ("num_runs", "hidden_features", "learning_rate")],
            rows["max_num_epochs"].widget.ticked_box.isChecked()) == (["7,000", "64", "1,5e-3"], True)
    assert "Use a point as the decimal sign." in [fact.sentence for fact in page.facts_from_form()]
    assert (page.resume_choice.currentData(), page._names.name_value(), page._names.note_value(),
            page._names.hint.text()) == ("require", "", "", "The earlier run was named retrain_3.")
    assert (step_one.plan_choice.currentText(), step_one.form.rows["plan"].line.words) == ("No plan", "")
    assert "In use: settings from run retrain_3, filled 8 Oct 2026, 19:02." in step_one.plan_in_use.text()
    assert (inference.plan_source.kind, inference.plan_source.ident) == ("run", _REOPENED)
    assert page.plan_line.text().startswith("Settings from run retrain_3")
    assert all_asked() == [], "the Continue asked a question with nothing held"


def test_continue_passes_the_must_continue_policy_and_asks_no_consent(store, tmp_path, monkeypatch, typed_listed):
    """Once the forms are filled, the Training page's button says "Continue from batch 236" at the batches its reading
    finds (the choice of "Only continue" and an unfinished set of these settings), and its press, with a name typed,
    hands the stage "Only continue" and no consent to start a new set, and asks nothing."""
    from core import orchestrator
    from tests._fixtures import all_asked, forget_asked
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _prior_load, posterior_load = _the_loads(monkeypatch, store, held)
    _a_failed_training(store, tmp_path, held, rows=({"name": "num_runs", "value": 7_000},))
    reading = SimpleNamespace(checkpoint="resume_partial", batches_done=236, siblings="", sibling_diffs=(),
                              cadence=50, checkpoint_error=None, width=2048)
    monkeypatch.setattr(orchestrator, "training_reading", lambda *args, **kwargs: reading)
    monkeypatch.setattr(orchestrator, "matching_fits", lambda *args, **kwargs: ())
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    home.next_button.click()
    inference = window.part("inference")
    _settle(app, inference)
    page = inference.posterior_panel
    page._names.name.setText("retrain_4")
    page._names.check_now()
    page.read_facts()
    assert page.foot.main_button.text() == "&Continue from batch 236"
    forget_asked()
    calls = len(posterior_load.calls)
    page.foot.main_button.click()
    turn_until(app, lambda: len(posterior_load.calls) > calls and not controller().is_live())
    args, kwargs = posterior_load.calls[-1]
    assert (args[2:], kwargs["resume"], kwargs["new_run"], kwargs["name"]) == ((None, True), "require", False,
                                                                                 "retrain_4")
    assert all_asked() == [], "the press asked a question"


def _a_failed_round(store, tmp_path, held, observed, *, batches=236, directions=3) -> dict:
    """A narrowing round of the records folder in use that failed at 09:00 on 3 October, its history in the test's
    folder of runs, its simulation set in the test's store holding ``batches`` of its 10,000, its settings those the
    round's page hands: the model and its options, master.txt, the prior and the posterior of ``held`` and the
    observation ``observed``, its level and its ``directions`` (None, as a resumed round's history holds them), its
    name and note, and two of its fit's settings."""
    from tests._fixtures import write_history, write_simulation_set
    folder = write_simulation_set(store.kind_dir("simulation"), {"reopened": "round"}, batches,
                                  complete=batches >= 10_000)
    rows = [{"step": "narrowing", "name": name, "label": "", "value": value, "origin": "", "plan": None, "usual": None}
            for name, value in (("num_runs", 400), ("hidden_features", 64))]
    given = {"model": "NADROWSKI", "chi_mode": False,
             "options": {"chi_mode": False, "reparam_rotate": False, "units_override": None},
             "bounds": "master.txt", "prior": held.prior, "parent_posterior": held.posterior, "observation": observed,
             "level": 0.99, "directions": directions, "name": "retrain_round1", "note": "a note", "rows": rows}
    return write_history(tmp_path / "runs", id="20261003T030211-narrowing-round", word="Narrowing round",
                         name="retrain_round1", place=["inference", "narrowing"], records_root=str(store.root),
                         started=_at(3, 3, 2, 11), ended=_at(3, 9, 0), outcome="failed", acknowledged=True,
                         simulation_set={"folder": str(folder), "batches": 10_000, "at_start": 0, "at_end": 5},
                         settings=given)


def test_continue_fills_the_rounds_form_and_passes_the_must_continue_policy(store, tmp_path, monkeypatch, typed_listed):
    """A narrowing round that failed with its set unfinished, after a reopening: Home offers "Continue from batch 236";
    the press applies step 1, loads the prior, the posterior it narrows and its observation, and, once step 1 stands,
    fills the round's form from its history through the plan's fill, under the round's own heading: its fit's
    settings, its level and its directions; the name and the note blank with the earlier name as the hint; the main
    button "Continue from batch 236" and the simulations fact saying so. The round then started hands the stage the
    policy that must continue and no consent to a new set, and asks nothing."""
    from core import orchestrator
    from core.artifacts import ArtifactStore
    from tests._fixtures import all_asked, forget_asked
    from tests._fixtures import _nad_cfg, write_observation
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _prior_load, _posterior_load = _the_loads(monkeypatch, store, held)
    observed = write_observation(store, _nad_cfg(), name="cell_b")
    monkeypatch.setattr(ArtifactStore, "load_observation", lambda _store, cfg, ref: SimpleNamespace(
        kind="observation", id=ref, name="cell_b", manifest=None))
    monkeypatch.setattr(orchestrator, "training_preview", lambda *args, **kwargs: SimpleNamespace(width=8))
    _a_failed_round(store, tmp_path, held, observed)
    rounds = StandIn(word="Narrowing round")
    monkeypatch.setattr(orchestrator, "tsnpe_round", rounds)
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    assert (home.next_heading.label.text(), home.next_button.text()) == (
        "Next: continue the narrowing round", "&Continue from batch 236"), home.next_heading.label.text()
    home.next_button.click()
    inference = window.part("inference")
    turn_until(app, lambda: inference.loads is not None and not inference.loads.is_going()
               and not controller().is_live())
    _settle(app, inference)
    assert inference.loads.why == "", inference.loads.why
    page = inference.tsnpe_panel
    assert inference.current_step() == "narrowing" and inference.session.observation.id == observed
    rows = page.form.rows
    assert [rows[key].value() for key in ("num_runs", "hidden_features", "hpd_level", "n_directions")] == [
        400, 64, 0.99, 3]
    assert (inference.plan_source.kind, inference.plan_source.ident) == ("run", "20261003T030211-narrowing-round")
    assert (page.names.name_value(), page.names.note_value()) == ("", "")
    assert page.names.hint.text().replace("​", "") == "The earlier run was named retrain_round1."
    page.read_facts()
    assert page.foot.main_button.text().replace("&", "") == "Continue from batch 236"
    assert any(row.sentence.plain_text() == "Information. Continues this round's simulation set from batch 236."
               for row in page.foot.facts.rows()), [row.sentence.plain_text() for row in page.foot.facts.rows()]
    page.names.name.setText("retrain_round2")
    page.names.check_now()
    page.read_facts()
    forget_asked()
    page.foot.main_button.click()
    assert rounds.started.wait(5), page.foot.reason.text()
    rounds.release(SimpleNamespace(kind="posterior", id="20261008T150000", name="retrain_round2", manifest=None))
    turn_until(app, lambda: not controller().is_live(), 10.0)
    _args, kwargs = rounds.calls[-1]
    assert (kwargs["resume"], kwargs["new_run"], kwargs["level"], kwargs["n_directions"], kwargs["num_runs"]) == (
        "require", False, 0.99, 3, 400), kwargs
    assert all_asked() == [], "the press asked a question"


def test_a_rounds_history_that_names_no_directions_leaves_the_form_as_it_stands(store, tmp_path, monkeypatch,
                                                                                typed_listed):
    """A narrowing round's history that holds no number of directions, as the history of every resumed round holds
    none (a kept round's record keeps its region, never the number of directions it was asked for): Home's "Continue
    from batch 236" fills the round's form from it as from any other, its level and its fit's settings, and leaves
    "Directions narrowed" as the form stands, at its usual number, which the round is then handed."""
    from core import orchestrator
    from core.artifacts import ArtifactStore
    from core.SBI import truncate
    from tests._fixtures import _nad_cfg, write_observation
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    observed = write_observation(store, _nad_cfg(), name="cell_b")
    monkeypatch.setattr(ArtifactStore, "load_observation", lambda _store, cfg, ref: SimpleNamespace(
        kind="observation", id=ref, name="cell_b", manifest=None))
    monkeypatch.setattr(orchestrator, "training_preview", lambda *args, **kwargs: SimpleNamespace(width=8))
    _a_failed_round(store, tmp_path, held, observed, directions=None)
    rounds = StandIn(word="Narrowing round")
    monkeypatch.setattr(orchestrator, "tsnpe_round", rounds)
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    home.next_button.click()
    inference = window.part("inference")
    _settle(app, inference)
    assert inference.loads.why == "", inference.loads.why
    page = inference.tsnpe_panel
    rows = page.form.rows
    assert [rows[key].value() for key in ("num_runs", "hidden_features", "hpd_level", "n_directions")] == [
        400, 64, 0.99, truncate.DEFAULT_N_DIRECTIONS]
    page.names.name.setText("retrain_round2")
    page.names.check_now()
    page.read_facts()
    page.foot.main_button.click()
    assert rounds.started.wait(5), page.foot.reason.text()
    rounds.release(SimpleNamespace(kind="posterior", id="20261008T150000", name="retrain_round2", manifest=None))
    turn_until(app, lambda: not controller().is_live(), 10.0)
    _args, kwargs = rounds.calls[-1]
    assert (kwargs["resume"], kwargs["level"], kwargs["n_directions"]) == (
        "require", 0.99, truncate.DEFAULT_N_DIRECTIONS), kwargs


def _a_round_continued(store, tmp_path, monkeypatch):
    """A narrowing round that failed with its set unfinished, after a reopening, its "Continue from batch 236" pressed on
    Home and its chain of loads ended, the stage a stand-in run: (the launch's records, the window, its Parameter
    inference, the round's page, the stand-in round, the event loop). The observation cell_c stands beside cell_b."""
    from core import orchestrator
    from core.artifacts import ArtifactStore
    from tests._fixtures import _nad_cfg, write_observation
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    observed = write_observation(store, _nad_cfg(), name="cell_b")
    held.other = write_observation(store, _nad_cfg(), name="cell_c")
    monkeypatch.setattr(ArtifactStore, "load_observation", lambda _store, cfg, ref: SimpleNamespace(
        kind="observation", id=ref, name="cell_b", manifest=None))
    monkeypatch.setattr(orchestrator, "training_preview", lambda *args, **kwargs: SimpleNamespace(width=8))
    _a_failed_round(store, tmp_path, held, observed)
    rounds = StandIn(word="Narrowing round")
    monkeypatch.setattr(orchestrator, "tsnpe_round", rounds)
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    home.next_button.click()
    inference = window.part("inference")
    _settle(app, inference)
    assert inference.loads.why == "", inference.loads.why
    return held, window, inference, inference.tsnpe_panel, rounds, app


#: What the round's facts say while its page is set to continue its set.
_CONTINUES = "Information. Continues this round's simulation set from batch 236."


@pytest.mark.parametrize("change", ["another observation", "another level", "another posterior",
                                    "step 1 applied again", "a round refused"])
def test_continue_from_batch_n_is_let_go_once_what_the_round_continues_has_changed(change, store, tmp_path,
                                                                                   monkeypatch):
    """The round's page set to "Continue from batch 236" holds what the round was started on: the posterior it narrows,
    its observation, its level, its directions and the session of the fill. Once the page holds another, the mode is
    let go at the next drawing: the main button reads "Start the narrowing round", the simulations fact its usual
    words, one sentence under the heading says what was let go and why, and the next press hands the policy that
    starts or continues as it finds. A round started in the mode lets it go too: refused under the policy that must
    continue, the page says the stage's sentence and the press that starts a new round, and the next press hands that
    policy; nothing is said under the heading."""
    from core.gui.run.controller import controller
    from core.refusals import Refusal
    from tests._dialogs import all_asked, forget_asked
    from tests._fixtures import _nad_cfg, _posterior_artifact
    held, _window, inference, page, rounds, app = _a_round_continued(store, tmp_path, monkeypatch)

    def facts():
        return [row.sentence.plain_text() for row in page.foot.facts.rows()]

    page.names.name.setText("retrain_round2")
    page.names.check_now()
    page.read_facts()
    assert page.foot.main_button.text().replace("&", "") == "Continue from batch 236" and _CONTINUES in facts()
    why = {"another observation": "another observation is chosen", "another level": "the region level was changed",
           "another posterior": "another posterior is in use",
           "step 1 applied again": "the model and options were applied again", "a round refused": None}[change]
    if change == "another observation":
        page.obs_picker.restore_key(held.other)
    elif change == "another level":
        page.form.rows["hpd_level"].set_value(0.95)
    elif change == "another posterior":
        another = _posterior_artifact(store, _nad_cfg(), name="zz_other", parents={"prior": held.prior})
        inference.take_posterior(SimpleNamespace(kind="posterior", id=another.id, name="zz_other",
                                                 manifest=store.get("posterior", another.id),
                                                 posterior=SimpleNamespace(truncation=None)))
    elif change == "step 1 applied again":
        assert inference.config_panel.apply_quietly("NADROWSKI", {"chi_mode": False})
    else:
        stage = "resume='require' but there is no resumable cache at the round's folder."
        rounds.fail(Refusal(stage, field="resume"))
        forget_asked()
        page.foot.main_button.click()
        turn_until(app, lambda: len(rounds.calls) == 1 and not controller().is_live(), 10.0)
        assert rounds.calls[-1][1]["resume"] == "require"
        asked, = all_asked()
        assert (asked.sentence, asked.beneath) == (
            stage, "Press 'Start the narrowing round' on this page to start a new round from its first batch.")
    page.read_facts()
    assert page.foot.main_button.text().replace("&", "") == "Start the narrowing round" and _CONTINUES not in facts()
    said = "" if why is None else f"Continuing this round from batch 236 was let go: {why}."
    assert inference.notice_on("narrowing") == said, inference.notice_on("narrowing")
    if said:
        assert (page.notice.sentence.plain_text(), page.notice.isVisibleTo(page)) == (said, True)
    if change == "step 1 applied again":
        return                                   # no prior is in use: nothing starts
    calls = len(rounds.calls)
    rounds.release(SimpleNamespace(kind="posterior", id="20261008T150000", name="retrain_round2", manifest=None))
    page.foot.main_button.click()
    turn_until(app, lambda: len(rounds.calls) > calls and not controller().is_live(), 10.0)
    assert rounds.calls[-1][1]["resume"] == "auto", rounds.calls[-1][1]


@pytest.mark.parametrize("which", ["training", "narrowing round"])
def test_a_continue_fills_only_the_forms_its_run_reads(which, store, tmp_path, monkeypatch, typed_listed):
    """"Continue from batch N" fills, from its run's history, only the forms of what that run reads: Training's the
    model's, the prior's and its own; a narrowing round's the model's, the prior's and the round's. Every other step's
    form is left as it is: a value remembered from last time stands, and so does one typed in this launch."""
    from core import orchestrator
    from core.artifacts import ArtifactStore
    from core.gui import remembered
    from core.gui.panels.inference import tsnpe_tab
    from tests._fixtures import _nad_cfg, write_observation
    training = which == "training"
    held = _a_launch_before(store, tmp_path, monkeypatch,
                            **{(tsnpe_tab.NUM_RUNS_KEY if training else remembered.NUM_RUNS_KEY): "123"})
    _the_loads(monkeypatch, store, held)
    if training:
        _a_failed_training(store, tmp_path, held)
    else:
        observed = write_observation(store, _nad_cfg(), name="cell_b")
        monkeypatch.setattr(ArtifactStore, "load_observation", lambda _store, cfg, ref: SimpleNamespace(
            kind="observation", id=ref, name="cell_b", manifest=None))
        monkeypatch.setattr(orchestrator, "training_preview", lambda *args, **kwargs: SimpleNamespace(width=8))
        _a_failed_round(store, tmp_path, held, observed)
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    other = inference.tsnpe_panel if training else inference.posterior_panel
    own = inference.posterior_panel if training else inference.tsnpe_panel
    assert (other.form.rows["num_runs"].value(), other.form.rows["num_runs"].kept) == (123, True)
    draws = inference.infer_panel.plan_fields()["n_samples"]
    draws.set_value(777)
    home.next_button.click()
    _settle(app, inference)
    assert inference.loads.why == "", inference.loads.why
    assert own.form.rows["num_runs"].value() == (7_000 if training else 400), "the run's own form was not filled"
    row = other.form.rows["num_runs"]
    assert (row.value(), row.kept, draws.value()) == (123, True, 777), (row.value(), row.kept, draws.value())


@pytest.mark.parametrize("gone", ["the posterior it narrows", "its observation"])
def test_a_rounds_continue_whose_records_are_gone_says_so_and_lets_nothing_go(gone, store, tmp_path, monkeypatch,
                                                                              typed_listed):
    """A narrowing round's "Continue from batch 236" whose posterior it narrows, or whose observation, is no longer in
    Records: said under the Narrowing round step's heading, the step shown with its form, and nothing is asked,
    applied, loaded or let go."""
    from tests._fixtures import _nad_cfg, write_observation
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, _posterior_load = _the_loads(monkeypatch, store, held)
    observed = write_observation(store, _nad_cfg(), name="cell_b")
    _a_failed_round(store, tmp_path, held, observed)
    window, home = _home_of_last_time(tmp_path)
    inference = window.part("inference")
    session = inference.session
    if gone == "the posterior it narrows":
        store.delete("posterior", held.posterior, force=True)
        why = "the posterior it narrows is no longer in Records"
    else:
        store.delete("observation", observed, force=True)
        why = "the observation it was trained around is no longer in Records"
    window.go_to("home")
    assert home.next_button.text() == "&Continue from batch 236", home.next_button.text()
    home.next_button.click()
    page = inference.tsnpe_panel
    said = f"Continue from batch 236 cannot start: {why}."
    assert (window.current_place(), inference.notice_on("narrowing")) == (("inference", "narrowing"), said), (
        inference.notice_on("narrowing"))
    assert (page.notice.sentence.plain_text(), page.notice.isVisibleTo(page)) == (said, True)
    assert (all_asked(), inference.loads, inference.session is session, inference.session.draft, prior_load.calls) == (
        [], None, True, None, []), "something was asked, applied, loaded or let go"


@pytest.mark.parametrize("cause", ["bounds edited", "bounds gone", "bounds renamed in its capitals", "units gone",
                                   "units changed", "typed limits with a forcing section", "prior deleted",
                                   "card gone", "a library changed", "model gone", "a bounds line its reader refuses"])
def test_a_kept_training_whose_files_have_moved_says_why_before_anything_is_read(cause, store, tmp_path, monkeypatch,
                                                                                 typed_listed):
    """A kept training whose world has moved since it was kept, after a reopening, each cause alone: its Resume says
    why on its row, in words, and nothing is read, applied, loaded or started, and the store is as it was; nothing
    raises. What is said is the cause's sentence and nothing more. A library changed is the record's own reason, said
    before any Resume is offered: Home offers it not; and so is its prior deleted, which the reading of what is offered
    finds: Home offers no Resume, and the row says why before any press. A bounds file renamed in its capitals alone is
    the same file on Windows: nothing is said, and the press goes on. A bounds file unchanged since the training was
    kept, holding a line its reader refuses, is read as the configuration's builder reads it, and the reader's own
    sentence is said."""
    import shutil
    import sys
    from core import cli, config, registry
    from core.gui import continuing
    from core.Helpers import file_manager
    from core.SBI import fit_state
    if cause == "bounds renamed in its capitals" and sys.platform != "win32":
        pytest.skip("a name in other capitals is the same file only where the file system ignores case")
    held = _a_launch_before(store, tmp_path, monkeypatch)
    goes_on = cause == "bounds renamed in its capitals"
    prior_load, posterior_load = _the_loads(monkeypatch, store, held, release=goes_on)
    copy, units = tmp_path / "bounds" / "master copy.txt", tmp_path / "units" / "units copy.txt"
    for made, source in ((copy, config.bounds_folder("nadrowski") / "master.txt"),
                         (units, cli.resolve_units_file("NADROWSKI"))):
        made.parent.mkdir()
        shutil.copyfile(source, made)
    labels, drift = config.VALID_LABELS[config.VALID_MODELS.index("NADROWSKI")], registry.state_dep_drift("NADROWSKI")
    if cause == "typed limits with a forcing section":
        cfg = cli.make_sim_config("NADROWSKI", labels, drift, bounds_dicts=file_manager.parse_bounds_file(str(copy))[:3],
                                  hw=config.cpu_device())
    else:
        cfg = cli.make_sim_config("NADROWSKI", labels, drift, str(copy), hw=config.cpu_device(),
                                  units_override=str(units) if cause.startswith("units") else None)
    if cause == "a bounds line its reader refuses":
        # Before the record is written, so the record holds this file's hash: the file reads as unchanged.
        copy.write_bytes(copy.read_bytes().replace(b"k in (0.01, 5)", b"k 0.01 5"))
    kept = _a_kept_training(store, held, cfg=cfg,
                            config={"device": "cuda"} if cause == "card gone" else {"model": "GONE"}
                            if cause == "model gone" else None,
                            identity={"libraries": {"torch": "0.0"}} if cause == "a library changed" else None)
    said = {"bounds edited": "The bounds file master copy.txt has changed since this training began.",
            "bounds gone": "The bounds file master copy.txt is no longer there.",
            "bounds renamed in its capitals": None,
            "units gone": "The units file units copy.txt is no longer there.",
            "units changed": "The units file units copy.txt has changed since this training began.",
            "typed limits with a forcing section": ("This training was started from limits typed by hand with a "
                                                    "forcing section, which its record cannot rebuild."),
            "prior deleted": "The prior it was trained with is no longer in Records.",
            "card gone": "It was trained on the graphics card; this computer has none now.",
            "a library changed": None,
            "model gone": "Its model, GONE, is no longer one PRISM can train.",
            "a bounds line its reader refuses": ("The bounds file 'master copy.txt' cannot be read at line 2: "
                                                 "'k 0.01 5' is not a parameter with its two limits, written as "
                                                 "'name in (lower, upper)'.")}[cause]
    if cause == "a library changed":
        said = continuing.as_sentence(fit_state.kept_fit(store, kept).why_not)
        assert said.startswith("Torch was 0.0 when this training was kept, and is"), said
    if cause == "bounds edited":
        copy.write_bytes(copy.read_bytes() + b"\n# edited\n")
    elif cause == "bounds gone":
        copy.unlink()
    elif cause == "bounds renamed in its capitals":
        copy.rename(copy.with_name("MASTER COPY.txt"))
    elif cause == "units gone":
        units.unlink()
    elif cause == "units changed":
        units.write_bytes(units.read_bytes() + b"\n# edited\n")
    elif cause == "prior deleted":
        store.delete("prior", held.prior, force=True)
    elif cause == "card gone":
        monkeypatch.setattr(config, "detect_device", config.cpu_device)
    window, home = _home_of_last_time(tmp_path)
    assert (home.next_button.text() == "&Resume") == (cause not in ("a library changed", "prior deleted")), (
        home.next_button.text())
    inference = window.part("inference")
    inference.read_offers()
    page = inference.posterior_panel
    if cause == "prior deleted":
        row = _row_of(page, kept)
        assert (row["why"].text(), row["resume"].isHidden(), row["delete"].isHidden()) == (said, True, False), (
            "the row does not say why before any press", row["why"].text())
    if goes_on:
        app = qt_app()
        assert inference.resume_kept(kept) is not None and page._said_on_row == {}
        _settle(app, inference, posterior_load)
        assert posterior_load.calls[-1][1] == {"resume_fit": kept, "if_name_taken": "unnamed"}
        return
    kinds = ("prior", "simulation", "posterior", "observation", "fit")
    records = {kind: sorted(s.id for s in store.list(kind)) for kind in kinds}
    assert inference.resume_kept(kept) is None
    assert page._said_on_row.get(kept, "") == said, page._said_on_row
    assert (prior_load.calls, posterior_load.calls, controller().is_live(), inference.session.draft) == (
        [], [], False, None), "something was read, applied or started"
    assert {kind: sorted(s.id for s in store.list(kind)) for kind in kinds} == records, "the store changed"


def test_a_torn_kept_training_is_refused_and_offers_delete(store, tmp_path, monkeypatch, typed_listed):
    """A kept training the listing finds resumable whose saved passes cannot be read: its Resume is refused by the
    stage before anything is spent, the refusal is said on its row with "Delete" beside it and no Resume, and "Delete",
    asked first with "Keep it" preselected, removes the record and the list is read again."""
    from core import orchestrator
    from core.refusals import Refusal
    from tests._fixtures import asked, choose
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    kept = _a_kept_training(store, held)
    torn = StandIn(word="Training")
    sentence = (f"The kept training {kept} cannot be resumed now: its header cannot be read; nothing of it was changed, "
                f"and it can be tried again or deleted.")
    torn.fail(Refusal(sentence, field="resume_fit"))
    monkeypatch.setattr(orchestrator, "build_posterior", torn)
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    window.go_to("inference", "training")
    inference = window.part("inference")
    page = inference.posterior_panel
    _row_of(page, kept)["resume"].click()
    _settle(app, inference, torn)
    row = _row_of(page, kept)
    assert (row["why"].text(), row["resume"].isVisibleTo(page.kept_block), row["delete"].isVisibleTo(page.kept_block)) \
        == (sentence, False, True)
    choose(monkeypatch, words="Delete it")
    row["delete"].click()
    assert (asked().title, asked().safe, asked().loses_work) == ("Delete this kept training?", "Keep it", True)
    assert [k for k in store.list("fit") if k.id == kept] == [] and not page.kept_block.isVisibleTo(page)


def test_resume_sends_only_the_kept_training_and_rebuilds_from_its_record(store, tmp_path, monkeypatch, typed_listed):
    """A Resume, with step 1's form on Hopf and the Training page's settings at other values:
    step 1 applied with the record's model and options, its prior loaded on the configuration its record rebuilds, and
    the stage handed the four arguments with the kept training named and nothing else of a form; the run is named and
    paced from the record, and its history keeps the record's settings."""
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _prior_load, posterior_load = _the_loads(monkeypatch, store, held)
    kept = _a_kept_training(store, held, name="retrain_3")
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    window.go_to("inference", "training")
    inference = window.part("inference")
    inference.config_panel.model_combo.setCurrentText("HOPF")
    page = inference.posterior_panel
    page.form.rows["num_runs"].set_value(9_000)
    page.form.rows["hidden_features"].set_value(256)
    calls = len(posterior_load.calls)
    inference.resume_kept(kept)
    _settle(app, inference, posterior_load)
    args, kwargs = posterior_load.calls[-1]
    assert len(posterior_load.calls) == calls + 1
    assert (len(args), args[2:], kwargs) == (4, (None, True), {"resume_fit": kept, "if_name_taken": "unnamed"})
    assert (inference.session.draft.model, inference.config_panel.model_combo.currentText()) == ("NADROWSKI",
                                                                                                "NADROWSKI")
    spec = controller().model.spec
    assert (spec.name, spec.patience, spec.facts["network"], spec.facts["cadence"]) == ("retrain_3", 3, (8, 2), 1)
    assert spec.settings["resume_fit"] == kept and {row["name"]: row["value"] for row in spec.settings["rows"]}[
        "hidden_features"] == 8


def test_a_kept_training_with_no_name_asks_for_one_at_resume(store, tmp_path, monkeypatch, typed_listed):
    """A kept training with no name asks for one at its Resume; the name typed is handed to the stage, and the Resume's
    history keeps it; "Cancel" starts nothing."""
    from tests._fixtures import asked, choose
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _prior_load, posterior_load = _the_loads(monkeypatch, store, held)
    kept = _a_kept_training(store, held, name="")
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    inference.read_offers()
    choose(monkeypatch, words="Cancel")
    assert inference.resume_kept(kept) is None and asked().title == "Name this training"
    calls = len(posterior_load.calls)
    choose(monkeypatch, words="Resume", text="retrain_9")
    inference.resume_kept(kept)
    _settle(app, inference, posterior_load)
    assert posterior_load.calls[-1][1] == {"resume_fit": kept, "name": "retrain_9", "if_name_taken": "unnamed"}
    assert len(posterior_load.calls) > calls
    assert controller().model.spec.settings["name"] == "retrain_9", "the Resume's history names no name"


def test_a_kept_training_whose_name_is_taken_since_asks_for_another_at_resume(store, tmp_path, monkeypatch,
                                                                              typed_listed):
    """A kept training whose name another posterior has taken since asks for another at its Resume, saying why, before
    anything is let go or loaded: the stage would refuse the taken name at its entry, and its sentence names the field
    of a new training. "Cancel" starts nothing; the name typed is handed to the stage, and the Resume's history keeps
    it."""
    from tests._fixtures import asked, choose
    held = _a_launch_before(store, tmp_path, monkeypatch)            # its posterior is named zz_trained
    prior_load, posterior_load = _the_loads(monkeypatch, store, held)
    kept = _a_kept_training(store, held, name="zz_trained")
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    inference.read_offers()
    choose(monkeypatch, words="Cancel")
    assert inference.resume_kept(kept) is None
    assert (asked().title, asked().sentence) == ("Name this training", "The name 'zz_trained' is now taken by another "
                                                                       "posterior. This training needs another one.")
    assert (prior_load.calls, posterior_load.calls, inference.session.draft) == ([], [], None)
    choose(monkeypatch, words="Resume", text="retrain_9")
    inference.resume_kept(kept)
    _settle(app, inference, posterior_load)
    assert posterior_load.calls[-1][1] == {"resume_fit": kept, "name": "retrain_9", "if_name_taken": "unnamed"}
    assert controller().model.spec.settings["name"] == "retrain_9", "the Resume's history names the name taken"


def test_resume_asks_before_it_lets_go_of_what_is_held(store, tmp_path, monkeypatch, typed_listed):
    """A Resume while the session holds a prior asks first, "Keep this session" preselected, naming what it lets go:
    kept, nothing is applied or loaded; answered the other way, the kept training's model and prior come into use."""
    from tests._fixtures import asked, choose
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held)
    kept = _a_kept_training(store, held)
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    inference.continue_with(window._picks)
    _settle(app, inference)
    before = inference.session
    choose(monkeypatch, words="Keep this session")
    inference.read_offers()
    assert inference.resume_kept(kept) is None and inference.session is before
    assert (asked().title, asked().safe, set(asked().answers)) == (
        "Resume this training?", "Keep this session", {"Keep this session", "Resume and start a new session"})
    assert "the prior retrain_prior" in asked().sentence
    choose(monkeypatch, words="Resume and start a new session")
    prior_load.release(SimpleNamespace(kind="prior", id=held.prior, name="retrain_prior",
                                       manifest=store.get("prior", held.prior)))
    posterior_load.release(SimpleNamespace(kind="posterior", id="resumed", name="retrain_3", manifest=None,
                                           posterior=SimpleNamespace(truncation=None)))
    calls = len(posterior_load.calls)
    inference.resume_kept(kept)
    _settle(app, inference)
    turn_until(app, lambda: len(posterior_load.calls) > calls and not controller().is_live())
    assert inference.session is not before and posterior_load.calls[-1][1]["resume_fit"] == kept


def test_the_training_steps_list_reads_once_and_never_while_a_run_is_live(store, tmp_path, monkeypatch, typed_listed):
    """The kept trainings are read with the Training step's own readings (as it is shown and at "Check again"), never
    at the reading after the typing stops, and never while a run is live, whatever is opened or changed then; the run's
    end reads them."""
    from core.gui.panels.inference_tabs import InferPanel
    from core.SBI import fit_state
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _a_kept_training(store, held)
    reads, real = [], fit_state.kept_fits
    monkeypatch.setattr(fit_state, "kept_fits", lambda kept_store: (reads.append(1), real(kept_store))[1])
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    window.go_to("inference", "training")
    page = window.part("inference").posterior_panel
    first = len(reads)
    assert first >= 1 and window.part("inference").offers()
    page._timer_fired()
    assert len(reads) == first, "the reading after the typing stops read the kept trainings"
    page.foot.check_again.click()
    assert len(reads) == first + 1
    with running(window.panel(InferPanel)):
        window.go_to("home")
        window._store_changed()
        window.go_to("inference", "training")
        assert not page.foot.check_again.isEnabled(), "Check again can be pressed during a run"
        page.foot.check_again.click()
        assert len(reads) == first + 1, "the kept trainings were read while a run was live"
    turn_until(app, lambda: not controller().is_live())
    assert len(reads) > first + 1, "the run's end did not read the kept trainings"


def test_a_run_of_this_window_lists_as_running_and_offers_nothing(store, tmp_path, monkeypatch, typed_listed):
    """While a Resume's run trains a kept training, its row says a run of this window trains it and offers neither
    Resume nor Delete, and every other row's buttons are greyed."""
    from core import orchestrator
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    kept, other = _a_kept_training(store, held, name="retrain_3"), _a_kept_training(store, held, name="retrain_5")
    training = StandIn(word="Training")
    monkeypatch.setattr(orchestrator, "build_posterior", training)
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    window.go_to("inference", "training")
    inference = window.part("inference")
    page = inference.posterior_panel
    _row_of(page, kept)["resume"].click()
    turn_until(app, training.started.is_set)
    row, beside = _row_of(page, kept), _row_of(page, other)
    assert beside["uses"].text() == "It uses the settings it was kept with." and beside["uses"].isVisibleTo(page.kept_block)
    assert (row["why"].text(), row["resume"].isVisibleTo(page.kept_block), row["delete"].isVisibleTo(page.kept_block),
            beside["resume"].isEnabled(), beside["delete"].isEnabled()) == (
        "Running: a run of this window is training it.", False, False, False, False)
    training.release(SimpleNamespace(kind="posterior", id="made", name="retrain_3", manifest=None,
                                     posterior=SimpleNamespace(truncation=None)))
    turn_until(app, lambda: not controller().is_live())


def test_the_past_view_offers_what_the_run_can_do_and_discard_deletes_the_kept_training(store, tmp_path, monkeypatch,
                                                                                        typed_listed):
    """The page of a training that failed in its fit, opened from "Last runs" after a reopening, offers "Resume the
    training" and "Discard": "Discard" deletes the training it kept, and Home offers it no more; the page of a training
    to continue offers "Continue from batch N", whose press is Home's."""
    from tests._fixtures import choose
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    kept = _a_kept_training(store, held)
    _a_failed_training(store, tmp_path, held, batches=10_000, kept=kept)
    window, home = _home_of_last_time(tmp_path)
    assert home.next_button.text() == "&Resume"
    window._open_run(_REOPENED)
    page = window.part("inference").posterior_panel
    past = page._past_view
    assert page.results.currentWidget() is past
    assert (past.resume_button.isVisibleTo(past), past.discard_kept_button.isVisibleTo(past),
            past.continue_button.isVisibleTo(past)) == (True, True, False)
    pressed = []
    controller().offer_pressed.disconnect(window.offer_pressed)          # heard here alone: no Resume is started
    controller().offer_pressed.connect(pressed.append)
    past.resume_button.click()
    controller().offer_pressed.disconnect(pressed.append)
    assert [(offer.kind, offer.kept) for offer in pressed] == [("resume", kept)], "the past view's Resume is not Home's"
    assert window.shell.rail.row("training").accessibleName() == "Step 3, Training. Unfinished: training kept after epoch 7"
    choose(monkeypatch, words="Delete it")
    past.discard_kept_button.click()
    assert [row.id for row in store.list("fit")] == [] and not past.resume_button.isVisibleTo(past)
    assert "Unfinished" not in window.shell.rail.row("training").accessibleName(), (
        "the kept training a Discard deleted is still said, until something reads again")
    window.go_to("home")
    assert home.next_button.text() != "&Resume"


def test_the_past_views_discard_asks_first_as_the_list_of_kept_trainings_asks(store, tmp_path, monkeypatch,
                                                                              typed_listed):
    """"Discard" on the past view of a reopened training asks, before it deletes anything, the question the Training
    step's list of kept trainings asks before its Delete, in the same words: its title, the epochs it deletes, "Keep it"
    preselected and the other answer drawn as losing work. "Keep it" deletes nothing and leaves the offer as it stands;
    "Delete it" deletes the kept training."""
    from tests._dialogs import forget_asked
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    kept = _a_kept_training(store, held)
    _a_failed_training(store, tmp_path, held, batches=10_000, kept=kept)
    window, _home = _home_of_last_time(tmp_path)
    page = window.part("inference").posterior_panel
    window._open_run(_REOPENED)
    past = page._past_view
    forget_asked()
    past.discard_kept_button.click()                    # left unanswered: the safe answer, "Keep it"
    words = [(one.title, one.sentence, one.answers, one.default, one.loses_work) for one in all_asked()]
    assert words == [("Delete this kept training?", "The 7 epochs kept are deleted; the next training starts from its "
                      "first epoch.", ("Delete it", "Keep it"), "Keep it", True)], words
    assert ([row.id for row in store.list("fit")], past.resume_button.isVisibleTo(past),
            past.discard_kept_button.isVisibleTo(past)) == ([kept], True, True), "Keep it deleted, or the offer went"
    window.go_to("inference", "training")
    forget_asked()
    _row_of(page, kept)["delete"].click()
    assert [(one.title, one.sentence, one.answers, one.default, one.loses_work) for one in all_asked()] == words, (
        "the list of kept trainings asks in other words")
    window._open_run(_REOPENED)
    choose(monkeypatch, other=True)
    past.discard_kept_button.click()
    assert store.list("fit") == [] and not past.resume_button.isVisibleTo(past), "Delete it deleted nothing"


def test_a_page_never_offers_resume_where_the_record_says_it_cannot_be_resumed(store, tmp_path, monkeypatch,
                                                                               typed_listed):
    """A kept training that cannot be resumed (its simulation set no longer whole) is offered nowhere: not on Home,
    not by a Resume on its row in the Training step's list, which says why, says nothing of what a resume does and
    keeps "Delete", and not on the past view of the run that kept it."""
    held = _a_launch_before(store, tmp_path, monkeypatch)
    kept = _a_kept_training(store, held, set_whole=False)
    _a_failed_training(store, tmp_path, held, batches=10_000, kept=kept)
    window, home = _home_of_last_time(tmp_path)
    assert home.next_button.text() not in ("&Resume", "&Continue from batch 236")
    window.go_to("inference", "training")
    page = window.part("inference").posterior_panel
    row = _row_of(page, kept)
    assert ("is not in the store any more" in row["why"].text() or "committed batches" in row["why"].text(),
            row["resume"].isVisibleTo(page.kept_block), row["delete"].isVisibleTo(page.kept_block)) == (True, False, True)
    _said_with_no_resume(row["sentence"], "It was kept when stopped after epoch 7")
    window._open_run(_REOPENED)
    past = page._past_view
    assert not past.resume_button.isVisibleTo(past) and not past.discard_kept_button.isVisibleTo(past)


def test_a_kept_training_whose_prior_is_gone_is_offered_nowhere_and_says_why(store, tmp_path, monkeypatch,
                                                                             typed_listed):
    """A kept training whose prior is no longer in Records, after a reopening, a run's history naming it: Home offers
    no Resume; its row in the Training step's list offers none and says why before any press, in the words its Resume's
    refusal says, says nothing of what a resume does, and keeps "Delete"; and the past view of the run that kept it
    offers nothing, neither "Resume the training" nor "Discard", and under the run's own sentence, which says what
    the run kept when it was stopped, says that it cannot be resumed now, why, and where it can be deleted."""
    from core.SBI import fit_state
    held = _a_launch_before(store, tmp_path, monkeypatch)
    kept = _a_kept_training(store, held, batches=10_000)
    the_set = store.kind_dir("simulation") / fit_state.kept_fit(store, kept).parents["simulation"]
    _a_failed_training(store, tmp_path, held, batches=10_000, folder=the_set, kept=kept, outcome="stopped",
                       stage="Fitting", passes=7)
    store.delete("prior", held.prior, force=True)
    said = "The prior it was trained with is no longer in Records."
    window, home = _home_of_last_time(tmp_path)
    assert home.next.action != "resume" and home.next_button.text() != "&Resume", home.next_button.text()
    assert getattr(home.next.offer, "kept", None) != kept, "Home offers the kept training"
    window.go_to("inference", "training")
    inference = window.part("inference")
    page = inference.posterior_panel
    row = _row_of(page, kept)
    assert (row["why"].text(), row["why"].isVisibleTo(page.kept_block), row["resume"].isVisibleTo(page.kept_block),
            row["delete"].isVisibleTo(page.kept_block), row["uses"].isVisibleTo(page.kept_block)) == (
        said, True, False, True, False), row["why"].text()
    _said_with_no_resume(row["sentence"], "It was kept when stopped after epoch 7")
    assert inference.resume_kept(kept) is None and page._said_on_row.get(kept) == said, (
        "the press refuses in other words than the row's", page._said_on_row)
    window._open_run(_REOPENED)
    past = page._past_view
    assert past is not None and page.results.currentWidget() is past
    assert not any(button.isVisibleTo(past) for button in (past.resume_button, past.discard_kept_button,
                                                           past.continue_button)), "the past view offers a button"
    _the_then_above_the_now(past, "; the training is kept up to epoch 7, so you can resume it.",
                            f"It cannot be resumed now. {said} It can be deleted under 'Kept trainings' in step 3, "
                            "Training.")


def _said_with_no_resume(sentence, opening: str) -> None:
    """The sentence ``sentence`` of a kept training's row that offers no Resume: what the training holds, from
    ``opening`` on, and nothing of what resuming it does."""
    words = sentence.text()
    assert words.startswith(opening) and "resum" not in words.lower(), words


def _the_then_above_the_now(past, then: str, now: str) -> None:
    """The past view ``past`` says what its run kept as its history says it, its sentence ending ``then``, and under it
    what can be done now, its notice ``now``: the sentence first, the notice under it."""
    for _ in range(3):
        QApplication.processEvents()
    sentence, notice = past.sentence, past.notice
    assert (sentence.text().endswith(then), notice.text(), notice.isVisibleTo(past)) == (True, now, True), (
        sentence.text(), notice.text())
    bottom = sentence.mapTo(past, QPoint(0, sentence.height())).y()
    assert sentence.isVisibleTo(past) and bottom <= notice.mapTo(past, QPoint(0, 0)).y(), (
        "the notice does not stand under the run's sentence")


def test_a_kept_training_another_program_writes_reaches_home_at_its_next_opening(store, tmp_path, monkeypatch,
                                                                                 typed_listed):
    """A kept training written while the window is open, by another program (the command-line tool's training stopped
    at a pass), is offered by Home at its next opening, and by the Training step at its next reading; nothing watches
    the store's folder in between."""
    held = _a_launch_before(store, tmp_path, monkeypatch)
    window, home = _home_of_last_time(tmp_path)
    window.go_to("inference", "training")
    page = window.part("inference").posterior_panel
    assert not page.kept_block.isVisibleTo(page)
    kept = _a_kept_training(store, held, name="from_the_tool")
    assert not page.kept_block.isVisibleTo(page), "the list read the store with nobody asking"
    window.go_to("home")
    assert (home.next_heading.label.text(), home.next_button.text()) == ("Next: resume the training from_the_tool",
                                                                         "&Resume")
    window.go_to("inference", "training")
    assert [offer.kept for offer in page.kept_offers()] == [kept] and page.kept_block.isVisibleTo(page)


def _set_of(tmp_path, batches, *, complete=False):
    """A simulation set's folder of the test's own whose state, as the engine writes it, holds ``batches``."""
    import torch
    folder = tmp_path / "simulations" / "_unnamed__20261008T190211"
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"batches_done": batches, "complete": complete}, folder / "state.pt")
    return folder


def test_home_presses_the_pages_own_offer_for_a_training_of_this_launch(store, tmp_path, monkeypatch, typed_listed):
    """A training of this launch that fails with batches saved, a posterior held: Home's "Continue from batch N" opens
    the run's page and presses its own button, which repeats the run's own call into the session as it stands, the
    one new argument the policy that must continue; no step is applied anew, the posterior held stays, and no name is
    asked."""
    from core import orchestrator
    from tests._fixtures import all_asked, forget_asked
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    inference.continue_with(window._picks)
    _settle(app, inference)
    posterior, session = inference.session.posterior, inference.session
    assert posterior is not None
    reading = SimpleNamespace(checkpoint="new", batches_done=0, siblings="", sibling_diffs=(), cadence=50,
                              checkpoint_error=None, width=2048)
    monkeypatch.setattr(orchestrator, "training_reading", lambda *args, **kwargs: reading)
    monkeypatch.setattr(orchestrator, "matching_fits", lambda *args, **kwargs: ())
    training = StandIn()
    monkeypatch.setattr(orchestrator, "build_posterior", training)
    window.go_to("inference", "training")
    page = inference.posterior_panel
    page.show_view("training")                          # the posterior's load left the step on its load view
    page._names.name.setText("retrain_7")
    page._names.check_now()
    page.read_facts()
    page.foot.main_button.click()
    turn_until(app, training.started.is_set)
    for line in (_BUDGET, _ROTATING, _ROTATED, _writing(_set_of(tmp_path, 236))):
        training.say(line)
    training.fail(RuntimeError("the disk is full"))
    turn_until(app, lambda: not controller().is_live())
    window.go_to("home")
    assert (home.next_button.text(), home.next_link.isVisibleTo(home)) == ("&Continue from batch 236", True)
    forget_asked()
    home.next_button.click()
    turn_until(app, lambda: len(training.calls) == 2)
    (args, kwargs), (again, given) = training.calls
    assert (again, given) == (args, {**kwargs, "resume": "require"}), "Home's press did not repeat the run's own call"
    assert (inference.session is session, inference.session.posterior is posterior, all_asked(),
            window.current_place()) == (True, True, [], ("inference", "training"))
    training.release(SimpleNamespace(kind="posterior", id="made", name="retrain_7", manifest=None,
                                     posterior=SimpleNamespace(truncation=None)))
    turn_until(app, lambda: not controller().is_live())


def test_the_repeats_of_a_continue_after_a_reopening_send_its_own_call(store, tmp_path, monkeypatch, typed_listed):
    """"Continue from batch N" after a reopening, a name typed: its call holds the policy that must continue, the name
    and no consent to a new set; when it fails with batches saved, the page's own "Continue from batch N" repeats that
    call, and a try after the graphics card ran out of memory repeats it again, each with the same keywords."""
    from core import orchestrator
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    _a_failed_training(store, tmp_path, held, rows=({"name": "num_runs", "value": 7_000},))
    reading = SimpleNamespace(checkpoint="resume_partial", batches_done=236, siblings="", sibling_diffs=(),
                              cadence=50, checkpoint_error=None, width=2048)
    monkeypatch.setattr(orchestrator, "training_reading", lambda *args, **kwargs: reading)
    monkeypatch.setattr(orchestrator, "matching_fits", lambda *args, **kwargs: ())
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    home.next_button.click()
    inference = window.part("inference")
    _settle(app, inference)
    training = StandIn()
    monkeypatch.setattr(orchestrator, "build_posterior", training)
    page = inference.posterior_panel
    page._names.name.setText("retrain_4")
    page._names.check_now()
    page.read_facts()
    page.foot.main_button.click()
    turn_until(app, training.started.is_set)
    for line in (_BUDGET, _ROTATING, _ROTATED, _writing(_set_of(tmp_path, 300))):
        training.say(line)
    training.fail(RuntimeError("the disk is full"))
    turn_until(app, lambda: not controller().is_live())
    page.run_view.continue_button.click()
    turn_until(app, lambda: len(training.calls) == 2)
    training.fail(out_of_memory())
    turn_until(app, lambda: controller().status.state == "retrying")
    controller()._clock.advance(60)
    controller().tick()
    turn_until(app, lambda: len(training.calls) == 3)
    first = training.calls[0]
    assert (first[1]["resume"], first[1]["new_run"], first[1]["name"]) == ("require", False, "retrain_4")
    assert training.calls[1] == first and training.calls[2] == first, training.calls
    training.release(SimpleNamespace(kind="posterior", id="made", name="retrain_4", manifest=None,
                                     posterior=SimpleNamespace(truncation=None)))
    turn_until(app, lambda: not controller().is_live())


def test_a_resumes_repeat_keeps_the_kept_training_and_sends_nothing_of_the_forms(store, tmp_path, monkeypatch,
                                                                                 typed_listed):
    """A Resume that fails in its fit: the page's "Resume the training" repeats the Resume's own call, the kept training
    named and nothing of the forms, whatever they hold by then."""
    from core import orchestrator
    from tests._runs import note, to_the_fit
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    kept = _a_kept_training(store, held)
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    training = StandIn()
    training.kept_fit = note(kept, 8)
    monkeypatch.setattr(orchestrator, "build_posterior", training)
    inference.read_offers()
    inference.resume_kept(kept)
    turn_until(app, training.started.is_set)
    page = inference.posterior_panel
    page.form.rows["num_runs"].set_value(9_000)
    page.form.rows["hidden_features"].set_value(256)
    to_the_fit(app, training, RunText(controller()), controller()._clock, _set_of(tmp_path, 4, complete=True),
               [(8, 0)])
    training.fail(RuntimeError("the disk is full"))
    turn_until(app, lambda: not controller().is_live())
    assert page.run_view.resume_button.isVisibleTo(page.run_view)
    page.run_view.resume_button.click()
    turn_until(app, lambda: len(training.calls) == 2)
    assert training.calls[1] == (training.calls[0][0], {"resume_fit": kept, "if_name_taken": "unnamed"}), (
        training.calls)
    training.release(SimpleNamespace(kind="posterior", id="made", name="retrain_3", manifest=None,
                                     posterior=SimpleNamespace(truncation=None)))
    turn_until(app, lambda: not controller().is_live())


def test_a_resume_refused_before_anything_is_read_is_said_on_its_row_until_the_next_reading(store, tmp_path,
                                                                                            monkeypatch, typed_listed):
    """What stops a Resume before anything is read, and that the list's reading does not ask (here the graphics card it
    was trained on gone), is said on the kept training's row in the Training step's list, in place of its "Resume",
    with "Delete" kept beside it, until the list is next read, which asks again."""
    from core import config
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held, release=False)
    kept = _a_kept_training(store, held, config={"device": "cuda"})
    monkeypatch.setattr(config, "detect_device", config.cpu_device)
    window, _home = _home_of_last_time(tmp_path)
    window.go_to("inference", "training")
    inference = window.part("inference")
    page = inference.posterior_panel
    assert _row_of(page, kept)["resume"].isVisibleTo(page.kept_block), "the list's reading asked for the card"
    _row_of(page, kept)["resume"].click()
    row = _row_of(page, kept)
    assert (row["why"].text(), row["resume"].isVisibleTo(page.kept_block), row["delete"].isVisibleTo(page.kept_block)) \
        == ("It was trained on the graphics card; this computer has none now.", False, True)
    page.foot.check_again.click()
    assert page._said_on_row == {} and _row_of(page, kept)["resume"].isVisibleTo(page.kept_block), (
        "what was said on the row outlived the list's next reading")


def test_a_store_that_keeps_no_training_is_never_asked_for_its_kept_trainings(store, tmp_path, monkeypatch,
                                                                              typed_listed):
    """With no kept training in the store, no reading asks for the kept trainings: the Training step shown and its
    "Check again", Home's opening, a store change and a run's end each list the kind and stop there."""
    from core.gui.panels.inference_tabs import InferPanel
    from core.SBI import fit_state
    _a_launch_before(store, tmp_path, monkeypatch)
    reads, real = [], fit_state.kept_fits
    monkeypatch.setattr(fit_state, "kept_fits", lambda kept_store: (reads.append(1), real(kept_store))[1])
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    window.go_to("inference", "training")
    page = window.part("inference").posterior_panel
    page.foot.check_again.click()
    window.go_to("home")
    window._store_changed()
    with running(window.panel(InferPanel)):
        pass
    turn_until(app, lambda: not controller().is_live())
    window.go_to("inference", "training")
    assert reads == [] and window.part("inference").offers() == (), (
        "the kept trainings were read from a store that keeps none")


def _a_configuration(model, bounds, tmp_path, **options):
    """A configuration as the training stage is handed one, on the processor: ``model`` on its bounds file ``bounds``
    of its own folder (Hopf's first file for None), on ``bounds`` itself when it is a path, or on the limits of
    master.txt typed by hand with no forcing section ("typed"), with ``options``."""
    from pathlib import Path
    from core import cli, config, registry
    from core.Helpers import file_manager
    folder = config.bounds_folder(model)
    labels, drift = config.VALID_LABELS[config.VALID_MODELS.index(model)], registry.state_dep_drift(model)
    if bounds == "typed":
        params, rescale, _forcing, _ = file_manager.parse_bounds_file(str(folder / "master.txt"))
        return cli.make_sim_config(model, labels, drift, bounds_dicts=(params, rescale, {}), hw=config.cpu_device(),
                                   **options)
    path = Path(bounds) if isinstance(bounds, Path) else folder / bounds if bounds else sorted(folder.glob("*.txt"))[0]
    return cli.make_sim_config(model, labels, drift, str(path), hw=config.cpu_device(), **options)


#: The kept trainings and the runs a Resume and a Continue put back on the steps: the model, its bounds (a file of its
#: folder, Hopf's first file, "typed" limits, or a file of another folder), its options, and a units file of its own.
_PUT_BACK = {
    "Nadrowski master.txt": ("NADROWSKI", "master.txt", dict(chi_mode=False, reparam_rotate=False), False),
    "Hopf's first file": ("HOPF", None, dict(chi_mode=False, reparam_rotate=True), False),
    "master_tier1.txt, units typed, slots 14, lock-in 6.5, the frequency response": (
        "NADROWSKI", "master_tier1.txt", dict(chi_mode=True, chi_k_pad=14, chi_max_cycles=6.5, reparam_rotate=True,
                                              units_override=("nm", "ms", "pN", "kHz")), False),
    "a units file of its own": ("NADROWSKI", "master.txt", dict(chi_mode=False, reparam_rotate=False), True),
    "limits typed by hand": ("NADROWSKI", "typed", dict(chi_mode=False, reparam_rotate=False), False),
    "a bounds file of another folder": ("NADROWSKI", "elsewhere", dict(chi_mode=False, reparam_rotate=False), False),
}


def _put_back(case, store, tmp_path):
    """The configuration of ``case`` of ``_PUT_BACK``, a prior of its own made on it, and the units file of its own when
    the case has one: (configuration, prior's id, model, the bounds file step 2's list names, the units file or None,
    the units typed or None)."""
    import shutil
    from core import cli, config
    from tests._fixtures import _prior_artifact
    model, bounds, options, own_units = _PUT_BACK[case]
    units = None
    if own_units:
        units = tmp_path / "units" / "units of the rig.txt"
        units.parent.mkdir()
        units.write_bytes(open(cli.resolve_units_file(model), "rb").read() + b"\n# the units of the lab's own rig\n")
        options = {**options, "units_override": str(units)}
    if bounds == "elsewhere":
        bounds = tmp_path / "bounds" / "master of the rig.txt"
        bounds.parent.mkdir()
        shutil.copyfile(config.bounds_folder("nadrowski") / "master.txt", bounds)
    cfg = _a_configuration(model, bounds, tmp_path, **options)
    prior = _prior_artifact(store, cfg, name=f"prior_of_{model.lower()}").id
    listed = (bounds if isinstance(bounds, str) and bounds != "typed" else
              sorted(config.bounds_folder(model).glob("*.txt"))[0].name if bounds is None else "")
    typed = options.get("units_override") if isinstance(options.get("units_override"), tuple) else None
    return cfg, prior, model, listed, units, typed


def _on_the_steps(inference):
    """What steps 1 and 2 hold after a Resume or a Continue: the model shown, the kind, the slots and the lock-in limit
    of the frequency response and the rotation the draft holds (which no row of step 1 shows), the units' choice and the
    units typed, or the item of a units file of its own, and the bounds file step 2's list selects."""
    step_one, draft = inference.config_panel, inference.session.draft
    chi = draft.chi_mode is True
    units = step_one.units_choice.currentData()
    return (step_one.model_combo.currentText(), draft.chi_mode, draft.chi_k_pad if chi else None,
            draft.chi_max_cycles if chi else None, draft.reparam_rotate, units,
            step_one.units_text.text() if units == "typed" else step_one.units_choice.currentText() if units == "own"
            else "", inference.prior_panel.bounds_picker.key())


def _as_made(cfg, model, listed, units_words, units_file=None):
    """What steps 1 and 2 should show for a configuration ``cfg`` of ``model``: its options, the units typed for units
    a record names as typed (``units_words``), the units row's third choice for a units file of its own
    (``units_file``), the model's file else, and ``listed``."""
    from pathlib import Path
    chi = bool(cfg.chi_mode)
    units = ("own", f"From the file {Path(units_file).name}") if units_file is not None else (
        ("typed", units_words) if units_words else ("file", ""))
    return (model, chi, cfg.chi_k_pad if chi else None, cfg.chi_max_cycles if chi else None, bool(cfg.reparam_rotate),
            *units, listed)


@pytest.mark.parametrize("case", list(_PUT_BACK))
def test_resume_puts_the_records_settings_on_the_steps_and_loads_its_prior_on_its_record(case, store, tmp_path,
                                                                                         monkeypatch, typed_listed):
    """A Resume after a reopening, the device check standing in for a graphics card, of a training kept on the
    processor: step 1 shows the record's model, kind, slots, lock-in limit and rotation, and its units as the record
    names them (the model's file; units typed; a units file of its own shown typed with its words, the step holding the
    file itself); step 2's list selects the record's bounds file, or none for limits typed by hand or a file of another
    folder, which the configuration handed in stands for; no step reads as changed; the prior is loaded on the
    configuration its record rebuilds, on the processor at the width its set was made with, whose identity is the
    record's own; the stage is handed the kept training alone, and the Resume's history keeps the units as step 1 holds
    them. Step 1's "In use" names the processor and the width the session now runs on. Nothing stops between the
    question and the stage. Step 2, read after it, names the prior the Resume loaded and what it was built on, has
    nothing to apply and says no error where the list selects no file, and says nothing of a bounds file of limits no
    file holds. Where the list selects the file the prior was built on, step 2 says it was built on the bounds file
    selected; where it selects none, the prior is compared with no file, in every set of facts the Resume hands step 2's
    foot as well as in the last, and none says what it was built on."""
    import re
    import torch
    from core import config
    from core.artifacts.identity import SimulationIdentity
    from core.Helpers import file_manager
    from core.gui.step_facts import units_words
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held, release=False)
    cfg, prior, model, listed, units, typed_units = _put_back(case, store, tmp_path)
    prior_load.release(SimpleNamespace(kind="prior", id=prior, name=f"prior_of_{model.lower()}",
                                       manifest=store.get("prior", prior)))
    posterior_load.release(SimpleNamespace(kind="posterior", id=held.posterior, name="zz_trained",
                                           manifest=store.get("posterior", held.posterior),
                                           posterior=SimpleNamespace(truncation=None)))
    kept = _a_kept_training(store, SimpleNamespace(prior=prior), cfg=cfg)
    card = config.DeviceConfig(device=torch.device("cuda"), dtype=torch.float32, batch_size=2 ** 11)
    monkeypatch.setattr(config, "detect_device", lambda: card)
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    inference.read_offers()
    handed_to_the_foot = []
    foot, set_facts = inference.prior_panel.foot, inference.prior_panel.foot.set_facts

    def record_facts(facts, *args, **kwargs):
        handed_to_the_foot.append([fact.sentence for fact in facts])
        return set_facts(facts, *args, **kwargs)

    monkeypatch.setattr(foot, "set_facts", record_facts)
    inference.resume_kept(kept)
    _settle(app, inference, posterior_load)
    assert inference.loads.why == "" and posterior_load.calls[-1][1] == {"resume_fit": kept, "if_name_taken": "unnamed"}
    typed = " ".join(typed_units) if typed_units else ""
    assert _on_the_steps(inference) == _as_made(cfg, model, listed, typed, units), _on_the_steps(inference)
    assert inference.config_panel.in_use_words()[1].endswith(
        "Runs on the processor as the resumed training was kept, 64 simulations at a time, until step 1 or step 2 is "
        "applied again."), inference.config_panel.in_use_words()
    held_units = str(units) if units is not None else typed_units
    assert inference.session.draft.units_override == held_units, inference.session.draft.units_override
    assert controller().model.spec.settings["options"]["units_override"] == (
        list(held_units) if isinstance(held_units, tuple) else held_units), "the history keeps other units"
    assert inference.config_panel.nothing_to_apply(), "step 1 shows other settings than it holds"
    assert inference.pending() == frozenset(), ("a step reads as changed after the Resume", inference.pending())
    if units is not None:
        assert inference.config_panel.in_use_words()[1].count(units_words(file_manager.parse_units_file(str(units))))
        assert "units of the rig.txt" in inference.config_panel.in_use_words()[1]
    handed = prior_load.calls[-1][0][0]
    stub = SimpleNamespace(fingerprint="0" * 16)
    assert (handed.hw.device.type, handed.hw.batch_size) == ("cpu", 64)
    assert SimulationIdentity.from_cfg(handed, stub, 64, 4).to_dict() == SimulationIdentity.from_cfg(
        cfg, stub, 64, 4).to_dict()
    assert prior_load.calls[-1][0][1] == prior, "the load was asked for another prior than the kept training's own"
    step_two = inference.prior_panel
    step_two.read_facts()
    said = [row.sentence.plain_text() for row in step_two.foot.facts.rows()]
    assert "Error. Choose a bounds file." not in said and step_two.nothing_to_apply(), ("step 2 is not done", said)
    assert step_two.foot.reason.text() == "Nothing to apply: these choices are in use.", step_two.foot.reason.text()
    built_on = listed or ("limits typed by hand" if case == "limits typed by hand" else cfg.sources["bounds"])
    assert step_two.in_use_words()[0] == f"prior_of_{model.lower()}", step_two.in_use_words()
    assert step_two.in_use_words()[1].startswith(f"Built on {built_on}, "), step_two.in_use_words()
    if listed:
        assert f"Fine. Built on {listed}, the bounds file selected." in said, said
    else:                      # no file selected, so the prior is compared with none: no fact of what it was built on
        assert not [line for line in said if re.match(r"\w+\. Built on ", line) or "the bounds file selected" in line], said
        assert handed_to_the_foot and not [facts for facts in handed_to_the_foot
                                           if any(line.startswith("Built on ") or "bounds file selected" in line.lower()
                                                  for line in facts)], (
            "a set of facts handed to step 2's foot during the Resume compared the prior with a file", handed_to_the_foot)
    if not listed:                                    # no file selected, so "This bounds file" names none shown
        assert not [line for line in said if line.startswith("Attention. This bounds file lists")], said
    if case == "limits typed by hand":
        assert [line for line in said if line.startswith("Attention. The limits typed by hand list f_scale")], said


@pytest.mark.parametrize("case", list(_PUT_BACK)[:4])
def test_continue_puts_the_runs_own_settings_on_the_steps(case, store, tmp_path, monkeypatch, typed_listed):
    """"Continue from batch N" after a reopening, for a training of Nadrowski on master.txt, of Hopf's first file, of
    the tier-1 box with units typed, slots 14, lock-in 6.5 and the frequency response, and of a units file of its own:
    step 1 shows the run's model, kind, slots, lock-in limit, rotation and units (that file as the units row's third
    choice, the draft holding its path); step 2's list selects its bounds file; the prior is loaded on the
    configuration step 2 builds of them, which is the run's own."""
    from core.artifacts.manifest import config_from_cfg
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, _posterior_load = _the_loads(monkeypatch, store, held)
    cfg, prior, model, listed, units, typed_units = _put_back(case, store, tmp_path)
    options = {"chi_mode": bool(cfg.chi_mode), "reparam_rotate": bool(cfg.reparam_rotate),
               "chi_k_pad": cfg.chi_k_pad if cfg.chi_mode else None,
               "chi_max_cycles": cfg.chi_max_cycles if cfg.chi_mode else None,
               "units_override": list(typed_units) if typed_units else str(units) if units is not None else None}
    _a_failed_training(store, tmp_path, held, handed={"model": model, "chi_mode": bool(cfg.chi_mode),
                                                       "options": options, "bounds": listed, "prior": prior})
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    assert home.next_button.text() == "&Continue from batch 236"
    home.next_button.click()
    inference = window.part("inference")
    _settle(app, inference)
    typed = " ".join(typed_units) if typed_units else ""
    assert (inference.loads.why, _on_the_steps(inference)) == ("", _as_made(cfg, model, listed, typed, units))
    held_units = str(units) if units is not None else typed_units
    assert inference.session.draft.units_override == held_units, inference.session.draft.units_override
    handed = prior_load.calls[-1][0][0]
    machine = ("device", "dtype", "run_size")             # the computer's, which step 2 builds on as it stands now
    made = {key: value for key, value in config_from_cfg(cfg).items() if key not in machine}
    loaded = {key: value for key, value in config_from_cfg(handed).items() if key not in machine}
    assert loaded == made, {key: (made[key], loaded.get(key)) for key in made if made[key] != loaded.get(key)}


def test_home_presses_the_pages_own_resume_for_a_training_of_this_launch(store, tmp_path, monkeypatch, typed_listed):
    """A training of this launch that fails in its fit, its set whole and its training kept, a posterior held: Home
    offers to resume it, not to fit again on the set its kept training trains on (the run's history names the set by
    its whole path), and its press opens the run's page and repeats the run's own call with the kept training named, no
    name asked, the session and its posterior as they were."""
    from core import orchestrator
    from core.SBI import fit_state
    from tests._fixtures import all_asked, forget_asked
    from tests._runs import note, to_the_fit
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    kept = _a_kept_training(store, held, name="retrain_7", batches=10_000)
    the_set = store.kind_dir("simulation") / fit_state.kept_fit(store, kept).parents["simulation"]
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    inference.continue_with(window._picks)
    _settle(app, inference)
    posterior, session = inference.session.posterior, inference.session
    reading = SimpleNamespace(checkpoint="new", batches_done=0, siblings="", sibling_diffs=(), cadence=50,
                              checkpoint_error=None, width=2048)
    monkeypatch.setattr(orchestrator, "training_reading", lambda *args, **kwargs: reading)
    monkeypatch.setattr(orchestrator, "matching_fits", lambda *args, **kwargs: ())
    training = StandIn()
    training.kept_fit = note(kept, 8)
    monkeypatch.setattr(orchestrator, "build_posterior", training)
    window.go_to("inference", "training")
    page = inference.posterior_panel
    page.show_view("training")
    page._names.name.setText("retrain_7")
    page._names.check_now()
    page.read_facts()
    page.foot.main_button.click()
    turn_until(app, training.started.is_set)
    to_the_fit(app, training, RunText(controller()), controller()._clock, the_set, [(8, 0)])
    training.fail(RuntimeError("the disk is full"))
    turn_until(app, lambda: not controller().is_live())
    window.go_to("home")
    assert (home.next_button.text(), home.next_link.isVisibleTo(home)) == ("&Resume", True)
    assert [offer.kind for offer in inference.offers() if not offer.why_not] == ["resume"], inference.offers()
    forget_asked()
    home.next_button.click()
    turn_until(app, lambda: len(training.calls) == 2)
    (args, kwargs), (again, given) = training.calls
    assert (again, given) == (args, {**kwargs, "resume_fit": kept}), "Home's press did not repeat the run's own call"
    assert (inference.session is session, inference.session.posterior is posterior, all_asked(),
            window.current_place()) == (True, True, [], ("inference", "training"))
    training.release(SimpleNamespace(kind="posterior", id="made", name="retrain_7", manifest=None,
                                     posterior=SimpleNamespace(truncation=None)))
    turn_until(app, lambda: not controller().is_live())


def test_a_whole_set_with_a_resumable_kept_training_on_it_is_resumed_not_fitted_again(store, tmp_path, monkeypatch,
                                                                                      typed_listed):
    """After a reopening, a training that failed with its set whole, its history naming the set by its whole path as
    the run's own line does, and a kept training on that set saved before the run's end: Home offers to resume the kept
    training, and nothing offers "Fit again"."""
    from core.SBI import fit_state
    held = _a_launch_before(store, tmp_path, monkeypatch)
    kept = _a_kept_training(store, held, batches=10_000, saved_at="2026-10-02T10:00:00+00:00")
    the_set = store.kind_dir("simulation") / fit_state.kept_fit(store, kept).parents["simulation"]
    _a_failed_training(store, tmp_path, held, batches=10_000, folder=the_set)
    window, home = _home_of_last_time(tmp_path)
    assert (home.next_heading.label.text(), home.next_button.text()) == ("Next: resume the training retrain_3",
                                                                         "&Resume")
    assert "fit_again" not in [offer.kind for offer in window.part("inference").offers()]


def test_the_past_view_of_a_training_to_continue_offers_its_continue_and_a_finished_run_offers_nothing(
        store, tmp_path, monkeypatch, typed_listed):
    """The page of a training to continue, opened from "Last runs" after a reopening, says "Continue from batch 236",
    and its press hands the window the offer to continue that run, as Home's button does; the page of an earlier run of
    the same records folder that finished offers nothing while that offer stands."""
    from tests._fixtures import write_history
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _a_failed_training(store, tmp_path, held)
    finished = "20261002T030211-training"
    write_history(tmp_path / "runs", id=finished, word="Training", name="retrain_2", place=["inference", "training"],
                  records_root=str(store.root), started=_at(2, 3, 2, 11), ended=_at(2, 9, 0), outcome="finished",
                  acknowledged=True)
    window, home = _home_of_last_time(tmp_path)
    assert home.next_button.text() == "&Continue from batch 236"
    window._open_run(_REOPENED)
    page = window.part("inference").posterior_panel
    past = page._past_view
    assert (past.continue_button.isVisibleTo(past), past.continue_button.text(), past.resume_button.isVisibleTo(past)) \
        == (True, "Continue from batch 236", False)
    pressed = []
    controller().offer_pressed.disconnect(window.offer_pressed)          # heard here alone: nothing is started
    controller().offer_pressed.connect(pressed.append)
    past.continue_button.click()
    controller().offer_pressed.disconnect(pressed.append)
    assert [(offer.kind, offer.run, offer.batch) for offer in pressed] == [("continue", _REOPENED, 236)], pressed
    window._open_run(finished)
    assert not any(button.isVisibleTo(past) for button in (past.continue_button, past.resume_button,
                                                           past.discard_kept_button)), "a finished run offers another's"


def test_fit_again_on_the_saved_simulations_from_home_and_the_training_page(store, tmp_path, monkeypatch, typed_listed):
    """A training that failed with its simulation set whole and no kept training on it: Home's button reads "Fit again
    on the saved simulations"; its press fills the forms from the run with "Only continue" chosen, the Training page's
    button reads the same once its reading finds the set of these settings whole, and that press hands the stage the
    policy that must continue."""
    from core import orchestrator
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _prior_load, posterior_load = _the_loads(monkeypatch, store, held)
    _a_failed_training(store, tmp_path, held, batches=10_000, rows=({"name": "num_runs", "value": 10_000},))
    reading = SimpleNamespace(checkpoint="resume_complete", batches_done=10_000, siblings="", sibling_diffs=(),
                              cadence=50, checkpoint_error=None, width=2048)
    monkeypatch.setattr(orchestrator, "training_reading", lambda *args, **kwargs: reading)
    monkeypatch.setattr(orchestrator, "matching_fits", lambda *args, **kwargs: ())
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    assert (home.next_heading.label.text(), home.next_button.text()) == ("Next: continue the training",
                                                                         "&Fit again on the saved simulations")
    home.next_button.click()
    inference = window.part("inference")
    _settle(app, inference)
    page = inference.posterior_panel
    page._names.name.setText("retrain_4")
    page._names.check_now()
    page.read_facts()
    assert (page.resume_choice.currentData(), page.foot.main_button.text()) == (
        "require", "&Fit again on the saved simulations")
    calls = len(posterior_load.calls)
    page.foot.main_button.click()
    turn_until(app, lambda: len(posterior_load.calls) > calls and not controller().is_live())
    assert posterior_load.calls[-1][1]["resume"] == "require"


def test_the_list_and_home_say_a_kept_training_in_whole_sentences(store, tmp_path, monkeypatch, typed_listed):
    """A kept training's row says its label and how it stopped, and its sentence names the prior it trains on, as Home's
    sentence of its Resume does; the Delete question counts the epochs it deletes, "1 epoch" for one, and none for a
    record that names no count; an unnamed prior is named as Records names it, by when it was made; Home's heading
    for an unnamed kept training reads as a sentence; a Fit again that lets the session go says so on its button;
    after a Delete the keyboard is on the next row's Resume, else the row's before, else the step's heading."""
    from dataclasses import replace
    from PySide6.QtWidgets import QApplication
    from core.gui import continuing
    from tests._fixtures import _nad_cfg, _prior_artifact, asked, choose
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    kept = _a_kept_training(store, held)
    window, home = _home_of_last_time(tmp_path)
    window.go_to("inference", "training")
    inference = window.part("inference")
    page = inference.posterior_panel
    row = _row_of(page, kept)
    assert row["label"].text() == "retrain_3: kept when stopped"
    assert "It trains on the simulation set " in row["sentence"].text() and row["sentence"].text().count(
        " and the prior retrain_prior. ") == 1, row["sentence"].text()
    window.go_to("home")
    assert home._next_sentence.plain_text() == row["sentence"].text()
    window.go_to("inference", "training")
    choose(monkeypatch, words="Keep it")
    row["delete"].click()
    assert asked().sentence == "The 7 epochs kept are deleted; the next training starts from its first epoch."
    one = _a_kept_training(store, held, name="one_pass", passes=1)
    page.foot.check_again.click()
    _row_of(page, one)["delete"].click()
    assert asked().sentence == "The 1 epoch kept is deleted; the next training starts from its first epoch."
    listed = page.kept_offers
    with monkeypatch.context() as uncounted:             # a record that names no count of its epochs
        uncounted.setattr(page, "kept_offers", lambda: tuple(replace(offer, epoch=None) for offer in listed()))
        _row_of(page, one)["delete"].click()
    assert asked().sentence == "The epochs kept are deleted; the next training starts from its first epoch."
    unnamed_prior = _prior_artifact(store, _nad_cfg(), name="").id
    nameless = _a_kept_training(store, SimpleNamespace(prior=unnamed_prior), name="")
    page.foot.check_again.click()
    said = _row_of(page, nameless)["sentence"].text()
    assert " and the unnamed prior, " in said and "Unnamed prior" not in said, said
    window.go_to("home")
    newest = continuing.for_home(inference.offers())
    assert newest.kept == nameless and home.next_heading.label.text() == (
        f"Next: resume the {newest.label[:1].lower()}{newest.label[1:]}"), home.next_heading.label.text()
    assert home.next_heading.label.text().startswith("Next: resume the unnamed unfinished training, ")
    with _in_front(window):
        window.go_to("inference", "training")
        choose(monkeypatch, words="Delete it")
        order = [offer.kept for offer, _parts in page._kept_rows]
        _row_of(page, order[1])["delete"].click()
        turn_until(qt_app(), lambda: QApplication.focusWidget() is _row_of(page, order[2])["resume"])
        rest = [offer.kept for offer, _parts in page._kept_rows]
        _row_of(page, rest[-1])["delete"].click()
        turn_until(qt_app(), lambda: QApplication.focusWidget() is _row_of(page, rest[-2])["resume"])
        for ident in [offer.kept for offer, _parts in page._kept_rows]:
            _row_of(page, ident)["delete"].click()
        turn_until(qt_app(), lambda: QApplication.focusWidget() is page.help_button)


def test_after_a_delete_the_keyboard_stands_where_the_row_stood_whatever_the_row_said(store, tmp_path, monkeypatch,
                                                                                      typed_listed):
    """After a Delete the keyboard stands where the deleted row stood: on the first button of the row now in its place,
    its "Delete" when that row offers no Resume, though the row before offers one; with no row after it, on the first
    button of the row before; with none left, on the step's heading. A row that said why its Resume was refused is
    placed after as any other. The keyboard is elsewhere before each Delete, so that only the page can bring it
    there."""
    from PySide6.QtWidgets import QApplication
    from core import config
    from tests._fixtures import choose
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    first = _a_kept_training(store, held, name="retrain_1", saved_at="2026-10-03T10:00:00+00:00")
    refused = _a_kept_training(store, held, name="retrain_2", config={"device": "cuda"},
                               saved_at="2026-10-02T10:00:00+00:00")
    last = _a_kept_training(store, held, name="retrain_3", identity={"libraries": {"torch": "0.0"}},
                            saved_at="2026-10-01T10:00:00+00:00")
    monkeypatch.setattr(config, "detect_device", config.cpu_device)      # the card it was trained on is gone
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    with _in_front(window):
        window.go_to("inference", "training")
        page = window.part("inference").posterior_panel
        assert [offer.kept for offer, _parts in page._kept_rows] == [first, refused, last]
        assert not _row_of(page, last)["resume"].isVisibleTo(page.kept_block), "the last row offers a Resume"
        _row_of(page, refused)["resume"].click()
        assert page._said_on_row.get(refused) and not _row_of(page, refused)["resume"].isVisibleTo(page.kept_block)
        choose(monkeypatch, words="Delete it")

        def where() -> tuple:
            """The row and the words of what holds the keyboard."""
            held = QApplication.focusWidget()
            return (next((offer.kept for offer, parts in page._kept_rows if held in parts.values()), None),
                    getattr(held, "text", lambda: "")())

        for deleted, lands in ((refused, lambda: _row_of(page, last)["delete"]),
                               (last, lambda: _row_of(page, first)["resume"]), (first, lambda: page.help_button)):
            page.foot.check_again.setFocus()                         # the keyboard elsewhere than the list
            assert QApplication.focusWidget() is page.foot.check_again, "the test proves nothing"
            _row_of(page, deleted)["delete"].click()
            try:
                turn_until(app, lambda: QApplication.focusWidget() is lands())
            except AssertionError:
                pytest.fail(f"after the Delete of {deleted} the keyboard is on {where()}")


def test_fit_again_asks_with_its_own_words_before_it_lets_the_session_go(store, tmp_path, monkeypatch, typed_listed):
    """"Fit again on the saved simulations" while the session holds a record asks first, the answer that lets it go
    saying "Fit again and start a new session"."""
    from core.gui import continuing
    from tests._fixtures import asked, choose
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    _a_failed_training(store, tmp_path, held, batches=10_000)
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    inference.continue_with(window._picks)
    _settle(app, inference)
    inference.read_offers()
    offer = continuing.for_home(inference.offers())
    choose(monkeypatch, words="Keep this session")
    assert offer.kind == "fit_again" and inference.continue_from(offer) is None
    assert (asked().title, set(asked().answers)) == ("Fit again on the saved simulations?",
                                                    {"Keep this session", "Fit again and start a new session"})


def test_a_delete_the_store_refuses_and_a_kept_training_gone_since_the_list_are_said_on_the_row(store, tmp_path,
                                                                                               monkeypatch,
                                                                                               typed_listed):
    """A Delete the store refuses is said on the kept training's row in the store's own words, the training kept; a
    Resume of a kept training deleted since the list was read is said on its row, and nothing is applied or loaded."""
    from core.artifacts import ArtifactStore
    from core.refusals import Refusal
    from tests._fixtures import choose
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held, release=False)
    kept, other = _a_kept_training(store, held), _a_kept_training(store, held, name="retrain_5")
    window, _home = _home_of_last_time(tmp_path)
    window.go_to("inference", "training")
    inference = window.part("inference")
    page = inference.posterior_panel
    refused = "the kept training is being trained by a running process; it is not deleted"

    def held_by_another(self, kind, ident, **kwargs):
        raise Refusal(refused, field="resume_fit")

    choose(monkeypatch, words="Delete it")
    with monkeypatch.context() as during:
        during.setattr(ArtifactStore, "delete", held_by_another)
        _row_of(page, kept)["delete"].click()
    assert (_row_of(page, kept)["why"].text(), _row_of(page, kept)["why"].isVisibleTo(page.kept_block)) == (
        refused, True)
    assert kept in [row.id for row in store.list("fit")]
    store.delete("fit", other)
    _row_of(page, other)["resume"].click()
    said = page._said_on_row.get(other, "")
    assert said and _row_of(page, other)["why"].text() == said, page._said_on_row
    assert (prior_load.calls, posterior_load.calls, inference.session.draft) == ([], [], None)


def test_the_name_asked_at_resume_is_checked_as_the_store_checks_a_posteriors_name(store, tmp_path, monkeypatch,
                                                                                   typed_listed):
    """The name a Resume asks for an unnamed kept training is checked as it is typed, by the store's own rule: one with
    a space, one shaped like a record's id and one a posterior holds each keep the question open with the reason in the
    window's words under the line and its "Resume" greyed, so the question is left as "Cancel" leaves it: nothing
    starts and the session is kept."""
    from tests._dialogs import answer_in_turn
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held)
    kept = _a_kept_training(store, held, name="")
    window, _home = _home_of_last_time(tmp_path)
    inference = window.part("inference")
    inference.read_offers()
    before = inference.session
    from core.gui.widgets.form import NAME_ID_TEXT, NAME_SHAPE_TEXT
    for typed, reason in (("retrain 9", NAME_SHAPE_TEXT), ("20261003T030211", NAME_ID_TEXT),
                          ("zz_trained", "The name 'zz_trained' is taken by another posterior. Choose another name.")):
        seen = []

        def typed_in(dialog, typed=typed, seen=seen):
            dialog.field.setText(typed)
            seen.append((dialog.wrong, dialog.other_button.isEnabled()))

        answer_in_turn(monkeypatch, typed_in)                # the line typed, then left as "Cancel" leaves it
        assert inference.resume_kept(kept) is None, typed
        (wrong, enabled), = seen
        assert (wrong, enabled) == (reason, False), (typed, wrong, enabled)
        assert (prior_load.calls, posterior_load.calls, inference.session is before) == ([], [], True)


def _the_question_as_judged(names, seen):
    """What a question that asks for a line answers with ``names`` typed in turn: it is shown, off the screen, and for
    the line as it opened and then for each name, its height, where its answers stand and what is wrong, kept in
    ``seen``; then left as "Cancel" leaves it."""
    from PySide6.QtCore import QPoint, Qt

    def judged(dialog) -> None:
        dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        dialog.show()
        for name in (None, *names):
            if name is not None:
                dialog.field.setText(name)
            qt_app().processEvents()
            seen.append((dialog.wrong, dialog.height(), dialog.safe_button.mapTo(dialog, QPoint(0, 0)).y()))
        dialog.hide()

    return judged


def _lines_of(dialog_message, sentence) -> int:
    """How many lines ``sentence`` takes where a question says what is wrong with its line."""
    dialog_message.setText(sentence)
    return dialog_message.heightForWidth(dialog_message.width()) // dialog_message.fontMetrics().height()


@pytest.mark.parametrize("factor", [1.0, 1.5])
def test_name_this_training_keeps_the_room_of_the_stores_rule_from_the_moment_it_opens(factor, store, tmp_path,
                                                                                      monkeypatch, typed_listed):
    """In the program's own lettering the store's rule of a name takes more than one line in "Name this training", at
    both text sizes; the question holds the room of the taller of its two rules from the moment it opens, so a name of
    the wrong shape, one shaped like a record's id, a name another posterior holds and a free one each leave the
    question and its answers where they stood. The program's font is put back."""
    from PySide6.QtGui import QFont
    from core.gui import fonts
    from core.gui.widgets.form import NAME_ID_TEXT, NAME_SHAPE_TEXT
    from tests._dialogs import answer_in_turn
    from tests._look_helpers import _the_look, text_size
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    kept = _a_kept_training(store, held, name="")
    app, seen = qt_app(), []
    font = QFont(app.font())
    try:
        with text_size(factor), _the_look(False):
            fonts.load_app_font(app)
            window, _home = _home_of_last_time(tmp_path)
            inference = window.part("inference")
            inference.read_offers()
            room = []

            def measured(dialog) -> None:
                _the_question_as_judged(("retrain 9", "20261003T030211", "zz_trained", "retrain_9"), seen)(dialog)
                room.append(_lines_of(dialog.field_message, NAME_SHAPE_TEXT))

            answer_in_turn(monkeypatch, measured)
            assert inference.resume_kept(kept) is None
            window.hide()
    finally:
        app.setFont(font)
    taken = "The name 'zz_trained' is taken by another posterior. Choose another name."
    assert [wrong for wrong, _height, _answers in seen] == ["", NAME_SHAPE_TEXT, NAME_ID_TEXT, taken, ""], seen
    assert room[0] >= 2, (factor, room, "the store's rule takes one line here")
    assert len({(height, answers) for _wrong, height, answers in seen}) == 1, (factor, seen)


def test_home_takes_the_reopenings_path_once_the_pages_call_can_no_longer_start(store, tmp_path, monkeypatch,
                                                                                typed_listed):
    """A training of this launch that failed with batches saved, whose page offers "Continue from batch N": once step 1
    has been applied again, the page's own call can no longer start, the run is no longer offered as the page's, and
    Home's press takes the reopening's path at once, which shows the Training step's form in place of that run's
    page."""
    from core import orchestrator
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, _posterior_load = _the_loads(monkeypatch, store, held)
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    inference.load_chain("NADROWSKI", {"chi_mode": False}, "master.txt", held.prior, None)
    _settle(app, inference)
    reading = SimpleNamespace(checkpoint="new", batches_done=0, siblings="", sibling_diffs=(), cadence=50,
                              checkpoint_error=None, width=2048)
    monkeypatch.setattr(orchestrator, "training_reading", lambda *args, **kwargs: reading)
    monkeypatch.setattr(orchestrator, "matching_fits", lambda *args, **kwargs: ())
    training = StandIn()
    monkeypatch.setattr(orchestrator, "build_posterior", training)
    window.go_to("inference", "training")
    page = inference.posterior_panel
    page.show_view("training")
    page._names.name.setText("retrain_7")
    page._names.check_now()
    page.read_facts()
    page.foot.main_button.click()
    turn_until(app, training.started.is_set)
    for line in (_BUDGET, _ROTATING, _ROTATED, _writing(_set_of(tmp_path, 236))):
        training.say(line)
    training.fail(RuntimeError("the disk is full"))
    turn_until(app, lambda: not controller().is_live())
    run = controller().status.run
    assert controller().offered(run)
    assert inference.config_panel.apply_quietly("NADROWSKI", {"chi_mode": False})
    assert not controller().offered(run), "a call that can no longer start is offered as the page's"
    window.go_to("home")
    assert page.results.currentWidget() is page.run_view, "the run's page was not the page's own"
    prior_load.release(SimpleNamespace(kind="prior", id=held.prior, name="retrain_prior",
                                       manifest=store.get("prior", held.prior)))
    home.next_button.click()
    landed = (window.current_place(), page.results.currentWidget() is page.figures)
    _settle(app, inference)
    assert landed == (("inference", "training"), True), ("the press left the run's page in sight", landed)
    assert (inference.loads.why, len(training.calls)) == ("", 1), inference.loads.why


def test_a_past_view_offers_nothing_while_a_run_is_live(store, tmp_path, monkeypatch, typed_listed):
    """While a run of another part is live, a past view opened offers nothing; one opened before it began hands the
    window nothing at its press and says a run is live, and its "Discard" deletes nothing and says the same."""
    from core.gui.panels.inference_tabs import InferPanel
    from core.gui.step_facts import LIVE_TEXT
    from tests._fixtures import choose
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    kept = _a_kept_training(store, held)
    _a_failed_training(store, tmp_path, held, batches=10_000, kept=kept)
    window, _home = _home_of_last_time(tmp_path)
    window._open_run(_REOPENED)
    page = window.part("inference").posterior_panel
    past = page._past_view
    assert past.resume_button.isVisibleTo(past) and past.discard_kept_button.isVisibleTo(past)
    pressed = []
    controller().offer_pressed.connect(pressed.append)
    choose(monkeypatch, other=True)                     # were it asked, the question's answer that deletes
    try:
        with running(window.panel(InferPanel)):
            past.resume_button.click()
            assert (pressed, past.notice.text()) == ([], LIVE_TEXT)
            past.discard_kept_button.click()
            assert kept in [row.id for row in store.list("fit")] and past.notice.text() == LIVE_TEXT
            window._open_run(_REOPENED)
            assert not past.resume_button.isVisibleTo(past) and not past.discard_kept_button.isVisibleTo(past)
    finally:                                 # the process's one run controller is left with the listeners it had
        controller().offer_pressed.disconnect(pressed.append)
    turn_until(qt_app(), lambda: not controller().is_live())


def test_the_rail_keeps_a_kept_training_when_parameter_inference_opens_at_another_step(store, tmp_path, monkeypatch,
                                                                                       typed_listed):
    """A kept training read by Home: Parameter inference opened first at step 1, from the rail, keeps the Training row's
    "Unfinished" from the window's reading, before the screen reads for itself."""
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _a_kept_training(store, held)
    window, _home = _home_of_last_time(tmp_path)
    said = "Step 3, Training. Unfinished: training kept after epoch 7"
    assert window.shell.rail.row("training").accessibleName() == said
    window.go_to("inference", "model")
    assert window.shell.rail.row("training").accessibleName() == said


def _a_kept_round_left(store, tmp_path, monkeypatch, *, name="retrain_round1", passes=41, saved_at=None):
    """What a launch before this one left, a kept narrowing round of its prior among it, narrowed from its posterior
    around the observation cell_b of the test's store, that can be resumed: (the launch's records, the round's id)."""
    from tests._fixtures import _nad_cfg, region_dict, write_observation
    held = _a_launch_before(store, tmp_path, monkeypatch)
    observed = write_observation(store, _nad_cfg(), name="cell_b")
    kept = _a_kept_training(store, held, name=name, passes=passes, region=region_dict(), saved_at=saved_at,
                            parents={"parent_posterior": held.posterior, "observation": observed})
    return held, kept


def test_a_kept_rounds_row_on_its_page_offers_resume_and_delete(store, tmp_path, monkeypatch):
    """After a reopening the Narrowing round step lists a kept round under what is in use: its label and how it
    stopped, what it says, what a Resume loads and puts in use, then "Resume" and "Delete", stops of the Tab key after
    the heading's buttons and before the form, and no command line. "Delete" asks first, "Keep it" preselected, and on
    the other answer deletes the kept round and reads the list again."""
    from tests._dialogs import all_asked, choose, forget_asked
    held, kept = _a_kept_round_left(store, tmp_path, monkeypatch)
    window, _home = _home_of_last_time(tmp_path)
    window.go_to("inference", "narrowing")
    page = window.part("inference").tsnpe_panel
    (offer, parts), = page._kept_rows
    assert offer.kept == kept and page.kept_block.isVisibleTo(page)
    assert parts["label"].text().startswith("retrain_round1: ")
    assert parts["loads"].text() == ("Resume loads the posterior zz_trained, its prior retrain_prior and the "
                                     "observation cell_b, and puts them in use.")
    said = " ".join(part.text() for part in (parts["label"], parts["sentence"], parts["loads"]))
    assert "python -m core" not in said and "around the observation cell_b" in said, said
    assert parts["resume"].isVisibleTo(page.kept_block) and parts["delete"].isVisibleTo(page.kept_block)
    assert page.region_stops() == [parts["resume"], parts["delete"]]
    start = page.head.findChildren(QPushButton)[-1]
    at, chain = start.nextInFocusChain(), []
    while at is not start and len(chain) < 500:
        chain.append(at)
        at = at.nextInFocusChain()
    first = page.form.first_control()
    assert chain.index(parts["resume"]) < chain.index(parts["delete"]) < chain.index(first)
    forget_asked()
    parts["delete"].click()
    asked, = all_asked()
    assert (asked.title, asked.sentence, asked.answers, asked.default) == (
        "Delete this kept narrowing round?", "The 41 epochs kept are deleted; the next narrowing round with these "
        "settings starts its fit from the first epoch.", ("Delete it", "Keep it"), "Keep it")
    assert [row.id for row in store.list("fit")] == [kept]
    choose(monkeypatch, other=True)
    parts["delete"].click()
    assert store.list("fit") == [] and page._kept_rows == [] and not page.kept_block.isVisibleTo(page)


@pytest.mark.parametrize("passes, said", [
    (1, "The 1 epoch kept is deleted; the next narrowing round with these settings starts its fit from the first epoch."),
    (0, "The epochs kept are deleted; the next narrowing round with these settings starts its fit from the first "
        "epoch.")], ids=["one epoch", "epochs not counted"])
def test_deleting_a_kept_round_says_the_epochs_it_deletes(passes, said, store, tmp_path, monkeypatch):
    """"Delete" on a kept round's row says how many epochs it deletes: one in the singular, and none counted without a
    number."""
    from tests._dialogs import all_asked, forget_asked
    _held, _kept = _a_kept_round_left(store, tmp_path, monkeypatch, passes=passes)
    window, _home = _home_of_last_time(tmp_path)
    window.go_to("inference", "narrowing")
    (_offer, parts), = window.part("inference").tsnpe_panel._kept_rows
    forget_asked()
    parts["delete"].click()
    asked, = all_asked()
    assert (asked.title, asked.sentence) == ("Delete this kept narrowing round?", said), asked.sentence


def _scrolled_away(window, page) -> None:
    """The round's page scrolled to the end of its body, then another step shown: its kept round's row out of sight."""
    window.go_to("inference", "narrowing")
    for _ in range(3):
        QApplication.processEvents()
    bar = page.scroller.verticalScrollBar()
    assert bar.maximum() > 0, "the round's page does not scroll at this size"
    bar.setValue(bar.maximum())
    window.go_to("inference", "model")


def _whole_in_view(page, part) -> bool:
    """Whether the whole of ``part`` stands in the viewport of its page's body."""
    viewport = page.scroller.viewport()
    top = part.mapTo(viewport, QPoint(0, 0)).y()
    return top >= 0 and top + part.height() <= viewport.height()


def test_home_leads_to_a_kept_round_on_its_page(store, tmp_path, monkeypatch):
    """A kept narrowing round after a reopening: Home names it and offers "Open Narrowing round", which opens the
    Narrowing round step with the round's row in sight and the keyboard on its "Resume", and resumes nothing: no run
    starts and nothing is loaded. A kept training still resumes from Home."""
    from datetime import datetime, timedelta, timezone
    from core.gui.run.controller import RunController
    from tests._window_helpers import in_front
    held, kept = _a_kept_round_left(store, tmp_path, monkeypatch,
                                    saved_at=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat())
    training = _a_kept_training(store, held, name="retrain_3")
    started = []
    monkeypatch.setattr(RunController, "dispatch", lambda self, *args, **kwargs: started.append(args) or False)
    window, home = _home_of_last_time(tmp_path)
    assert (home.next_heading.label.text(), home.next_button.text(), home.next.action) == (
        "Next: resume the narrowing round retrain_round1", "&Open Narrowing round", "open_round")
    with in_front(window):
        inference = window.part("inference")
        page = inference.tsnpe_panel
        _scrolled_away(window, page)
        window.go_to("home")
        home.next_button.click()
        for _ in range(5):
            QApplication.processEvents()
        (offer, parts), = page._kept_rows
        assert inference.current_step() == "narrowing" and offer.kept == kept
        assert QApplication.focusWidget() is parts["resume"], QApplication.focusWidget()
        assert _whole_in_view(page, parts["row"]), "the kept round's row is not in sight"
    assert started == [] and not controller().is_live() and inference.session.draft is None
    store.delete("fit", kept, force=True)
    inference.read_offers()
    window.go_to("home")
    assert (home.next.action, home.next.offer.kept, home.next_button.text()) == ("resume", training, "&Resume")


def test_the_past_view_of_a_reopened_kept_round_offers_its_resume(store, tmp_path, monkeypatch):
    """The page of a narrowing round that failed in its fit, opened from "Last runs" after a reopening, offers "Resume
    the training" for the round it kept, as Home and the round's list do, and neither "Discard" nor "Continue"; under
    its sentence it says what a Resume loads and puts in use, in the words of the round's row. Its press is Home's, and
    the window hands the kept round to Parameter inference's resume of a round."""
    from core.gui.screens.inference_screen import InferenceScreen
    from tests._fixtures import write_history, write_simulation_set
    _held, kept = _a_kept_round_left(store, tmp_path, monkeypatch)
    folder = write_simulation_set(store.kind_dir("simulation"), {"reopened": "kept", "name": "retrain_round1"}, 4,
                                  complete=True)                  # the kept round's own set, whole
    run = "20261003T030211-narrowing-round"
    write_history(tmp_path / "runs", id=run, word="Narrowing round", name="retrain_round1",
                  place=["inference", "narrowing"], records_root=str(store.root), started=_at(3, 3, 2, 11),
                  ended=_at(3, 9, 0), outcome="failed", acknowledged=True,
                  simulation_set={"folder": str(folder), "batches": 4, "at_start": 0, "at_end": 4},
                  settings=None, fit={"kept_id": kept})
    window, _home = _home_of_last_time(tmp_path)
    window._open_run(run)
    page = window.part("inference").tsnpe_panel
    past = page._past_view
    assert past is not None and page.results.currentWidget() is past
    assert (past.resume_button.isVisibleTo(past), past.discard_kept_button.isVisibleTo(past),
            past.continue_button.isVisibleTo(past)) == (True, False, False), "the past view of the round offers no Resume"
    (offer, parts), = page._kept_rows
    assert (past.notice.text(), past.notice.isVisibleTo(past)) == (offer.loads, True) and offer.loads == (
        "Resume loads the posterior zz_trained, its prior retrain_prior and the observation cell_b, and puts them in "
        "use.") and parts["loads"].text() == offer.loads, "the past view does not say what the round's Resume loads"
    resumed = []
    monkeypatch.setattr(InferenceScreen, "resume_round", lambda screen, ident: resumed.append(ident))
    past.resume_button.click()
    assert resumed == [kept], "the past view's Resume did not reach the round's own resume"


def test_a_kept_rounds_offer_resumes_from_its_record_while_this_launch_still_offers_its_run(monkeypatch):
    """A kept narrowing round's offer is resumed from its record by Parameter inference's resume of a round, though
    the run that kept it is one this launch still offers on its page: the press never takes that run's own continue
    or resume, which are a training's."""
    from core.gui.run.controller import RunController
    from core.gui.screens.inference_screen import InferenceScreen
    qt_app()
    window = build_window()
    offer = SimpleNamespace(kind="round", run="20261003T030211-narrowing-round", kept="20261003T090000",
                            step="narrowing")
    pressed = []
    monkeypatch.setattr(RunController, "offered", lambda held, run: run == offer.run)
    monkeypatch.setattr(RunController, "continue_run", lambda held, run: pressed.append(("continue", run)))
    monkeypatch.setattr(RunController, "resume_training", lambda held, run: pressed.append(("resume", run)))
    monkeypatch.setattr(InferenceScreen, "resume_round", lambda screen, ident: pressed.append(("round", ident)))
    window.offer_pressed(offer)
    assert pressed == [("round", offer.kept)], pressed


@pytest.mark.parametrize("gone", ["the posterior it narrows", "its prior", "its observation"])
def test_a_kept_round_whose_records_are_gone_is_offered_nowhere_and_says_why(gone, store, tmp_path, monkeypatch):
    """A kept narrowing round whose posterior it narrows, whose prior or whose observation is no longer in Records,
    after a reopening, a run's history naming it: Home passes over it; its row on the Narrowing round step offers no
    "Resume" and says why before any press, in the words its Resume's refusal says, says nothing of what a resume does,
    and keeps "Delete"; and the past view of the run that kept it offers nothing and, under the run's own sentence,
    which says what the run kept when it was stopped, says that it cannot be resumed now, why, and where it can be
    deleted."""
    from core.SBI import fit_state
    from tests._fixtures import write_history, write_simulation_set
    held, kept = _a_kept_round_left(store, tmp_path, monkeypatch)
    folder = write_simulation_set(store.kind_dir("simulation"), {"reopened": "kept", "name": "retrain_round1"}, 4,
                                  complete=True)                  # the kept round's own set, whole
    run = "20261003T030211-narrowing-round"
    write_history(tmp_path / "runs", id=run, word="Narrowing round", name="retrain_round1",
                  place=["inference", "narrowing"], records_root=str(store.root), started=_at(3, 3, 2, 11),
                  ended=_at(3, 9, 0), outcome="stopped", acknowledged=True, stage="Fitting",
                  simulation_set={"folder": str(folder), "batches": 4, "at_start": 0, "at_end": 4},
                  settings=None, fit={"kept_id": kept, "passes": 41})
    if gone == "the posterior it narrows":
        store.delete("posterior", held.posterior, force=True)
        said = f"The posterior it narrows, {held.posterior}, is no longer in Records."
    elif gone == "its prior":
        store.delete("prior", held.prior, force=True)
        said = "The prior it was trained with is no longer in Records."
    else:
        store.delete("observation", fit_state.kept_fit(store, kept).parents["observation"], force=True)
        said = "The observation it was trained around is no longer in Records."
    window, home = _home_of_last_time(tmp_path)
    assert home.next.action != "open_round" and getattr(home.next.offer, "kept", None) != kept, (
        "Home leads to the kept round", home.next)
    window.go_to("inference", "narrowing")
    inference = window.part("inference")
    page = inference.tsnpe_panel
    (offer, parts), = page._kept_rows
    assert offer.kept == kept
    block = page.kept_block
    assert (parts["why"].text(), parts["why"].isVisibleTo(block), parts["resume"].isVisibleTo(block),
            parts["delete"].isVisibleTo(block), parts["loads"].isVisibleTo(block)) == (
        said, True, False, True, False), parts["why"].text()
    _said_with_no_resume(parts["sentence"], "It was kept when stopped after epoch 41")
    assert inference.resume_round(kept) is None and page._said_on_row.get(kept) == said, (
        "the press refuses in other words than the row's", page._said_on_row)
    window._open_run(run)
    past = page._past_view
    assert past is not None and page.results.currentWidget() is past
    assert not any(button.isVisibleTo(past) for button in (past.resume_button, past.discard_kept_button,
                                                           past.continue_button)), "the past view offers a button"
    _the_then_above_the_now(past, "; the training is kept up to epoch 41, so you can resume it.",
                            f"It cannot be resumed now. {said} It can be deleted under 'Kept narrowing rounds' in "
                            "step 6, Narrowing round.")


# ── Home's presses, the load view's order ──
def test_the_load_view_lists_the_saved_posteriors_before_the_kept_trainings(store, tmp_path, monkeypatch, typed_listed):
    """The kept trainings stand under what the step holds while a training is set up, beside the choice to start one;
    in the load view, which is for the saved posteriors, they stand after them, on the page and in the Tab key's
    order."""
    held = _a_launch_before(store, tmp_path, monkeypatch)
    kept = _a_kept_training(store, held)
    window, _home = _home_of_last_time(tmp_path)
    window.go_to("inference", "training")
    page = window.part("inference").posterior_panel
    row, body = _row_of(page, kept), page._body

    def chain_from(start):
        at, found = start.nextInFocusChain(), []
        while at is not start and len(found) < 500:
            found.append(at)
            at = at.nextInFocusChain()
        return found

    assert body.indexOf(page.kept_block) == body.indexOf(page.in_use) + 1
    first = page.form.first_control()
    order = chain_from(page.head.findChildren(QPushButton)[-1])
    assert order.index(row["resume"]) < order.index(first), "the setup view's list is not before its form"
    page.show_view("load")
    qt_app().processEvents()
    listed = page.post_picker.combo
    assert body.indexOf(page.kept_block) == body.indexOf(page.form) + 1, "the load view's kept trainings stand first"
    assert page.kept_block.mapTo(page, QPoint(0, 0)).y() > listed.mapTo(page, QPoint(0, 0)).y()
    order = chain_from(page.head.findChildren(QPushButton)[-1])
    assert order.index(listed) < order.index(row["resume"]) < order.index(page.scroller), (
        "the load view's Tab order does not reach the saved posteriors before the kept trainings")
    page.show_view("training")
    assert body.indexOf(page.kept_block) == body.indexOf(page.in_use) + 1


@pytest.mark.parametrize("offered", ["continue", "resume", "a resume refused", "a resume of a training gone since"])
def test_a_press_on_home_shows_the_steps_form_after_the_runs_page_was_seen(offered, store, tmp_path, monkeypatch,
                                                                           typed_listed):
    """"Continue from batch N", and "Resume", pressed on Home after that run's page was seen in the same launch: the
    Training step is shown with its form, not the page of the run that is over, which stays as it was behind "How the
    run went". So too for a Resume refused before anything is read, its prior deleted since, and for one whose kept
    training is gone since the list was read: each says why on its row, with the form in sight."""
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _prior_load, posterior_load = _the_loads(monkeypatch, store, held)
    kept = _a_kept_training(store, held) if offered != "continue" else None
    _a_failed_training(store, tmp_path, held, acknowledged=False, kept=kept,
                       outcome="failed" if offered == "continue" else "stopped")
    window, home = _home_of_last_time(tmp_path)
    page = window.part("inference").posterior_panel
    window._open_run(_REOPENED)
    assert page.results.currentWidget() is page.past_view, "the run's page was not seen"
    window.go_to("home")
    window.part("inference").read_offers()
    window.go_to("home")
    if offered == "continue":
        assert home.next_button.text() == "&Continue from batch 236"
    else:
        assert home.next_button.text() == "&Resume"
    if offered == "a resume refused":
        store.delete("prior", held.prior, force=True)
    elif offered == "a resume of a training gone since":
        store.delete("fit", kept, force=True)
    choose(monkeypatch, other=True)
    home.next_button.click()
    landed = (window.current_place(), page.results.currentWidget() is page.figures)
    if offered in ("continue", "resume"):
        _settle(qt_app(), window.part("inference"), posterior_load if offered == "resume" else None)
    assert landed == (("inference", "training"), True), ("the press landed on the run's page, not the form", landed)
    if offered == "a resume refused":
        assert _row_of(page, kept)["why"].text() == "The prior it was trained with is no longer in Records."
    elif offered == "a resume of a training gone since":
        assert _row_of(page, kept)["why"].text(), "the row says nothing of why"


def test_continue_with_these_asks_first_before_it_sets_choices_not_applied(store, tmp_path, monkeypatch, typed_listed):
    """"Continue with these" sets step 1's form to what was in use last time. A choice made there and not applied, that
    it would set to another (the model, the experiment, the statistic sets, the plan shown), is asked about first,
    each in a line, "Keep what is there" preselected; kept, nothing is applied or loaded and the form is as it was;
    answered, the press goes on. A value at its usual one, or put back from last time, is no choice of a person's:
    with only those, nothing is asked."""
    from tests._dialogs import forget_asked
    held = _a_launch_before(store, tmp_path, monkeypatch, plan="# Training\nnum_runs = 9000\n")
    _the_loads(monkeypatch, store, held, sets=True)
    (held.folder / "other.txt").write_bytes(b"# Training\nnum_runs = 7000\n")
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    step_one = inference.config_panel
    step_one.read_facts()
    step_one.plan_choice.showPopup()
    step_one.plan_choice.hidePopup()
    step_one.plan_choice.setCurrentIndex(step_one.plan_choice.findData("other"))
    step_one.experiment_choice.setCurrentIndex(step_one.experiment_choice.findData("largest"))
    step_one.sets_choice.features_box.setChecked(True)
    inference.posterior_panel.form.rows["num_runs"].set_value(9500)
    window.go_to("home")
    forget_asked()
    choose(monkeypatch, default=True)
    home.next_button.click()
    question = asked()
    assert (question.title, question.sentence, set(question.answers), question.default) == (
        "Continue with these?", "This applies and loads what was in use last time. It sets these, which were chosen "
        "on the forms and not applied:", {"Keep what is there", "Continue with these"}, "Keep what is there"), question
    assert question.items == ("Plan: other becomes zz_last", "Experiment for training: largest becomes development",
                              "Statistic sets: the generic numbers and today's hand-made features becomes the generic "
                              "numbers", "Batches: 9,500 becomes 9,000"), (
        question.items)
    assert (inference.loads, inference.session.draft, step_one.experiment_choice.currentData()) == (
        None, None, "largest"), "kept, the press applied or loaded something"
    forget_asked()
    choose(monkeypatch, words="Continue with these")
    home.next_button.click()
    _settle(app, inference)
    assert [one.title for one in all_asked()] == ["Continue with these?"]
    assert inference.loads.why == "" and inference.session.draft.experiment == "development"
    assert step_one.plan_choice.currentData() == "zz_last"


@pytest.mark.parametrize("shown", ["nothing", "a plan shown in the list"])
def test_continue_with_these_asks_nothing_with_nothing_chosen_on_the_forms(shown, store, tmp_path, monkeypatch,
                                                                           typed_listed):
    """With every value at its usual one or put back from last time, "Continue with these" asks nothing; with no plan
    used last time, a plan of the model shown in step 1's list and not filled is left there by the press, and is not
    asked about either."""
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held, sets=True)
    window, home = _home_of_last_time(tmp_path)
    inference = window.part("inference")
    step_one = inference.config_panel
    if shown == "a plan shown in the list":
        held.folder.mkdir(parents=True)
        (held.folder / "other.txt").write_bytes(b"# Training\nnum_runs = 7000\n")
        step_one.read_facts()
        step_one.plan_choice.showPopup()
        step_one.plan_choice.hidePopup()
        step_one.plan_choice.setCurrentIndex(step_one.plan_choice.findData("other"))
    window.go_to("home")
    home.next_button.click()
    assert all_asked() == [], [one.items for one in all_asked()]
    _settle(qt_app(), inference)
    assert inference.loads.why == "", inference.loads.why
    if shown == "a plan shown in the list":
        assert (step_one.plan_choice.currentData(), inference.plan_source) == ("other", None)


def test_continue_with_these_names_another_models_plan_shown_as_becoming_no_plan(store, tmp_path, monkeypatch,
                                                                                 typed_listed):
    """With no plan used last time, Hopf on step 1's form and a plan of Hopf shown in its list, neither applied: the
    press puts the typed model on the form, whose list shows "No plan", and asks first, naming the model and the
    plan."""
    from core.gui import plans as window_plans
    hopf_listed(monkeypatch)
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held, sets=True)
    hopf = window_plans.model_folder(held.root, "HOPF")
    hopf.mkdir(parents=True)
    (hopf / "hopf_plan.txt").write_bytes(b"# Training\nnum_runs = 3000\n")
    window, home = _home_of_last_time(tmp_path)
    step_one = window.part("inference").config_panel
    step_one.model_combo.setCurrentText("HOPF")
    step_one.plan_choice.showPopup()
    step_one.plan_choice.hidePopup()
    step_one.plan_choice.setCurrentIndex(step_one.plan_choice.findData("hopf_plan"))
    window.go_to("home")
    choose(monkeypatch, default=True)
    home.next_button.click()
    assert asked().items == ("Model: Hopf becomes HAIRBUNDLEGATINGSPRING3D", "Plan: hopf_plan becomes No plan"), (
        asked().items)


def test_continue_with_these_names_what_a_plan_filled_now_when_no_plan_was_used_last_time(store, tmp_path,
                                                                                          monkeypatch, typed_listed):
    """With no plan used last time, a plan filled on the forms this launch and not applied: the press sets step 1 to
    what was in use last time, every setting the plan does not keep at its usual one, so it asks first, naming each
    setting of step 1 the plan filled that it resets. Answered, the plan stays in use and says where step 1 departs
    from it."""
    from tests._dialogs import forget_asked
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held, sets=True)
    held.folder.mkdir(parents=True)
    (held.folder / "retrain.txt").write_bytes(b"# Model and options\nexperiment = largest\nsets = generic features\n")
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    step_one = inference.config_panel
    step_one.read_facts()
    step_one.plan_choice.showPopup()
    step_one.plan_choice.hidePopup()
    step_one.plan_choice.setCurrentIndex(step_one.plan_choice.findData("retrain"))
    choose(monkeypatch, words="Fill the forms")
    step_one.fill_button.click()
    assert (inference.plan_source.name, step_one.experiment_choice.currentData(), step_one.sets_choice.sets()) == (
        "retrain", "largest", (("generic", None), ("features", None)))
    window.go_to("home")
    forget_asked()
    choose(monkeypatch, default=True)
    home.next_button.click()
    assert asked().items == ("Experiment for training: largest becomes development",
                             "Statistic sets: the generic numbers and today's hand-made features becomes the generic "
                             "numbers"), asked().items
    assert inference.loads is None, "kept, the press loaded something"
    forget_asked()
    choose(monkeypatch, words="Continue with these")
    home.next_button.click()
    _settle(app, inference)
    draft = inference.session.draft
    from core.gui.session import HYBRID
    assert (inference.loads.why, draft.experiment, draft.sets, inference.plan_source.name) == (
        "", "development", HYBRID, "retrain"), inference.loads.why
    assert step_one.plan_line.text() == "Plan: retrain, 2 changes", step_one.plan_line.text()


def test_continue_with_these_asks_its_question_under_the_pointer_not_the_wait_cursor(store, tmp_path, monkeypatch,
                                                                                     typed_listed):
    """"Continue with these" is pressed under the wait cursor, which stands while Parameter inference is built and
    step 1 applied; its question waits for a person, so the pointer over it is the arrow, and once it is answered no
    cursor of the press is left in force."""
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held, sets=True)
    window, home = _home_of_last_time(tmp_path)
    step_one = window.part("inference").config_panel
    step_one.experiment_choice.setCurrentIndex(step_one.experiment_choice.findData("largest"))
    window.go_to("home")
    seen = []

    def looked() -> None:
        cursor = QApplication.overrideCursor()
        seen.append(None if cursor is None else cursor.shape())

    choose(monkeypatch, words="Keep what is there", during=looked)
    home.next_button.click()
    assert [one.title for one in all_asked()] == ["Continue with these?"], all_asked()
    assert seen in ([None], [Qt.CursorShape.ArrowCursor]), ("the question was asked under the wait cursor", seen)
    assert QApplication.overrideCursor() is None, "the press left a cursor in force"


#: How a press's chain of loads is made to stop: the press, what fails, what its sentence then says after the press's
#: words, and what is done next that takes the sentence away (None: nothing more is done).
_STOPS = {
    "Continue with these, its prior's load failing": (
        "Continue with these", "the prior's load", "Prior: the prior typed_prior was not loaded. Prior says why.",
        "Home's button"),
    "Continue from batch 236, its prior's load failing": (
        "Continue from batch 236", "the prior's load", "Prior: the prior retrain_prior was not loaded. Prior says why.",
        "a run"),
    "Resume, its prior's load failing": (
        "Resume", "the prior's load", "Prior: the prior retrain_prior was not loaded. Prior says why.",
        "step 1 applied"),
    "Continue from batch 236, a units file that cannot be read": (
        "Continue from batch 236", "the units file", "Model and options: the model Nadrowski was not applied. Model "
        "and options says why.", None),
    "Continue with these, its posterior's load failing": (
        "Continue with these", "the posterior's load", "Training: the posterior zz_sets was not loaded. Training "
        "says why.", None),
    "Continue with these, a prior step 2's list does not hold": (
        "Continue with these", "the prior's record", "Prior: the prior was not loaded. Prior says why.", None),
}


@pytest.mark.parametrize("case", list(_STOPS))
def test_a_chain_that_stops_says_where_under_the_heading_of_the_page_its_press_opened(case, store, tmp_path,
                                                                                        monkeypatch, typed_listed):
    """A chain of loads that stops before its end says so in one sentence under the heading of the page its press
    opened, read there as the press leaves it: Home for "Continue with these" and the Training step, its form in sight,
    for "Continue from batch N" and "Resume". It names the press, the step it stopped at (step 1, whose units file
    cannot be read; step 2, whose prior's load fails, or whose list no longer holds the prior, which it then names
    alone; step 3, whose posterior's load fails), what was not applied or loaded, and that the step says why, which it
    does. It goes at the next press of Home's button, step 1 applied, or a run, and no other page says it."""
    from core import orchestrator
    from core.gui.run.controller import controller
    press, failing, words, then = _STOPS[case]
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held, release=False)
    if press == "Continue from batch 236":
        units = tmp_path / "no units here.txt"
        options = {"chi_mode": False, "reparam_rotate": False,
                   "units_override": str(units) if failing == "the units file" else None}
        _a_failed_training(store, tmp_path, held, handed={"options": options})
    elif press == "Resume":
        kept = _a_kept_training(store, held)
        _a_failed_training(store, tmp_path, held, outcome="stopped", kept=kept)
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    if failing == "the prior's record":
        # Gone after Home read what was in use last time, and before step 2's list was first read.
        store.delete("prior", held.sets_prior if press == "Continue with these" else held.prior, force=True)
    else:
        window.part("inference").read_offers()
        window.go_to("home")
    assert home.next_button.text() == f"&{press}"
    choose(monkeypatch, other=True)
    home.next_button.click()
    inference = window.part("inference")
    if failing == "the prior's load":
        turn_until(app, prior_load.started.is_set)
        prior_load.fail(RuntimeError("the prior's file could not be read"))
    elif failing == "the posterior's load":
        turn_until(app, prior_load.started.is_set)
        prior_load.release(_records_of(store, held, sets=press == "Continue with these")[0])
        turn_until(app, posterior_load.started.is_set)
        posterior_load.fail(RuntimeError("the posterior's file could not be read"))
    _settle(app, inference)
    said = f"{press} stopped at {words}"
    page = inference.posterior_panel
    # Where the press left the person, read before anything else is opened or read.
    if press == "Continue with these":
        where, other = home.notice, page.notice
        assert window.current_place()[0] == "home", window.current_place()
        assert (where.sentence.plain_text(), where.isVisibleTo(home)) == (said, True), where.sentence.plain_text()
    else:
        where, other = page.notice, home.notice
        assert (window.current_place(), page.results.currentWidget() is page.figures) == (
            ("inference", "training"), True), window.current_place()
        assert (where.sentence.plain_text(), where.isVisibleTo(page)) == (said, True), where.sentence.plain_text()
    if failing == "the units file":
        line = inference.config_panel.form.rows["units"].line
        assert line.says() and line.words.startswith("The units file no units here.txt cannot be read"), line.words
    window.go_to("home")
    window.go_to("inference", "training")
    assert (where.sentence.plain_text(), where.isVisibleTo(where.parentWidget())) == (said, True)
    assert not other.isVisibleTo(other.parentWidget()) and not inference.prior_panel.notice.isVisibleTo(
        inference.prior_panel.notice.parentWidget())
    if then == "Home's button":
        window.go_to("home")
        assert not home.next.action, home.next
        home.next_button.click()
        assert (inference.notice_on("home"), home.notice.isVisibleTo(home)) == ("", False), (
            "Home's button did not take the sentence away")
    elif then == "a run":
        stand_in = StandIn(word="Prior load")
        stand_in.release(SimpleNamespace(kind="prior", id=held.prior, name="retrain_prior",
                                         manifest=store.get("prior", held.prior)))
        monkeypatch.setattr(orchestrator, "build_prior", stand_in)
        inference.prior_panel.load_record(held.prior)
        turn_until(app, lambda: not controller().is_live())
        assert inference.notice_on("home") == inference.notice_on("training") == "", (
            "a run did not take the sentence away")
    elif then == "step 1 applied":
        from tests._fixtures import TYPED_MODEL
        step_one = inference.config_panel
        step_one.model_combo.setCurrentText(TYPED_MODEL)
        choose(monkeypatch, words="Apply and start a new session")
        step_one.foot.main_button.click()
        assert (inference.notice_on("training"), page.notice.isVisibleTo(page)) == ("", False), (
            "step 1 applied did not take the sentence away")


@pytest.mark.parametrize("model", ["with a drive", "with no free parameter", "no longer listed"])
def test_a_chain_stopped_at_a_model_step_one_cannot_take_says_why_itself(model, store, tmp_path, monkeypatch,
                                                                         typed_listed):
    """"Continue from batch N" of a training whose model step 1 can no longer take: one of your own edited since to
    have a drive, or to have no free parameter, which parameter inference cannot use, or one no longer among the models.
    Step 1 never shows that model, so it cannot say why; the sentence under the Training step's heading says it in its
    place, and asks no one to look at a step."""
    import shutil
    from core import config, registry
    bounds = tmp_path / "bounds of the model.txt"
    shutil.copyfile(config.bounds_folder("nadrowski") / "master.txt", bounds)
    name = "GONE_SINCE" if model == "no longer listed" else "HOPF"
    if name == "HOPF":
        monkeypatch.setattr(registry, "is_user_model", lambda named: named == "HOPF")
        monkeypatch.setattr(registry, "is_sbi_user_model", lambda named: False)
        monkeypatch.setattr(registry, "user_model_has_forcing", lambda named: model == "with a drive")
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, _posterior_load = _the_loads(monkeypatch, store, held)
    _a_failed_training(store, tmp_path, held, handed={"model": name, "bounds": str(bounds)})
    window, home = _home_of_last_time(tmp_path)
    inference = window.part("inference")
    inference.read_offers()
    window.go_to("home")
    assert home.next_button.text() == "&Continue from batch 236"
    home.next_button.click()
    _settle(qt_app(), inference)
    why = {"with a drive": "the model Hopf has external forcing, so parameter inference cannot use it",
           "with no free parameter": "the model Hopf has no free parameters to infer, so parameter inference "
                                     "cannot use it",
           "no longer listed": "the model GONE_SINCE is not among the models"}[model]
    page = inference.posterior_panel
    assert (page.notice.sentence.plain_text(), page.notice.isVisibleTo(page)) == (
        f"Continue from batch 236 stopped at Model and options: {why}.", True), page.notice.sentence.plain_text()
    assert (inference.session.draft, prior_load.calls) == (None, []), "something was applied or loaded"


@pytest.mark.parametrize("gone", ["prior", "bounds file", "both"])
@pytest.mark.parametrize("where", ["home", "past view"])
def test_continue_from_batch_n_reads_its_prior_and_bounds_file_before_it_lets_anything_go(gone, where, store,
                                                                                          tmp_path, monkeypatch,
                                                                                          typed_listed):
    """"Continue from batch N" reads the run's prior and bounds file before its question: one gone is said under the
    heading of the Training step, the step the press fills, and nothing is asked, applied, loaded or let go. Pressed on
    Home, the Training step is shown with its form in sight, also after the run's page was seen, and Home says nothing
    of it; pressed on the run's page, the page says it too where it stands."""
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, _posterior_load = _the_loads(monkeypatch, store, held)
    handed = {"prior": "20260101T000000"} if gone in ("prior", "both") else {}
    if gone in ("bounds file", "both"):
        handed["bounds"] = "gone.txt"
    _a_failed_training(store, tmp_path, held, handed=handed, acknowledged=where == "home")
    window, home = _home_of_last_time(tmp_path)
    inference = window.part("inference")
    inference.read_offers()
    session, page = inference.session, inference.posterior_panel
    words = {"prior": "the prior it was trained with is no longer in Records",
             "bounds file": "the bounds file gone.txt is no longer there"}
    said = "Continue from batch 236 cannot start: " + "; and ".join(
        words[one] for one in (("prior", "bounds file") if gone == "both" else (gone,))) + "."
    window._open_run(_REOPENED)
    if where == "home":
        window.go_to("home")
        inference.read_offers()
        window.go_to("home")
        home.next_button.click()
        landed = (window.current_place(), page.results.currentWidget() is page.figures)
        assert landed == (("inference", "training"), True), landed
        assert (page.notice.sentence.plain_text(), page.notice.isVisibleTo(page)) == (said, True)
        assert (inference.notice_on("home"), home.notice.isVisibleTo(home)) == ("", False), "Home says it"
    else:
        view = page.past_view
        view.continue_button.click()
        assert (view.notice.text(), inference.notice_on("training")) == (said, said), view.notice.text()
    assert (all_asked(), inference.loads, inference.session is session, prior_load.calls) == ([], None, True, []), (
        "something was asked, loaded or let go")


@pytest.mark.parametrize("again", ["on the run's page", "on Home"])
def test_continue_pressed_again_says_nothing_of_what_the_first_press_found(again, store, tmp_path, monkeypatch,
                                                                           typed_listed):
    """"Continue from batch N" refused on the run's page, its bounds file gone; the file put back; Continue pressed
    again, on that page or on Home, which reads both, finds nothing gone, and is kept at its question: neither the run's
    page nor the Training step's heading says what the first press found any longer, and nothing is loaded."""
    import shutil
    from core import config
    bounds = tmp_path / "bounds of the rig.txt"
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    _a_failed_training(store, tmp_path, held, handed={"bounds": str(bounds)}, acknowledged=again == "on Home")
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    inference.continue_with(window._picks)
    _settle(app, inference)
    chain_of_last_time, page = inference.loads, inference.posterior_panel
    inference.read_offers()
    window._open_run(_REOPENED)
    view = page.past_view
    view.continue_button.click()
    said = "Continue from batch 236 cannot start: the bounds file bounds of the rig.txt is no longer there."
    assert (view.notice.text(), inference.notice_on("training")) == (said, said), view.notice.text()
    shutil.copyfile(config.bounds_folder("nadrowski") / "master.txt", bounds)
    choose(monkeypatch, words="Keep this session")
    if again == "on Home":
        window.go_to("home")
        window.go_to("home")
        assert home.next_button.text() == "&Continue from batch 236", home.next_button.text()
        home.next_button.click()
    else:
        view.continue_button.click()
    assert [one.title for one in all_asked()] == ["Continue from batch 236?"], all_asked()
    assert (view.notice.text(), inference.notice_on("training"), inference.loads is chain_of_last_time) == (
        "", "", True), (view.notice.text(), inference.notice_on("training"))


@pytest.mark.parametrize("earlier", ["a chain's stop", "a past view's refusal"])
def test_a_resume_refused_on_its_row_takes_away_the_sentence_an_earlier_press_left(earlier, store, tmp_path,
                                                                                   monkeypatch, typed_listed):
    """A Resume's chain stops at its prior's load and says so under the Training step's heading; or a past view's
    "Continue from batch N" finds its bounds file gone and says so on the view. The prior is then deleted, and Resume
    pressed on a kept training's row is refused before anything is read, on its row: the earlier sentence goes, from the
    heading and from the past view alike, so the page gives one reason, the row's."""
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, _posterior_load = _the_loads(monkeypatch, store, held, release=False)
    kept = _a_kept_training(store, held)
    if earlier == "a chain's stop":
        _a_failed_training(store, tmp_path, held, outcome="stopped", kept=kept)
    else:
        _a_failed_training(store, tmp_path, held, handed={"bounds": str(tmp_path / "bounds of the rig.txt")})
    window, home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    inference.read_offers()
    page = inference.posterior_panel
    if earlier == "a chain's stop":
        window.go_to("home")
        assert home.next_button.text() == "&Resume"
        choose(monkeypatch, other=True)
        home.next_button.click()
        turn_until(app, prior_load.started.is_set)
        prior_load.fail(RuntimeError("the prior's file could not be read"))
        _settle(app, inference)
        assert inference.notice_on("training").startswith("Resume stopped at Prior: "), inference.notice_on("training")
    else:
        window._open_run(_REOPENED)
        page.past_view.continue_button.click()
        assert page.past_view.notice.text() == (
            "Continue from batch 236 cannot start: the bounds file bounds of the rig.txt is no longer there.")
    store.delete("prior", held.prior, force=True)
    _row_of(page, kept)["resume"].click()
    said = (inference.notice_on("training"), page.notice.isVisibleTo(page), _row_of(page, kept)["why"].text(),
            page.past_view.notice.text() if page._past_view is not None else "")
    assert said == ("", False, "The prior it was trained with is no longer in Records.", ""), said


def test_a_resumes_own_units_file_is_a_third_choice_and_its_device_is_said_until_a_step_is_applied(store, tmp_path,
                                                                                                    monkeypatch,
                                                                                                    typed_listed):
    """After the Resume of a training kept with a units file of its own, step 1's units row offers that file as a third
    choice, chosen, by its name, its units said under the row, with nothing to apply; another choice reads as changed
    and choosing the file again does not. Applied with the file chosen, the draft holds the file itself. Step 1's "In
    use" names the processor and the width the session runs on until step 2 is applied again; applied with the model's
    own file, the third choice goes."""
    from core import config
    from core.Helpers import file_manager
    from core.gui.step_facts import units_words
    from tests._fixtures import TYPED_MODEL
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held, release=False)
    cfg, prior, model, listed, units, _typed = _put_back("a units file of its own", store, tmp_path)
    loaded = SimpleNamespace(kind="prior", id=prior, name="prior_of_nadrowski", manifest=store.get("prior", prior))
    prior_load.release(loaded)
    posterior_load.release(SimpleNamespace(kind="posterior", id=held.posterior, name="zz_trained",
                                           manifest=store.get("posterior", held.posterior),
                                           posterior=SimpleNamespace(truncation=None)))
    kept = _a_kept_training(store, SimpleNamespace(prior=prior), cfg=cfg)
    monkeypatch.setattr(config, "detect_device", config.cpu_device)
    window, _home = _home_of_last_time(tmp_path)
    app = qt_app()
    inference = window.part("inference")
    inference.read_offers()
    inference.resume_kept(kept)
    _settle(app, inference, posterior_load)
    step_one = inference.config_panel
    words = units_words(file_manager.parse_units_file(str(units)))
    items = [step_one.units_choice.itemText(at) for at in range(step_one.units_choice.count())]
    assert items == ["From the model's units file", "Typed here", "From the file units of the rig.txt"], items
    assert step_one.units_choice.currentData() == "own" and step_one.nothing_to_apply()
    assert step_one.units_line.plain_text() == f"{words}, from the file units of the rig.txt"
    assert "Units From the file units of the rig.txt" in step_one.form.fold.summary.text(), (
        step_one.form.fold.summary.text())
    resumed = "Runs on the processor as the resumed training was kept, 64 simulations at a time"
    assert resumed in step_one.in_use_words()[1], step_one.in_use_words()
    step_one.units_choice.setCurrentIndex(step_one.units_choice.findData("typed"))
    assert not step_one.nothing_to_apply() and "model" in inference.pending()
    step_one.units_choice.setCurrentIndex(step_one.units_choice.findData("own"))
    assert step_one.nothing_to_apply() and inference.pending() == frozenset()
    from core import orchestrator
    again = StandIn(word="Prior load")
    again.release(SimpleNamespace(kind="prior", id=held.prior, name="retrain_prior",
                                  manifest=store.get("prior", held.prior)))
    monkeypatch.setattr(orchestrator, "build_prior", again)
    assert inference.prior_panel.load_record(held.prior), "step 2 was not applied again"
    turn_until(app, lambda: not controller().is_live())
    assert inference.session.cfg is not None and resumed not in step_one.in_use_words()[1], (
        "the device was said after step 2 was applied again")
    step_one.model_combo.setCurrentText(TYPED_MODEL)
    step_one.units_choice.setCurrentIndex(step_one.units_choice.findData("file"))
    choose(monkeypatch, words="Apply and start a new session")
    step_one.foot.main_button.click()
    assert (inference.session.draft.model, inference.session.draft.units_override) == (TYPED_MODEL, None)
    assert step_one.units_choice.findData("own") < 0, "the third choice stood with no units file of its own held"


def _resumed_with_units_of_its_own(store, tmp_path, monkeypatch, before=None):
    """A training kept with a units file of its own, resumed after a reopening, the processor standing in for the
    device, ``before`` called with the window and Parameter inference before Resume is pressed, when handed: (window,
    Parameter inference, what the launch before left, the units file, the units' words)."""
    from core import config
    from core.Helpers import file_manager
    from core.gui.step_facts import units_words
    held = _a_launch_before(store, tmp_path, monkeypatch)
    prior_load, posterior_load = _the_loads(monkeypatch, store, held, release=False)
    cfg, prior, _model, _listed, units, _typed = _put_back("a units file of its own", store, tmp_path)
    prior_load.release(SimpleNamespace(kind="prior", id=prior, name="prior_of_nadrowski",
                                       manifest=store.get("prior", prior)))
    posterior_load.release(SimpleNamespace(kind="posterior", id=held.posterior, name="zz_trained",
                                           manifest=store.get("posterior", held.posterior),
                                           posterior=SimpleNamespace(truncation=None)))
    kept = _a_kept_training(store, SimpleNamespace(prior=prior), cfg=cfg)
    monkeypatch.setattr(config, "detect_device", config.cpu_device)
    window, _home = _home_of_last_time(tmp_path)
    inference = window.part("inference")
    inference.read_offers()
    if before is not None:
        before(window, inference)
    inference.resume_kept(kept)
    _settle(qt_app(), inference, posterior_load)
    return window, inference, held, units, units_words(file_manager.parse_units_file(str(units)))


def test_a_plan_saved_after_a_resume_holds_its_own_units_files_units_as_words(store, tmp_path, monkeypatch,
                                                                             typed_listed):
    """After the Resume of a training kept with a units file of its own, a plan saved from step 1 holds that file's
    units in words, as a plan holds units, read back from the plan's file; that plan in use, the Training step reads
    step 1's units, the file's, as the plan's own: no departure."""
    from core.plans import read_plan
    from tests._dialogs import answer_in_turn
    window, inference, held, _units, words = _resumed_with_units_of_its_own(store, tmp_path, monkeypatch)
    step_one = inference.config_panel
    assert step_one.units_choice.currentData() == "own" and step_one.save_button.isEnabled()
    answer_in_turn(monkeypatch, ("Save", "rig_units"))
    step_one.save_button.click()
    written = read_plan(held.nadrowski_folder / "rig_units.txt")
    saved = written.values.get(("Model and options", "units"))
    assert sorted(str(saved).split()) == sorted(words.split()), written.values
    assert inference.plan_source.name == "rig_units"
    page = inference.posterior_panel
    window.go_to("inference", "training")
    page.read_facts()
    assert page.plan_line.text() == "Plan: rig_units", page.plan_line.text()


def test_a_units_file_of_its_own_stays_chosen_across_another_model_and_is_applied_with_it(store, tmp_path,
                                                                                         monkeypatch, typed_listed):
    """After the Resume of a training kept with a units file of its own, another model chosen on step 1's form leaves
    the units row's third choice chosen, as units typed stay, and the model chosen back finds it there with nothing to
    apply; applied with the typed model, the typed model is handed the file. A units file whose units cannot be used
    is refused on the units row, as units typed are, and nothing is applied."""
    from tests._fixtures import TYPED_MODEL
    window, inference, _held, units, _words = _resumed_with_units_of_its_own(store, tmp_path, monkeypatch)
    step_one = inference.config_panel
    step_one.model_combo.setCurrentText(TYPED_MODEL)
    assert step_one.units_choice.currentData() == "own", step_one.units_choice.currentData()
    step_one.model_combo.setCurrentText("NADROWSKI")
    assert step_one.units_choice.currentData() == "own" and step_one.nothing_to_apply()
    step_one.model_combo.setCurrentText(TYPED_MODEL)
    choose(monkeypatch, words="Apply and start a new session")
    step_one.foot.main_button.click()
    assert (inference.session.draft.model, inference.session.draft.units_override) == (TYPED_MODEL, str(units))
    bad = tmp_path / "units of no use.txt"
    bad.write_bytes(b"# Units\nnm notaunit ms pN\n")
    draft = inference.session.draft
    assert not step_one.apply_quietly("NADROWSKI", {"chi_mode": False, "units_override": str(bad)})
    line = step_one.form.rows["units"].line
    assert inference.session.draft is draft, "a units file that cannot be used was applied"
    assert line.says() and line.words.startswith("Units from the file units of no use.txt cannot be used: "), (
        line.words)


def test_a_units_file_chosen_after_a_resume_keeps_its_place_until_another_choice_is_made(store, tmp_path, monkeypatch,
                                                                                         typed_listed):
    """After the Resume of a training kept with a units file of its own, another units file chosen takes its place as the
    units row's third choice, changed against the file the step holds; "Save as a plan…", after which every step is
    drawn again, leaves it chosen and writes its units as words. Units typed and the plan saved again, the step's own
    file is the third choice once more."""
    from core.plans import read_plan
    from tests._dialogs import answer_chooser, answer_in_turn
    window, inference, held, _units, words = _resumed_with_units_of_its_own(store, tmp_path, monkeypatch)
    step_one = inference.config_panel
    choice, line = step_one.units_choice, step_one.form.rows["units"].line
    bench = tmp_path / "bench" / "units of the bench.txt"
    bench.parent.mkdir()
    bench.write_bytes(b"# Units\nHz nm pN s\n")
    window.go_to("inference", "model")
    step_one.form.fold.set_open(True)
    answer_chooser(monkeypatch, str(bench))
    step_one.choose_units_button.click()
    items = [choice.itemText(at) for at in range(choice.count())]
    assert items == ["From the model's units file", "Typed here", "From the file units of the bench.txt"], items
    assert (line.kind, line.words) == (
        "warn", f"Changed, not applied. In use: {words}, from the file units of the rig.txt."), line.words
    answer_in_turn(monkeypatch, ("Save", "bench_units"))
    step_one.save_button.click()
    assert inference.plan_source.name == "bench_units"
    assert (choice.currentData(), choice.currentText()) == ("own", "From the file units of the bench.txt"), (
        "a reading put the step's own file back in the place of the one chosen")
    written = read_plan(held.nadrowski_folder / "bench_units.txt").values[("Model and options", "units")]
    assert sorted(str(written).split()) == ["Hz", "nm", "pN", "s"], written
    choice.setCurrentIndex(choice.findData("typed"))
    answer_in_turn(monkeypatch, ("Save", "typed_units"))
    step_one.save_button.click()
    assert inference.plan_source.name == "typed_units"
    assert choice.itemText(choice.findData("own")) == "From the file units of the rig.txt"


def test_a_resume_that_puts_its_units_file_where_one_stands_chosen_is_heard_by_the_row(store, tmp_path, monkeypatch,
                                                                                       typed_listed):
    """A units file chosen and another refused on step 1, then the Resume of a training kept with a units file of its
    own: its file takes the chosen one's place, the list standing where it stood, and the row and the list hear it as a
    choice. The list's tip names the training's file, and the refused file's sentence is gone from under the row and
    from beside the main button."""
    from tests._dialogs import answer_chooser
    bench = tmp_path / "bench" / "units of the bench.txt"
    bench.parent.mkdir()
    bench.write_bytes(b"# Units\nHz nm pN s\n")
    bad = tmp_path / "bad" / "master copy.txt"
    bad.parent.mkdir()
    bad.write_bytes(b"# Parameters\nk_gs = 1.0 in (0.5, 2.0)\n")
    seen = {}

    def chosen_and_refused(window, inference):
        step_one = inference.config_panel
        window.go_to("inference", "model")
        step_one.form.fold.set_open(True)
        answer_chooser(monkeypatch, str(bench))
        step_one.choose_units_button.click()
        answer_chooser(monkeypatch, str(bad))
        step_one.choose_units_button.click()
        seen["before"] = (step_one.units_choice.currentData(), step_one.units_choice.toolTip(),
                          step_one.form.rows["units"].line.kind, step_one.foot.reason.text())

    window, inference, _held, units, _words = _resumed_with_units_of_its_own(store, tmp_path, monkeypatch,
                                                                             before=chosen_and_refused)
    assert seen["before"] == ("own", "From the file units of the bench.txt", "err",
                              "Cannot start yet: the units file chosen cannot be used."), seen["before"]
    step_one = inference.config_panel
    choice, row = step_one.units_choice, step_one.form.rows["units"]
    assert (inference.session.draft.units_override, choice.currentData()) == (str(units), "own")
    assert choice.toolTip() == "From the file units of the rig.txt", choice.toolTip()
    assert (row.refused(), row.line.kind) == ("", ""), (row.line.kind, row.line.words)
    assert "the units file chosen cannot be used" not in step_one.foot.reason.text(), step_one.foot.reason.text()
    facts = [fact.sentence.plain_text() for fact in step_one.foot.facts.rows()]
    assert not any("master copy.txt" in fact for fact in facts), facts



#: Names a person gives a units file, at any length: words with spaces between them, and one word of 64 characters
#: with no space, in CamelCase and with underscores.
LONG_UNITS_NAMES = {"spaces": "units of the rig measured on the second of november in the lab downstairs.txt",
                    "CamelCase": "UnitsOfTheRigMeasuredOnTheSecondOfNovemberInTheLabDownstairs.txt",
                    "underscores": "units_of_the_rig_measured_on_the_second_of_november_upstairs.txt"}
#: What such a file meets on step 1: applied as a chain applies a record's, chosen in the chooser, or chosen and refused
#: (no units in it); and a folder chosen, refused in the system's words, which name its whole path, one of its folders
#: named by one long word.
LONG_UNITS_WAYS = [("spaces", "applied"), ("spaces", "chosen"),
                   *((shape, way) for shape in ("CamelCase", "underscores")
                     for way in ("applied", "chosen", "refused")),
                   ("a folder", "refused")]


@pytest.mark.parametrize("shape, way", LONG_UNITS_WAYS, ids=[f"{shape}, {way}" for shape, way in LONG_UNITS_WAYS])
@pytest.mark.parametrize("factor", [1.0, 1.5])
def test_a_long_named_units_file_keeps_step_one_within_its_view_at_the_least_size(factor, shape, way, store, tmp_path,
                                                                                  monkeypatch):
    """The units row names a units file by its name, which a person gives at any length, with spaces or as one word:
    applied as a chain applies a record's, chosen in the chooser, or chosen and refused, and a folder refused in words
    that name its whole path. At the window's least size, with the fold open, step 1's body stands within its view, a
    name taken cut short in its middle and whole in its tip, a sentence under the row broken inside its long word, and
    "Choose a units file…" whole in view; in the light theme, and the dark for a file chosen, in the program's own
    lettering, which is put back."""
    from PySide6.QtGui import QFont
    from core import cli
    from core.gui import fonts
    from tests._dialogs import answer_chooser
    from tests._look_helpers import _settle as _turned, _the_look, text_size
    app = qt_app()
    font = QFont(app.font())
    with text_size(factor), _the_look(way == "chosen"), contextlib.ExitStack() as put_back:
        put_back.callback(app.setFont, font)
        fonts.load_app_font(app)
        _on_the_runs_clock(tmp_path)
        window = build_window()
        design.set_room((3400, 1380))
        window.setMinimumSize(1, 1)
        _shown_off_screen(window, design.scaled(900), design.scaled(600))
        if shape == "a folder":
            # The system breaks a path after each backslash: one folder of the path named by one word of 64 letters.
            units = tmp_path / "TheRigsUnitsKeptOnTheSharedDriveOfTheLabDownstairsSinceNovember8" / "units.txt"
            units.mkdir(parents=True)
        else:
            units = tmp_path / LONG_UNITS_NAMES[shape]
            units.write_bytes(b"# Parameters\nk_gs = 1.0 in (0.5, 2.0)\n" if way == "refused" else
                              open(cli.resolve_units_file("NADROWSKI"), "rb").read())
        inference = window.part("inference")
        step_one = inference.config_panel
        if way == "applied":
            assert step_one.apply_quietly("NADROWSKI", {"chi_mode": False, "units_override": str(units)})
        window.go_to("inference", "model")
        step_one.form.fold.set_open(True)
        if way != "applied":
            answer_chooser(monkeypatch, str(units))
            step_one.choose_units_button.click()
        _turned()
        box, port, body = step_one.units_choice, step_one.scroller.viewport(), step_one.scroller.body
        line = step_one.form.rows["units"].line
        if way == "refused":
            named = repr(str(units)) if shape == "a folder" else units.name
            assert (box.currentData(), line.kind, named in line.words) == ("file", "err", True), line.words
        else:
            assert box.currentData() == "own" and box.toolTip() == f"From the file {units.name}"
            assert box.shown_text() != box.currentText() and "…" in box.shown_text()
        assert body.minimumSizeHint().width() <= port.width(), (body.minimumSizeHint().width(), port.width())
        button = step_one.choose_units_button
        assert button.mapTo(port, button.rect().topRight()).x() < port.width(), "the chooser's button is cut"


def test_continue_from_batch_n_finds_another_models_prior_and_bounds_file_where_they_are(store, tmp_path, monkeypatch,
                                                                                         typed_listed):
    """A training of Hopf continued after a reopening: its prior and its first bounds file are where that model's are,
    so nothing is said and the chain starts."""
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _the_loads(monkeypatch, store, held)
    cfg, prior, model, listed, _units, _typed = _put_back("Hopf's first file", store, tmp_path)
    _a_failed_training(store, tmp_path, held, handed={"model": model, "bounds": listed, "prior": prior,
                                                       "options": {"chi_mode": False, "reparam_rotate": True}})
    window, home = _home_of_last_time(tmp_path)
    inference = window.part("inference")
    inference.read_offers()
    window.go_to("home")
    home.next_button.click()
    assert (inference.notice_on("training"), inference.loads is not None) == ("", True), inference.notice_on("training")
    _settle(qt_app(), inference)


def test_the_screen_still_starts_from_the_windows_last_reading_of_the_offers(store, tmp_path, monkeypatch,
                                                                             typed_listed):
    """Parameter inference built after Home read what a reopened window offers starts from that reading: building it
    reads neither the offers nor the checks' records, it holds what the window read, and the rail's Training row says
    the kept training at once; the checks are then read at their first moment, never at the build."""
    from core.gui import check_lineage
    from core.gui.panels.inference import resume
    held = _a_launch_before(store, tmp_path, monkeypatch)
    _a_kept_training(store, held)
    window, _home = _home_of_last_time(tmp_path)
    assert window._offers, "Home read nothing on offer"
    reads = []
    real_offers, real_records = resume.read_offers, check_lineage.read_records
    monkeypatch.setattr(resume, "read_offers", lambda *args, **kwargs: (reads.append("offers"),
                                                                        real_offers(*args, **kwargs))[1])
    monkeypatch.setattr(check_lineage, "read_records", lambda *args, **kwargs: (reads.append("checks"),
                                                                               real_records(*args, **kwargs))[1])
    inference = window.part("inference")
    assert reads == [], f"building Parameter inference read: {reads}"
    assert inference.offers() == tuple(window._offers) and inference.checks_held is None
    assert window.shell.rail.row("training").accessibleName() == (
        "Step 3, Training. Unfinished: training kept after epoch 7")
    window._store_changed()
    assert reads.count("checks") == 1, reads
