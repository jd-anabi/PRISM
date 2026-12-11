"""Worker dispatch, cooperative cancellation, error dialogs and payload lifetime. Split from test_gui_progress.py; run directly: pytest tests/test_worker_dispatch.py"""
"""Progress-rendering regression tests for the GUI.

THE BUG THESE LOCK DOWN
    tqdm redraws a bar at pos>0 as three writes -- '\\n'*pos, then '\\r'+frame, then '\\x1b[A'*pos
    (tqdm/std.py:1493-1497). The old stream reader split on terminators, so the frame (which is never
    terminated) stranded in its buffer and was flushed by the NEXT redraw's leading '\\n' -- i.e. as a
    LOG LINE. Every nested-bar redraw appended one row, so a training run buried the log pane under
    hundreds of bar snapshots.

    The pipeline nests bars four deep (core/SBI/pipeline.py:517 -> :371 ->
    core/Simulator/simulator.py:50 -> core/Solvers/sdeint.py:15), so this fired constantly.

Run:  pytest tests/test_worker_dispatch.py
"""
import os
import tempfile
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # must precede any PySide6 import
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib                                                 # noqa: E402
matplotlib.use("Agg")                                            # match the app (core/gui/__main__.py forces it)

import pytest                                                     # noqa: E402
import torch                                                      # noqa: E402
from tqdm import tqdm                                             # noqa: E402

from core.artifacts.store import KIND_DIRS, Summary                # noqa: E402
from core.gui.panels.run_host import RunHost                      # noqa: E402
from core.gui.run.controller import controller                    # noqa: E402
from core.gui.streams import redirect_streams                     # noqa: E402
from core.gui.widgets import artifact_table as at                 # noqa: E402
from core.gui.widgets.artifact_table import ArtifactTable, cells_for, columns_for   # noqa: E402
from core.gui.worker import WorkerSignals                         # noqa: E402
from tests._fixtures import build_inference, build_run_host, qt_app, pump  # noqa: E402
from tests._runs import RunText, WindowsStop, stops_off_the_windows_thread, turn_until   # noqa: E402
import contextlib                                                  # noqa: E402


@pytest.fixture(autouse=True)
def _every_stop_is_asked_on_the_windows_thread(monkeypatch):
    """No test of this suite asks the run's controller to stop from a thread other than the window's: a stop asked
    from inside a run goes through ``WindowsStop``, as the window's own controls ask one on its thread."""
    off = stops_off_the_windows_thread(monkeypatch)
    yield
    assert off == [], f"a stop was asked of the run's controller off the window's thread, from {off}"


def test_worker_payload_is_released_after_the_run():
    """The run's controller keeps the Worker shell alive after the run, as the pool never deletes it. That is
    fine for the shell, but NOT for what it points at -- without an explicit release every dispatch pins its
    cfg / prior / posterior / CUDA tensors for the life of the process. The run's spec, which holds the call,
    is let go of it too: the controller keeps the spec of the run that ended."""
    import gc
    import weakref

    app = qt_app()

    class Big:
        pass

    panel = build_run_host()
    big = Big()
    ref = weakref.ref(big)

    panel.dispatch(lambda payload: None, big)
    turn_until(app, lambda: not controller().is_live(), 10)
    pump(app, 0.2)

    del big
    gc.collect()
    assert ref() is None, "the worker still pins its argument after the run finished"


def test_a_failed_run_does_not_pin_its_frames():
    """The worker carries the EXCEPTION across the thread (so the window can tell a Refusal, for the
    yellow box, from a failure, for the run's page), and an exception's traceback owns every frame of
    the failed run -- the stage's host buffers, the prior, the CUDA tensors. Held in a local of
    Worker.run, whose own frame heads that traceback, it made a reference cycle only a full garbage
    collection frees, which in a process that has loaded torch, sbi and Qt can be hours away.
    Worker.run drops the tracebacks once the text is formatted, so reference counting frees the frames
    once the run has ended and its failure is said.

    NO gc.collect() here, and the collector is off for the whole run: a collection is exactly what
    hides the cycle (test_worker_payload_is_released_after_the_run calls one). Two legs: a bug (said
    on its run's page, no box) and a Refusal raised from a cause its frame keeps bound (the yellow box;
    the cause's own traceback is dropped too, which the leg fails without)."""
    import gc
    import weakref
    from core.refusals import Refusal
    from tests._fixtures import all_asked, forget_asked

    app = qt_app()

    class Big:
        pass

    def crash(payload):
        raise RuntimeError("the batch failed")

    def refuse(payload):
        held = None
        try:
            raise OSError("the underlying cause")
        except OSError as cause:
            # kept bound, as a stage's retry ladder keeps its `err`: this frame -> cause -> its
            # traceback -> this frame is a cycle of its own, which only the chain walk breaks
            held = cause
        raise Refusal("The run was refused.", field="name") from held

    for fn, title, marker in ((crash, None, None),
                              (refuse, "Check your inputs", "warn")):
        panel = build_run_host()
        big = Big()
        ref = weakref.ref(big)
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            forget_asked()
            panel.dispatch(fn, big)
            turn_until(app, lambda: not controller().is_live(), 10)
            pump(app, 0.2)
            shown = all_asked()
            if title is None:                   # a bug: its run's page says it, and no box
                assert shown == [], (fn.__name__, [(a.title, a.sentence) for a in shown])
                view = panel.run_view
                assert (view.failure.isVisibleTo(view), view.failure_message.text()) == (True, "the batch failed")
            else:
                assert shown and (shown[-1].title, shown[-1].marker) == (title, marker), \
                    (fn.__name__, [(a.title, a.sentence) for a in shown])
            del big
            assert ref() is None, f"{fn.__name__}: a failed run still pins its frames once its failure is said"
        finally:
            if was_enabled:
                gc.enable()

# ── cancellation ─────────────────────────────────────────────────────────────────────────────────
def test_worker_cancelled_passes_through_except_exception():
    """The cancel exception must be a BaseException so the pipeline's many `except Exception` handlers
    (sbi's, Worker.run itself) do not swallow it."""
    from core.gui.streams import WorkerCancelled

    try:
        try:
            raise WorkerCancelled()
        except Exception:  # noqa: BLE001
            raise AssertionError("`except Exception` caught the cancel -- it is not BaseException-derived")
    except WorkerCancelled:
        pass

def test_cancel_token_latches_and_leaves_tqdm_usable():
    """The token raises exactly ONCE (so tqdm's teardown write can finish), and after the cancel a NEW
    tqdm bar must be creatable on a fresh thread.

    That last part is the sharp edge: tqdm's refresh() manual-acquires its global write lock and
    manual-releases it (tqdm/std.py:1346-1349), so a raise from inside a redraw's write() skips the
    release and leaks the lock -- after which the next tqdm.__new__ deadlocks. redirect_streams' cancel
    teardown resets the lock; without that reset THIS TEST HANGS (which is exactly the production bug:
    cancel a run, start another, hang)."""
    import threading

    from core.gui.streams import CancelToken, WorkerCancelled, redirect_streams

    signals = WorkerSignals()
    token = CancelToken()
    token.requested.set()                      # cancel already requested when the run starts

    with redirect_streams(signals, token):
        try:
            for _ in tqdm(range(5), desc="Generating training data", leave=False):
                for _ in tqdm(range(5), desc="step (batch=8)", leave=False):
                    pass
        except WorkerCancelled:
            pass
    assert token.fired, "the token never fired"
    assert len(tqdm._instances) == 0, f"tqdm left {len(tqdm._instances)} stale bar(s)"

    # tqdm must not be wedged: make a bar on a fresh thread with a bounded join.
    made = []

    def _probe():
        b = tqdm(range(2), desc="probe", file=open(os.devnull, "w"))
        b.close()
        made.append(True)

    th = threading.Thread(target=_probe, daemon=True)
    th.start()
    th.join(3.0)
    assert made == [True], "tqdm deadlocked after a cancel -- the write lock was not recovered"

def test_tqdm_monitor_is_off_once_the_streams_module_is_imported():
    """tqdm's monitor thread is off once the module whose streams take a stop is imported, and a bar made then
    starts none. A stop raised inside a bar's redraw leaves tqdm's write lock held; a monitor that woke before the
    lock was replaced would wait on it for good, and tqdm's handler at the interpreter's exit joins the monitor, so
    the process would never end. A monitor an earlier test made may still be running in this process, so the bar
    is held to the monitors there before it, and the switch itself is read too."""
    import threading

    from tqdm import TMonitor

    import core.gui.streams  # noqa: F401 -- its import is what turns the monitor off

    def monitors():
        return {thread for thread in threading.enumerate() if isinstance(thread, TMonitor)}

    before = monitors()
    with open(os.devnull, "w") as sink:
        tqdm(range(2), file=sink).close()
    assert (tqdm.monitor_interval, monitors() - before) == (0, set()), (
        "tqdm's monitor is on once the streams module is imported")

def test_a_run_stopped_inside_a_redraw_lets_the_process_end(tmp_path):
    """A run stopped inside a bar's redraw leaves the process free to end. The stop's raise skips the release of
    tqdm's write lock, which a redraw takes and lets go of by hand, so the lock stays held, by a thread that has
    ended, until the stop's teardown installs a fresh one. tqdm's monitor, had it woken in between, would wait on
    the old lock for good, and tqdm's handler at the interpreter's exit joins the monitor: the process would never
    end. In a process of its own, the monitor is set to wake five times a second before the streams module is
    imported, the stop is taken in a bar's first frame, on a thread of its own, and the lock is held for a second
    before it is replaced; the process must then end, in a few seconds. Its output goes to files of this test's own,
    never to pipes, so that the minute's timeout ends the test whatever starts the interpreter: a pipe is read to
    its end, which a process left holding it never gives, and the wait for it would have no timeout."""
    import subprocess
    import textwrap

    script = textwrap.dedent('''
        import threading
        import time

        import tqdm.std

        tqdm.std.tqdm.monitor_interval = 0.2       # woken within the second below, unless the import turns it off
        from core.gui.streams import CancelToken, WorkerCancelled, reset_tqdm_lock

        token = CancelToken()
        token.requested.set()


        class Stream:
            def write(self, text):
                token.check()                       # where a run's own stream takes a stop
                return len(text)

            def flush(self):
                pass


        def run():
            token.arm()
            try:
                tqdm.std.tqdm(range(3), file=Stream())   # its first frame raises inside refresh()
            except WorkerCancelled:
                pass


        worker = threading.Thread(target=run)
        worker.start()
        worker.join()
        lock = tqdm.std.TqdmDefaultWriteLock.th_lock
        if lock.acquire(blocking=False):           # free: the stop did not land inside a redraw
            lock.release()
            raise SystemExit("the stop left tqdm's lock free, so nothing here is tested")
        time.sleep(1)                               # the lock still held, by a thread that has ended
        reset_tqdm_lock()
        print("the lock was replaced", flush=True)
    ''')
    printed, said = tmp_path / "printed.txt", tmp_path / "said.txt"
    with open(printed, "w", encoding="utf-8") as out, open(said, "w", encoding="utf-8") as err:
        try:
            done = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1],
                                  env=dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE", QT_QPA_PLATFORM="offscreen"),
                                  stdout=out, stderr=err, timeout=60)
        except subprocess.TimeoutExpired:          # run() kills the process before it raises this
            done = None
    lines = printed.read_text(encoding="utf-8", errors="replace").splitlines()
    if done is None:
        pytest.fail(f"The process hung at exit: it had printed {lines!r}, and it was still alive a minute after it "
                    "started, when it was killed.", pytrace=False)
    assert (done.returncode, "the lock was replaced" in lines) == (0, True), (
        done.returncode, lines, said.read_text(encoding="utf-8", errors="replace"))

def test_dispatched_run_cancels_cleanly_and_a_later_run_still_works(monkeypatch):
    """End to end: a run stopped mid-flight ends as stopped (the worker said `cancelled`, not `error`),
    the stop button of the run's page shown, named for the run and pressable while the run goes, asking what the
    stop keeps before it stops anything, greyed and the page's sentence saying when the stop is taken while it
    stops, and gone with the page at its end; the run is stopping from the answer, the token the run holds asked,
    and at the end the token is let go, with stray figures closed and no run live; the page's ended sentence says
    the run was stopped, and the stop says nothing among the page's own lines; and a fresh run afterwards
    completes. How it ended is read off the run's text and its end, as the controller says them."""
    import matplotlib.pyplot as plt
    from core.gui.run.model import RunSpec
    from tests._fixtures import asked, choose

    app = qt_app()

    panel = build_run_host()
    panel.run_spec = lambda fn, *args, **kwargs: RunSpec("Training", None, stop_button="Stop training…",
                                                         keeps_files=False)
    text = RunText(controller())
    started = {"v": False}
    outcome = {"result": []}

    def heavy(fig_sink=None):
        plt.figure()                          # a stray figure the cancel path must close
        for i in range(2000):
            for _ in tqdm(range(20), desc="step (batch=8)", leave=False):
                pass
            started["v"] = True
            print(f"epoch {i}")               # a write() checkpoint
            time.sleep(0.01)
        return "COMPLETED"

    panel.dispatch(heavy, on_result=lambda r: outcome["result"].append(r))
    turn_until(app, lambda: started["v"], 5)
    assert panel.is_running() and controller().is_live()
    run = controller()._run                   # the run the controller holds: its worker, and the token it holds
    assert run.token is not None and run.worker.cancel is run.token and not run.token.requested.is_set()
    page = panel.run_view
    assert (page.stop_button.isVisibleTo(panel), page.stop_button.isEnabled(), page.stop_button.text()) == (
        True, True, "Stop training…"), "the stop button is not there to press while the run goes"

    choose(monkeypatch, words="Stop training")
    page.stop_button.click()
    assert asked().title == "Stop training?", "the stop asked nothing first"
    assert controller().status.stop_requested and run.token.requested.is_set()
    assert (controller().status.state, controller().status.state_word) == ("stopping", "stopping")
    assert (page.stop_button.isEnabled(), page.sentence.text()) == (
        False, "Stopping: takes effect at the run's next line of output.")

    turn_until(app, lambda: not controller().is_live(), 10)
    pump(app, 0.3)

    assert not panel.is_running(), "panel stuck busy after cancel"
    assert outcome["result"] == [], "the run COMPLETED instead of cancelling"
    assert [status.outcome for status in text.ended] == ["stopped"], text.ended
    assert "The run stopped: a stop was asked for." in text.texts("window"), text.lines
    assert not [line for line in text.texts() if line.startswith("The run failed")], text.lines
    assert plt.get_fignums() == [], "stray figures not closed on cancel"
    assert not controller().is_live() and run.token is None, "the run's end did not let go of its token"
    assert (panel.results.currentWidget() is panel.figures, page.stop_button.isHidden()) == (True, True), (
        "the stop button stayed on the page after its run ended")
    assert (page.sentence.text(), panel.log_pane.toPlainText()) == ("Training was stopped.", ""), (
        "the stop's end was not said on the run's page, or was said among the page's own lines")

    later = []
    panel.dispatch(lambda: "SECOND OK", on_result=later.append)
    turn_until(app, lambda: later and not controller().is_live(), 5)
    assert later == ["SECOND OK"], f"a run after a cancel did not complete: {later}"

def test_the_end_of_a_test_stops_a_run_it_left_live_before_its_panel_goes_and_fails_it(tmp_path):
    """A test that ends with a run still live fails at its end (tests/_built.py's end_of_test, which the
    let-go fixture of tests/conftest.py calls), and the run is first asked to stop, through the run's
    controller, and waited for, so that no panel is deleted under its run. Three ends, each held to what was
    noted just before this test built its host, as the fixture notes it when a test is set up: a run that
    stops at its next line once asked has its end handled, its panel then goes, and a later run takes; a run
    that cannot stop in time keeps its panel alive, so that its end still finds it; and at the end of the next
    test, that run is an earlier test's: it is not waited for again, and what that test built goes. Each end
    is heard as the controller says it. A stand-in run left live while it waits for its test is stopped the
    same way: asked, it says its next line, and the stop is taken there. And a run that ended with its end
    still to acknowledge (one that keeps its files) is acknowledged at the end of its test, so that the next
    test finds the controller idle, with the clock and the folder of runs that test handed it let go: the
    next run keeps its files beside the settings file in use, from the computer's own clock. Each run that
    ended has let go of its token."""
    import pytest
    import shiboken6
    from datetime import datetime
    from core.gui.run import history
    from core.gui.run.model import IDLE, RunSpec
    from tests import _built
    from tests._runs import STOP_LINE, Clock, StandIn, running, start_run

    app = qt_app()

    def ticking():
        for i in range(3000):                 # thirty seconds at most, if the ask to stop never landed
            print(f"tick {i}")
            time.sleep(0.01)

    at_start = _built.noted()
    waiting = StandIn()
    start_run(build_run_host(), waiting)
    with pytest.raises(AssertionError, match="ended with a run still live; it was asked to stop, and its end"):
        _built.end_of_test(at_start)
    assert waiting.stopped_at == STOP_LINE and not controller().is_live(), waiting.stopped_at

    handed = datetime(2026, 10, 8, 19, 2, 11).astimezone()
    controller().use_clock(Clock(handed))                 # as a test hands the controller a clock and a folder
    controller().use_folder(tmp_path / "handed")
    with running(spec=RunSpec("Run", None)):
        pass
    assert controller().status.unacknowledged_end, controller().status
    _built.end_of_test(_built.noted())
    assert controller().status == IDLE, "the end of a test left a run's end to acknowledge"
    with running(spec=RunSpec("Run", None)):
        pass
    kept = controller().status
    _built.end_of_test(_built.noted())
    assert kept.started != handed, "the end of a test left the next test a clock it was handed"
    assert ((history.runs_folder() / f"{kept.run}.json").is_file(), len(list((tmp_path / "handed").glob("*")))) == (
        True, 2), "the end of a test left the next test's runs in a folder an earlier test handed the controller"

    at_start = _built.noted()
    host, heard = build_run_host(), RunText(controller())
    host.dispatch(ticking)
    with pytest.raises(AssertionError, match="ended with a run still live; it was asked to stop, and its end"):
        _built.end_of_test(at_start)
    assert [status.outcome for status in heard.ended] == ["stopped"] and not controller().is_live(), (
        "a run left live was not stopped, or its end not handled, before its panel went")
    assert controller()._run.token is None, "the run's end did not let go of its token"
    assert not shiboken6.isValid(host), "a panel whose run had stopped was not let go"
    later, got = build_run_host(), []
    later.dispatch(lambda: "ok", on_result=got.append)
    turn_until(app, lambda: got and not controller().is_live(), 10)
    assert got == ["ok"], f"a later run was refused: {later.log_pane.toPlainText()!r}"

    at_start = _built.noted()
    slow, heard = build_run_host(), RunText(controller())
    slow.dispatch(lambda: time.sleep(2))     # no line to stop at
    with pytest.raises(AssertionError, match="had not stopped 0.2 s later"):
        _built.end_of_test(at_start, within=0.2)
    at_start = _built.noted()
    beside = build_run_host()
    _built.end_of_test(at_start)
    assert not shiboken6.isValid(beside) and controller().is_live(), (
        "the end of the next test waited for a run an earlier test left live, or kept what that test built")
    turn_until(app, lambda: not controller().is_live(), 10)
    assert shiboken6.isValid(slow) and len(heard.ended) == 1 and controller()._run.token is None, (
        "a panel was deleted under a run that had not stopped, or that run's end did not find it")
    _built.keep(slow)                         # let go when this test ends, as the fixture lets go any host
    _built.keep(heard)

def test_a_deleted_panel_leaves_the_set_a_run_locks_and_a_later_run_starts():
    """A run locks the controls of every panel in the set each panel enrols in, and a panel that ran something is
    still held in Python once it is deleted, by its run's own signals (and here by this test's name of it). So a
    deleted panel leaves the set as its object goes: a second host's run then starts, locks and frees the panels
    that live, and completes with nothing raised, and no panel of the set is gone."""
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent

    app = qt_app()

    def run(host):
        """Run a short function on ``host``, turn the event loop until its run has ended, and say what it gave."""
        got = []
        host.dispatch(lambda: "done", on_result=got.append)
        turn_until(app, lambda: got and not controller().is_live(), 10)
        return got

    first = build_run_host()
    assert run(first) == ["done"] and first in RunHost._instances
    first.deleteLater()
    QCoreApplication.sendPostedEvents(first, QEvent.DeferredDelete)
    assert not shiboken6.isValid(first), "the host was not deleted"
    assert [panel for panel in RunHost._instances if not shiboken6.isValid(panel)] == [], (
        "a deleted panel is still among the panels a run locks")
    second = build_run_host()
    assert run(second) == ["done"] and not controller().is_live(), "a run after a deleted panel did not complete"

def test_cancel_is_not_consumed_by_a_non_worker_thread():
    """The window's own thread writes to our stream too, the redirect being process-wide (tqdm's monitor
    thread did as well, before it was turned off). If that write consumed the cancel latch, it would raise
    where nobody catches it and leave the worker to sail past a fired latch -- silently losing the cancel.
    Only the armed (worker) thread may raise."""
    import threading
    from core.gui.streams import CancelToken, WorkerCancelled

    token = CancelToken()
    token.requested.set()
    out = {}

    def worker():
        token.arm()                            # redirect_streams arms on the worker thread
        # a non-worker write happens first and must NOT consume the latch
        other = threading.Thread(target=token.check)
        other.start()
        other.join()
        try:
            token.check()                      # the worker's own next write MUST still raise
        except WorkerCancelled:
            out["worker_raised"] = True

    th = threading.Thread(target=worker)
    th.start()
    th.join(3.0)
    assert out.get("worker_raised") is True, "the cancel was consumed by a non-worker thread and lost"

def test_inference_config_restore_with_a_stale_model_does_not_desync_the_bounds_picker():
    """A corrupt/version-skewed .ini with an unknown model must not leave the (Prior-tab) bounds picker
    pointing at a nonexistent folder while the Config combo shows a real default. The picker is repointed
    when the model is APPLIED, so drive that path. Step 1 lists the models a training on sets of recordings
    trains, the typed model while the models of one's own are registered; it is configured from its twin's folder of
    bounds files."""
    from core import config
    from core.gui import remembered
    from core.gui import settings as st
    from core.SBI import set_models
    from tests._fixtures import TYPED_MODEL, models_of_your_own

    qt_app()
    qs = st.settings()
    qs.setValue(remembered.SETS_MODEL_KEY, "NOT_A_REAL_MODEL")
    qs.sync()

    with models_of_your_own():
        screen = build_inference()
        model = screen.config_panel.model_combo.currentData()
        assert model == TYPED_MODEL, model
        screen.config_panel._build_config()                 # apply -> new_draft -> repoint the picker
        picker = screen.prior_panel.bounds_picker
        assert picker.base_path == config.bounds_folder(set_models.bounds_model(model)) == config.bounds_folder(
            "NADROWSKI")
        assert picker.combo.count() > 0, "the bounds picker was left empty by a stale model"

# ── error dialogs ────────────────────────────────────────────────────────────────────────────────
def test_on_error_puts_the_traceback_in_details_not_the_body():
    """A failure's traceback is never pasted whole into the words that say it. A failure at a click,
    which a click handler hands to its page as it caught it, keeps the red box, its traceback in a
    collapsible Details panel. A run's failure is told by no box: the run's page says when it failed with
    the error's message, and its kind and traceback are behind "Show the full error"."""
    from tests._fixtures import all_asked, asked, forget_asked

    app = qt_app()

    panel = build_run_host()
    panel._on_error(RuntimeError("Something failed"),
                    "Traceback (most recent call last):\n  ...\nRuntimeError: Something failed")
    told = asked()
    assert told.sentence == "Something failed"
    assert "Traceback" in told.detail, "the traceback was not routed to Details"
    assert "Traceback" not in told.sentence, "the traceback leaked into the body"

    def crash():
        raise RuntimeError("Something failed")

    forget_asked()
    panel.dispatch(crash)
    turn_until(app, lambda: not controller().is_live(), 10)
    view = panel.run_view
    assert all_asked() == [], "a run's failure opened a box"
    said = (view.failure_row.sentence.plain_text(), view.failure_message.text())
    assert (said[0].startswith("On "), said[0].endswith(": Something failed."), said[1],
            view.failure_message.isVisibleTo(view)) == (True, True, "Something failed", False), said
    assert not any("Traceback" in words or "RuntimeError" in words for words in said), said
    assert not view.full_error.isVisibleTo(view), "the full error was shown before it was asked for"
    assert (panel.results.currentWidget() is view, view.file_line.isVisibleTo(view)) == (True, False), (
        "a failed run that keeps no file gave its page back, or says the full error is in a file it has not")
    view.full_error_button.click()
    shown = view.full_error.toPlainText()
    assert (view.full_error.isVisibleTo(view), "Traceback" in shown, "RuntimeError: Something failed" in shown) == (
        True, True, True), shown


# ── the session dialog guard and the pane recorder ───────────────────────────────────────────────
def test_an_unexpected_modal_is_recorded_in_shown_and_returns_zero(monkeypatch):
    """Offscreen, QMessageBox.exec() spins a nested event loop that nothing ever closes: a box a test
    did not fake itself was a STALL past the ten-minute tool-call limit (no timeout plugin is
    installed), not a failure anyone could read. The session guard (tests/conftest.py::
    _no_modal_dialogs) turns it into a record -- the box lands in tests/_fixtures.SHOWN and exec
    returns 0 with no button clicked, which the consent dialogs read as Cancel and MainWindow.closeEvent
    reads as its ignore branch -- and _clear_shown empties the list before every test, so SHOWN[-1] is
    always the box the code under test just tried to show. A test's own answer, layered with the test's
    monkeypatch the way tests/_dialogs.py's choose() does, wins while it is installed, and the guard is
    back the moment it is undone. The question class stands under the same guard, through the same
    function, so a question nobody answered is recorded and takes its safe answer."""
    from PySide6.QtWidgets import QMessageBox
    from tests._fixtures import SHOWN, qt_app

    qt_app()
    assert SHOWN == [], "SHOWN must be empty at the start of every test"
    box = QMessageBox()
    box.setText("an unexpected modal")
    assert box.exec() == 0
    assert SHOWN == [box] and box.clickedButton() is None

    monkeypatch.setattr(QMessageBox, "exec", lambda self: 7)
    assert QMessageBox().exec() == 7 and SHOWN == [box], "a test's own fake must win while installed"
    monkeypatch.undo()
    assert QMessageBox().exec() == 0 and len(SHOWN) == 2, "the session guard must be back after undo"
    # the question class stands under the same guard
    from PySide6.QtWidgets import QDialog
    from core.gui.widgets.ask import Ask
    guard = vars(QMessageBox).get("exec")
    assert guard is not None and vars(Ask).get("exec") is guard, \
        "the session guard does not stand on the question class: its exec would open for real"
    question = Ask(None, "Stop training?", "The fit so far will be lost.", "Keep training", "Stop and lose the fit")
    said = []                                     # a pressed safe answer leaves the result at 0 as well,
    question.finished.connect(said.append)        # so what the question itself says is heard
    before = len(SHOWN)
    assert question.exec() == 0 == QDialog.DialogCode.Rejected and SHOWN[-1] is question and len(SHOWN) == before + 1
    assert question.result() == 0 and not question.isVisible() and said == [], "the guard showed or answered the question"
    monkeypatch.setattr(Ask, "exec", lambda self: 7)
    assert question.exec() == 7 and len(SHOWN) == before + 1, "a test's own fake must win while installed"
    monkeypatch.undo()
    assert question.exec() == 0 and len(SHOWN) == before + 2, "the session guard must be back after undo"


def test_the_guard_also_stands_on_the_older_spelling_of_the_blocking_call():
    """The binding still offers ``exec_``, the older spelling of a dialog's blocking call. Today it hands that
    call on to ``exec`` and so to the session guard, but through a lookup of its own that it keeps for each
    dialog; so the guard (tests/conftest.py::_no_modal_dialogs) stands on the older name as well, on both
    classes, and a box or a question opened that way is recorded and takes its safe answer at once, whatever the
    binding does. The guard is read by name first, so that the two openings below can never open for real and
    stall the run."""
    from PySide6.QtWidgets import QMessageBox
    from core.gui.widgets.ask import Ask
    from tests._fixtures import all_asked, qt_app

    qt_app()
    guard = vars(QMessageBox).get("exec")
    assert guard is not None and vars(QMessageBox).get("exec_") is guard and vars(Ask).get("exec_") is guard, (
        "the session guard does not stand on exec_, the older spelling of exec: a box or a question opened "
        "through it would open for real")
    box = QMessageBox()
    box.setText("An unexpected box, opened the older way.")
    question = Ask(None, "Stop training?", "The fit so far will be lost.", "Keep training", "Stop and lose the fit")
    assert (box.exec_(), question.exec_(), question.isVisible()) == (0, 0, False), (
        "an opening through exec_ did not take the safe answer at once")
    assert [(said.sentence, said.safe) for said in all_asked()] == [
        ("An unexpected box, opened the older way.", "OK"), ("The fit so far will be lost.", "Keep training")], (
        "an opening through exec_ was not recorded")


def test_an_opening_is_recorded_opens_nothing_and_fails_the_check(request, tmp_path):
    """An "Open" button hands a file or a folder to the computer, which would open a window on the screen. The session
    guard (tests/conftest.py::_no_folders_opened) stands in for the one way the window opens anything: it keeps what
    would have been opened, opens nothing, and answers as an opening that succeeded. What fails a test is the per-test
    check on what nobody read, run at teardown."""
    import pytest
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QDesktopServices
    from tests._dialogs import OPENED, check_openings_read, opened
    from tests._fixtures import qt_app
    qt_app()
    assert {"_no_folders_opened", "_every_opening_is_read"} <= set(request.fixturenames), \
        "both guards must be in force for every test without being asked for"   # BEFORE any opening
    assert OPENED == [], "OPENED must be empty at the start of every test"
    folder = QUrl.fromLocalFile(str(tmp_path))
    assert QDesktopServices.openUrl(folder) is True
    assert QDesktopServices.openUrl(QUrl("https://example.org/a")) is True
    with pytest.raises(AssertionError, match="open what it never read"):
        check_openings_read()
    assert opened() == [folder.toLocalFile(), "https://example.org/a"] and OPENED == []
    check_openings_read()


def test_an_unanswered_file_chooser_is_recorded_returns_cancelled_and_fails_the_check(request):
    """A file chooser is the second thing that stalls an offscreen run: QFileDialog's statics spin a
    nested event loop of their own, and a patched ``exec`` does not reach them. The session guard
    (tests/conftest.py::_no_file_choosers) stands in for the two the window calls. It records the
    call and returns what Cancel returns, and it never raises: a chooser is opened from a clicked
    slot, and an exception raised inside a slot does not reach the test that clicked. What fails a
    test is the per-test check on the calls nobody answered, run at teardown."""
    import pytest
    from PySide6.QtWidgets import QFileDialog
    from tests._fixtures import CHOOSER_CALLS, check_choosers_answered, qt_app

    qt_app()
    assert {"_no_file_choosers", "_every_file_chooser_is_answered"} <= set(request.fixturenames), \
        "both guards must be in force for every test without being asked for"   # BEFORE any chooser
    assert CHOOSER_CALLS == [], "CHOOSER_CALLS must be empty at the start of every test"
    try:
        assert QFileDialog.getSaveFileName(None, "Save a thing", "thing.txt", "Text file (*.txt)") == ("", "")
        assert QFileDialog.getOpenFileName(None, "Pick a thing", "", "Data (*.csv)") == ("", "")
        # a selected filter after the filter, as matplotlib's toolbar passes one; then Qt's keywords
        assert QFileDialog.getSaveFileName(None, "Five", "start", "PNG (*.png)", "PNG (*.png)") == ("", "")
        assert QFileDialog.getOpenFileName(parent=None, caption="Keywords", dir="here",
                                           filter="All files (*)") == ("", "")
        assert CHOOSER_CALLS == [("save", "Save a thing", "thing.txt", "Text file (*.txt)", None),
                                 ("open", "Pick a thing", "", "Data (*.csv)", None),
                                 ("save", "Five", "start", "PNG (*.png)", None),
                                 ("open", "Keywords", "here", "All files (*)", None)]
        assert CHOOSER_CALLS[0].kind == "save" and CHOOSER_CALLS[0].answer is None
        with pytest.raises(AssertionError) as failed:
            check_choosers_answered()
        for needle in ("save 'Save a thing'", "open 'Pick a thing'", "answer_chooser"):
            assert needle in str(failed.value), str(failed.value)
        # That the check is made at the end of every test is the per-test fixture's doing, so the function the
        # fixture was made from is driven here as the test runner drives it: what stands before its ``yield``,
        # a test, then the rest. Once round a test that leaves a chooser unanswered, once round one that opens
        # none. tests/ is no package, so pytest holds its conftest under a name of its own.
        here = Path(__file__).resolve().with_name("conftest.py")
        guards = next(plugin for plugin in request.config.pluginmanager.get_plugins()
                      if getattr(plugin, "__file__", None) and Path(plugin.__file__).resolve() == here)
        around_a_test, seen = guards._every_file_chooser_is_answered.__wrapped__, []
        for leaves_one_open in (True, False):
            run = around_a_test()
            next(run)
            seen.append(len(CHOOSER_CALLS))              # before the test: the record is emptied
            if leaves_one_open:
                QFileDialog.getOpenFileName(None, "Left open", "", "")
            try:
                next(run)
            except AssertionError as failed_at_the_end:
                seen.append("open 'Left open'" in str(failed_at_the_end))
            except StopIteration:
                seen.append("ended")
            seen.append(len(CHOOSER_CALLS))              # after it: emptied again, whether the check failed or not
        assert seen == [0, True, 0, 0, "ended", 0], seen
    finally:
        CHOOSER_CALLS.clear()            # opened on purpose: this test's own teardown must find none


def test_answer_chooser_answers_every_later_chooser_and_a_cancel_counts_as_an_answer(request, monkeypatch):
    """A test that expects a chooser answers it BEFORE the click, with the path the operator picks or
    with "" for a cancel; either way the call is recorded with its answer and the check at teardown
    passes. The answer lasts until the test ends. A test's own fake over the static still wins while
    installed and records nothing, and its undo puts the session guard back."""
    from PySide6.QtWidgets import QFileDialog, QPushButton
    from tests._fixtures import CHOOSER_CALLS, answer_chooser, check_choosers_answered, qt_app

    qt_app()
    assert "_no_file_choosers" in request.fixturenames                           # BEFORE any chooser
    try:
        answer_chooser(monkeypatch, "out/report.txt")
        assert QFileDialog.getSaveFileName(None, "First", "", "") == ("out/report.txt", "")
        assert QFileDialog.getOpenFileName(None, "Second", "", "") == ("out/report.txt", "")

        answer_chooser(monkeypatch, "")                  # the operator cancels, and the test says so
        button, got = QPushButton("Save"), []      # its slot names no widget: the button dies with the test
        button.clicked.connect(lambda: got.append(QFileDialog.getSaveFileName(None, "From a slot", "", "")))
        button.click()
        assert got == [("", "")]
        assert [(c.title, c.answer) for c in CHOOSER_CALLS] == [
            ("First", "out/report.txt"), ("Second", "out/report.txt"), ("From a slot", "")]
        check_choosers_answered()                        # three calls, three answers: nothing to fail

        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: ("own.txt", ""))
        assert QFileDialog.getSaveFileName(None, "Own") == ("own.txt", "") and len(CHOOSER_CALLS) == 3
        monkeypatch.undo()                               # the fake AND the answer are withdrawn
        assert QFileDialog.getSaveFileName(None, "Back", "", "") == ("", "")
        assert CHOOSER_CALLS[-1] == ("save", "Back", "", "", None)
    finally:
        CHOOSER_CALLS.clear()            # the last call went unanswered on purpose


def _raw_box(icon, title, text, *, beneath="", detail="", standard=None, added=(), default=None):
    """An unshown QMessageBox built the way the window builds each of its shapes."""
    from PySide6.QtWidgets import QMessageBox
    box = QMessageBox()
    box.setIcon(icon)
    box.setWindowTitle(title)
    box.setText(text)
    if beneath:
        box.setInformativeText(beneath)
    if detail:
        box.setDetailedText(detail)
    if standard is not None:
        box.setStandardButtons(standard)
    made = {words: box.addButton(words, role) for words, role in added}
    if default is not None:
        box.setDefaultButton(made.get(default, default))
    return box


def _three_answers():
    from PySide6.QtWidgets import QMessageBox as B
    return (("Save && close", B.AcceptRole), ("Close without saving", B.DestructiveRole),
            ("Keep editing", B.RejectRole))


def test_asked_reads_each_shape_of_box_into_one_record():
    """Every shape of box the window builds, never shown, read into the same record of words."""
    from PySide6.QtWidgets import QMessageBox as B
    from tests._fixtures import Asked, all_asked, asked, forget_asked

    qt_app()
    assert "exec" in B.__dict__, \
        "the session guard is not in force: a raw exec() would stall the run"
    tb = "Traceback (most recent call last):\n  ...\nRuntimeError: it failed"
    noted = "A stop was asked for before the run failed."
    held = "This session holds:\n  a prior\n\nEvery one of them STAYS ON DISK."
    two = (("Apply and start a new session", B.DestructiveRole), ("Keep this session", B.RejectRole))
    one = dict(items=(), answers=("OK",), default="OK", safe="OK", loses_work=False)
    refusal = dict(kind="refusal", title="Check your inputs", marker="warn", detail="", **one)
    error = dict(kind="error", title="Error", marker="err", sentence="it failed", **one)
    session = dict(kind="question", title="Start a new session?", marker="warn", sentence="Replace it?",
                   beneath=held, items=(), detail="", safe="Keep this session", loses_work=True,
                   answers=("Apply and start a new session", "Keep this session"))
    shapes = [
        (_raw_box(B.Warning, "Check your inputs", "It is blank.", beneath="Set it in the box.",
                  standard=B.Ok, default=B.Ok),
         Asked(sentence="It is blank.", beneath="Set it in the box.", **refusal)),
        (_raw_box(B.Warning, "Check your inputs", "No cache.", standard=B.Ok, default=B.Ok),
         Asked(sentence="No cache.", beneath="", **refusal)),
        (_raw_box(B.Critical, "Error", "it failed", detail=tb),          # only "Show Details..."
         Asked(beneath="", detail=tb, **error)),
        (_raw_box(B.Critical, "Error", "it failed"),                     # no button at all
         Asked(beneath="", detail="", **error)),
        (_raw_box(B.Critical, "Error", "it failed", beneath=noted, detail=tb),
         Asked(beneath=noted, detail=tb, **error)),
        (_raw_box(B.Warning, "Cannot edit model", "Could not load 'M':\nbad", standard=B.Ok),
         Asked(kind="notice", title="Cannot edit model", marker="warn",
               sentence="Could not load 'M':\nbad", beneath="", detail="", **one)),
        (_raw_box(B.Information, "A task is running", "Wait for it.", standard=B.Ok),
         Asked(kind="notice", title="A task is running", marker="info", sentence="Wait for it.",
               beneath="", detail="", **one)),
        (_raw_box(B.Warning, "Delete model", "Delete 'M'?", beneath="This removes its files.",
                  standard=B.Yes | B.No, default=B.No),
         Asked(kind="question", title="Delete model", marker="warn", sentence="Delete 'M'?",
               beneath="This removes its files.", items=(), detail="", answers=("Yes", "No"),
               default="No", safe="No", loses_work=False)),
        (_raw_box(B.Warning, "Start a new session?", "Replace it?", beneath=held, added=two,
                  default="Keep this session"),
         Asked(default="Keep this session", **session)),
        (_raw_box(B.Warning, "Start a new session?", "Replace it?", beneath=held, added=two),
         Asked(default=None, **session)),                                # never a guessed default
        (_raw_box(B.Warning, "Unsaved changes", "The model has changes that are not saved.",
                  beneath="Saving keeps them for the next launch.", added=_three_answers(),
                  default="Save && close"),
         Asked(kind="question", title="Unsaved changes", marker="warn",
               sentence="The model has changes that are not saved.",
               beneath="Saving keeps them for the next launch.", items=(), detail="",
               answers=("Save & close", "Close without saving", "Keep editing"),
               default="Save & close", safe="Keep editing", loses_work=True)),
    ]
    forget_asked()
    for box, _want in shapes:
        assert box.exec() == 0 and box.clickedButton() is None      # recorded, shown to nobody
    got = all_asked()
    assert len(got) == len(shapes) == 11
    for (_box, want), have in zip(shapes, got):
        assert have == want, (want.title, have)
    assert asked() == shapes[-1][1]
    assert asked().text == "Saving keeps them for the next launch."
    assert got[1].text == "" and got[8].text == held


def test_asked_fails_in_words_on_nothing_and_forgetting_empties_the_one_list():
    """One list whichever module names it; a record is the words the box had when it was opened."""
    import pytest
    import tests._dialogs as dialogs
    import tests._fixtures as fixtures
    from PySide6.QtWidgets import QMessageBox

    qt_app()
    assert "exec" in QMessageBox.__dict__, \
        "the session guard is not in force: a raw exec() would stall the run"
    assert fixtures.SHOWN is dialogs.SHOWN and fixtures.CHOOSER_CALLS is dialogs.CHOOSER_CALLS
    for name in ("Asked", "record", "asked", "all_asked", "forget_asked", "choose", "answer_chooser"):
        assert getattr(fixtures, name) is getattr(dialogs, name), name
    assert dialogs.all_asked() == []
    with pytest.raises(AssertionError, match="no box was shown"):
        dialogs.asked()
    held = dialogs.SHOWN
    first, second = QMessageBox(), QMessageBox()
    first.setText("one")
    second.setText("two")
    assert first.exec() == 0 and second.exec() == 0
    assert held == [first, second], "the list still holds the boxes themselves, in order"
    assert [a.sentence for a in dialogs.all_asked()] == ["one", "two"] and dialogs.asked().sentence == "two"
    second.setText("changed after it was opened")
    assert dialogs.asked().sentence == "two"
    dialogs.forget_asked()
    assert dialogs.all_asked() == [] and held == [] and dialogs.SHOWN is held, \
        "forgetting must empty the one list in place"
    with pytest.raises(AssertionError, match="not a message box"):
        dialogs.record(object())
    assert held == [], "what could not be read must not be kept"
    held.append(QMessageBox())                       # by hand, past the guard
    with pytest.raises(AssertionError, match="by hand"):
        dialogs.all_asked()
    dialogs.forget_asked()


def test_choose_clicks_the_answer_it_was_given_and_a_box_without_it_takes_its_safe_one(monkeypatch):
    """An answer is a CLICK on the box's own button, which is how the window reads one."""
    import pytest
    from PySide6.QtWidgets import QMessageBox as B
    from tests._fixtures import all_asked, choose, forget_asked

    qt_app()
    assert "exec" in B.__dict__, \
        "the session guard is not in force: a raw exec() would stall the run"

    def clicked(which):
        if which == "yes or no":
            box = _raw_box(B.Warning, "Delete model", "Delete 'M'?", standard=B.Yes | B.No, default=B.No)
        elif which == "three":
            box = _raw_box(B.Warning, "Unsaved changes", "The model has changes that are not saved.",
                           added=_three_answers(), default="Save && close")
        elif which == "refused":
            box = _raw_box(B.Warning, "Check your inputs", "It is blank.", standard=B.Ok, default=B.Ok)
        else:
            box = _raw_box(B.Critical, "Error", "it failed")
        got = box.exec()
        pressed = box.clickedButton()
        return got, (None if pressed is None else pressed.text())

    # the other answer: the one that is not the safe one, on a box with exactly two
    counts = []
    forget_asked()
    choose(monkeypatch, other=True, during=lambda: counts.append(len(all_asked())))
    assert clicked("yes or no") == (B.Yes, "&Yes"), "the window reads this box as exec() == Yes"
    assert clicked("refused") == (0, None), "one answer: there is no other, so it stays unanswered"
    assert clicked("failed") == (0, None)
    assert clicked("three") == (0, None), "three answers: 'the other' names none of them"
    assert counts == [1, 2, 3, 4], "recorded first, then `during`, then the click"

    # by its words as shown: no mnemonic mark, a doubled one read as one
    for words, raw in (("Save & close", "Save && close"), ("Close without saving", "Close without saving"),
                       ("Keep editing", "Keep editing")):
        choose(monkeypatch, words=words)
        assert clicked("three")[1] == raw, words
    choose(monkeypatch, words="No such answer")
    assert clicked("three") == (0, None)
    choose(monkeypatch, words="Yes")
    assert clicked("yes or no")[0] == B.Yes

    # the default, as Enter presses it; a box whose code set none stays unanswered
    choose(monkeypatch, default=True)
    assert clicked("yes or no") == (B.No, "&No") and clicked("three")[1] == "Save && close"
    assert clicked("failed") == (0, None)

    # nothing chosen is the unanswered guard again, still recorded; and one way of choosing at most
    choose(monkeypatch)
    before = len(all_asked())
    assert clicked("yes or no") == (0, None) and len(all_asked()) == before + 1
    for bad in (dict(words="Yes", other=True), dict(other=True, default=True)):
        with pytest.raises(TypeError, match="at most one"):
            choose(monkeypatch, **bad)
    monkeypatch.undo()
    assert clicked("yes or no") == (0, None) and len(all_asked()) == before + 2, \
        "the session guard must be back after the undo"


def _the_guard_stands_on_the_question():
    """Called before anything that could reach the question's ``exec``: a real one opens a dialog that nothing
    closes, which stalls the run where a failed assertion would only fail it."""
    from PySide6.QtWidgets import QMessageBox
    from core.gui.widgets.ask import Ask
    guard = vars(QMessageBox).get("exec")
    assert guard is not None and vars(Ask).get("exec") is guard, (
        "the session guard does not stand on the question class, so its exec would open for real: "
        "tests/conftest.py::_no_modal_dialogs")


def _the_questions_let_go():
    """Carry out the deletion each question was asked for when it was answered. In the window the next turn
    of the event loop does it; no loop turns under the suites, so a question would stay, hidden, to the end
    of the run. Aimed at the dialogs this test opened and at nothing else in the process. Hands back how
    many there were, how many of them were still there before, and how many are after."""
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication
    from shiboken6 import isValid
    from tests._fixtures import SHOWN
    dialogs = list(SHOWN)
    before = sum(isValid(dialog) for dialog in dialogs)
    for dialog in dialogs:
        QApplication.sendPostedEvents(dialog, QEvent.Type.DeferredDelete)
    return len(dialogs), before, sum(isValid(dialog) for dialog in dialogs)


def test_asked_reads_a_question_of_the_shared_class_into_the_same_record():
    """Each way of asking and telling, through the two calls every caller uses, read into the record a
    message box is read into. The words are kept at opening, so they outlive the dialog, and a question
    that asks for a line keeps its label and the line handed in too; and each call lets go of its dialog
    once it is answered, which in the window the next turn of the event loop carries out and here a
    flush aimed at these five dialogs alone."""
    from core.gui.widgets.ask import ask, ask_text
    from tests._fixtures import Asked, all_asked, asked, forget_asked

    qt_app()
    _the_guard_stands_on_the_question()
    tb = "Traceback (most recent call last):\n  ...\nRuntimeError: it failed"
    held, stays = ["the prior retrain_prior", "the posterior retrain"], "Each stays in Records and can be loaded again."
    forget_asked()
    assert ask(None, "Stop training?", "The fit so far will be lost.", "Keep training", "Stop and lose the fit",
               loses_work=True, items=held, beneath=stays) is False
    assert ask(None, "Check your inputs", "Batches must be at least 1.", "OK",
               beneath="Change it in the Batches field.") is False
    assert ask(None, "Error", "it failed", "OK", marker="err", detail=tb) is False
    assert ask(None, "A run is live", "Wait for it to end.", "OK", marker="info") is False
    assert ask_text(None, "Save as a plan", "Only what differs is written.", "Plan name", "Save this plan",
                    text="retrain", items=["batches = 5,000"], beneath=stays) is None
    assert _the_questions_let_go() == (5, 5, 0), "a call kept its dialog after it was answered"
    bare = dict(beneath="", items=(), detail="", loses_work=False)
    told = dict(answers=("OK",), default="OK", safe="OK")
    assert all_asked() == [
        Asked(kind="question", title="Stop training?", marker="warn", sentence="The fit so far will be lost.",
              beneath=stays, items=tuple(held), detail="", answers=("Stop and lose the fit", "Keep training"),
              default="Keep training", safe="Keep training", loses_work=True),
        Asked(kind="refusal", title="Check your inputs", marker="warn", sentence="Batches must be at least 1.",
              **{**bare, "beneath": "Change it in the Batches field."}, **told),
        Asked(kind="error", title="Error", marker="err", sentence="it failed", **{**bare, "detail": tb}, **told),
        Asked(kind="notice", title="A run is live", marker="info", sentence="Wait for it to end.", **bare, **told),
        Asked(kind="question", title="Save as a plan", marker="info", sentence="Only what differs is written.",
              answers=("Save this plan", "Cancel"), default="Save this plan", safe="Cancel", label="Plan name",
              line="retrain", **{**bare, "items": ("batches = 5,000",), "beneath": stays})]
    assert all_asked()[0].text == "\n".join([*held, stays]) and asked().text.splitlines() == ["batches = 5,000", stays]
    forget_asked()                                # two more ways of asking, for the rules that tell the kinds apart:
    ask(None, "Cannot edit model", "It could not be loaded.", "OK")                # a warning that only tells,
    ask(None, "Error", "it failed", "Close", "Try again", marker="err")            # and a failure that asks
    assert ([(told.kind, told.marker) for told in all_asked()], _the_questions_let_go()) == (
        [("notice", "warn"), ("question", "err")], (2, 2, 0)), "a kind was read by the wrong rule, or a dialog was kept"


def test_choose_answers_a_question_of_the_shared_class_and_types_its_line_of_text(monkeypatch):
    """An answer is a click on the question's own button; a line of text is typed into its field first.
    A question that does not offer what was chosen, or whose answer is greyed, is left unanswered. At the
    end every question these calls opened is gone."""
    from core.gui.widgets.ask import ask, ask_text
    from tests._fixtures import all_asked, choose, forget_asked

    qt_app()
    _the_guard_stands_on_the_question()

    def question():
        return ask(None, "Stop training?", "The fit so far will be lost.", "Keep training",
                   "Stop and lose the fit", loses_work=True)

    def telling():
        return ask(None, "Check your inputs", "Batches must be at least 1.", "OK")

    def line(start=""):
        return ask_text(None, "Save as a plan", "Only what differs is written.", "Plan name", "Save this plan",
                        text=start, check=lambda text: "That name is taken." if text == "retrain" else None)

    counts = []
    forget_asked()
    choose(monkeypatch, other=True, during=lambda: counts.append(len(all_asked())))
    assert question() is True and telling() is False, "one answer: there is no other"
    assert line() is None, "the other answer is greyed while the line is empty"
    assert line("retrain 2") == "retrain 2" and line("retrain") is None
    assert counts == [1, 2, 3, 4, 5], "recorded first, then `during`, then the click"
    choose(monkeypatch, other=True, text="  a new name  ")
    assert line() == "a new name" and line("old name") == "a new name" and question() is True
    choose(monkeypatch, other=True, text="retrain")
    assert line("a free name") is None, "a line that does not hold was handed back"
    for words, taken in (("Stop and lose the fit", True), ("Keep training", False), ("No such answer", False)):
        choose(monkeypatch, words=words)
        assert question() is taken and line("old name") is None, words
    choose(monkeypatch, words="Cancel", text="a new name")
    assert line() is None
    choose(monkeypatch, words="Save this plan", text="a new name")
    assert line() == "a new name" and question() is False, "a question does not offer the other form's answer"
    choose(monkeypatch, default=True)                     # Enter
    assert question() is False and telling() is False and line() is None and line("old name") == "old name"
    choose(monkeypatch, text="typed and left")            # nothing chosen: the unanswered guard again
    assert line() is None and question() is False
    before = len(all_asked())
    monkeypatch.undo()
    assert question() is False and line("old name") is None and len(all_asked()) == before + 2, \
        "the session guard must be back after the undo"
    opened, there, left = _the_questions_let_go()
    assert opened == there == len(all_asked()) and left == 0, "a question stayed behind after it was answered"


def test_the_dialog_helpers_import_without_torch_or_the_program():
    """A fresh interpreter: the module that holds the record loads neither torch nor the program."""
    import subprocess
    code = ("import sys, tests._dialogs as d\n"
            "assert d.SHOWN == [] and d.CHOOSER_CALLS == [] and callable(d.answer_chooser)\n"
            "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'sbi', 'core'))\n"
            "assert not bad, bad\n")
    done = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


_RAW_BOX_READS = ("informativeText", "detailedText", "defaultButton", "standardButtons", "buttonRole",
                  "clickedButton", "escapeButton")
_MAY_HOLD_A_RAW_BOX = frozenset({
    "test_an_unexpected_modal_is_recorded_in_shown_and_returns_zero",
    "test_asked_reads_each_shape_of_box_into_one_record",
    "test_asked_fails_in_words_on_nothing_and_forgetting_empties_the_one_list",
    "test_choose_clicks_the_answer_it_was_given_and_a_box_without_it_takes_its_safe_one",
    "_the_questions_let_go",
})


def _direct_box_reads(source: str) -> list[tuple[int, str, str]]:
    """``(line, top-level definition, what)`` for every place a module names the recorded list, reads
    an attribute only a message box has, or replaces the ``exec`` of a class the session guard stands on.
    Parsed, so a comment or a docstring cannot trip it."""
    import ast
    out = []
    for top in ast.parse(source).body:
        owner = getattr(top, "name", "<module>")
        for node in ast.walk(top):
            if ((isinstance(node, ast.Name) and node.id == "SHOWN")
                    or (isinstance(node, ast.Attribute) and node.attr == "SHOWN")
                    or (isinstance(node, ast.alias) and node.name == "SHOWN")):
                out.append((node.lineno, owner, "SHOWN"))
            elif isinstance(node, ast.Attribute) and node.attr in _RAW_BOX_READS:
                out.append((node.lineno, owner, node.attr))
            elif (isinstance(node, ast.Attribute) and node.attr == "exec"
                  and isinstance(node.value, ast.Name) and node.value.id in ("QMessageBox", "Ask")):
                out.append((node.lineno, owner, f"{node.value.id}.exec"))
            elif (isinstance(node, ast.Call) and len(node.args) >= 2
                  and isinstance(node.args[0], ast.Name) and node.args[0].id in ("QMessageBox", "Ask")
                  and isinstance(node.args[1], ast.Constant) and node.args[1].value == "exec"):
                out.append((node.lineno, owner, f'setattr({node.args[0].id}, "exec")'))
    return sorted(set(out))


def test_only_the_dialog_helpers_own_tests_hold_a_raw_message_box():
    """Every other test reads what the window asked through the record, so the class behind a
    question can change with one edit to the helper. The matcher is checked on a snippet first."""
    snippet = ('from tests._fixtures import SHOWN\n'
               'def test_x(monkeypatch):\n'
               '    monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)\n'
               '    assert SHOWN[-1].informativeText() == ""\n'
               'def helper():\n'
               '    """SHOWN and informativeText() in prose are not reads."""\n'
               '    QMessageBox.exec = None\n'
               '    Ask.exec = None; setattr(Ask, "exec", None)\n')
    assert [(line, what) for line, _owner, what in _direct_box_reads(snippet)] == [
        (1, "SHOWN"), (3, 'setattr(QMessageBox, "exec")'), (4, "SHOWN"), (4, "informativeText"),
        (7, "QMessageBox.exec"), (8, "Ask.exec"), (8, 'setattr(Ask, "exec")')], _direct_box_reads(snippet)
    files = sorted(Path(__file__).resolve().parent.glob("test_*.py"))
    assert len(files) >= 20, f"the scan walked only {len(files)} test files"
    found = [f"{p.name}:{line} {owner}: {what}" for p in files
             for line, owner, what in _direct_box_reads(p.read_text(encoding="utf-8"))
             if owner not in _MAY_HOLD_A_RAW_BOX]
    assert not found, (f"{len(found)} direct read(s) of a message box in "
                       f"{len({f.split(':')[0] for f in found})} file(s); read it through asked(), "
                       "all_asked(), forget_asked() and choose() (tests/_dialogs.py):\n  "
                       + "\n  ".join(found))


# ── the one file chooser ─────────────────────────────────────────────────────────────────────────
def test_the_file_chooser_hands_its_title_start_and_filter_to_the_dialog(monkeypatch):
    """``choose_file`` passes the parent, the title, the start value and the filter to the system's
    dialog exactly as given, in that order and by position, asks for a file to save or to open as
    ``save`` says, and returns the path alone. Left out, the start value and the filter are empty."""
    import inspect
    from PySide6.QtWidgets import QFileDialog, QWidget
    from core.gui.file_chooser import choose_file

    qt_app()
    assert str(inspect.signature(choose_file)) == (
        "(parent, title: str, start: str = '', filter: str = '', *, save: bool) -> str")
    parent = QWidget()
    calls = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (
        calls.append(("save", a, k)) or ("C:/out/report.txt", "Text file (*.txt)")))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (
        calls.append(("open", a, k)) or ("C:/in/trace.npy", "All files (*)")))
    assert choose_file(parent, "Save what is shown", "prior_broad.txt", "Text file (*.txt)",
                       save=True) == "C:/out/report.txt"
    assert choose_file(parent, "Select file", "", "Data (*.csv *.npy);;All files (*)",
                       save=False) == "C:/in/trace.npy"
    assert choose_file(None, "Save figure as", save=True) == "C:/out/report.txt"
    assert calls == [
        ("save", (parent, "Save what is shown", "prior_broad.txt", "Text file (*.txt)"), {}),
        ("open", (parent, "Select file", "", "Data (*.csv *.npy);;All files (*)"), {}),
        ("save", (None, "Save figure as", "", ""), {})], calls


def test_a_cancelled_file_chooser_gives_an_empty_path_and_open_or_save_must_be_said(monkeypatch):
    """A cancelled dialog comes back as the empty string in both modes, which is what every caller
    tests for. Whether to open or to save has no default and is said by name, so no call site can
    ask for the wrong one by leaving it out or by position."""
    import pytest
    from PySide6.QtWidgets import QFileDialog
    from core.gui.file_chooser import choose_file

    qt_app()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    for save in (True, False):
        path = choose_file(None, "Save animation", save=save)
        assert path == "" and isinstance(path, str), (save, path)
    with pytest.raises(TypeError):
        choose_file(None, "Save animation")
    with pytest.raises(TypeError):
        choose_file(None, "Save animation", "", "", True)


def test_an_answer_given_to_the_session_guard_reaches_through_the_file_chooser(monkeypatch, tmp_path):
    """The session guard stands on the two static calls, and ``choose_file`` reaches them through
    the class each time it runs. So an answer a test gives the guard is what the function returns,
    to save and to open alike, with no stand-in for the function itself.

    This is the one test here that opens a chooser with no stand-in of its own, so it first makes
    sure the guard is there: Qt's own statics are built-ins and whatever stands in for them is
    not, and a chooser opened on the real ones would stall the run instead of failing it."""
    import inspect
    from PySide6.QtWidgets import QFileDialog
    from core.gui.file_chooser import choose_file
    from tests._fixtures import answer_chooser

    qt_app()
    assert not (inspect.isbuiltin(QFileDialog.getSaveFileName)
                or inspect.isbuiltin(QFileDialog.getOpenFileName)), \
        "Qt's own chooser is on the class: the session guard is missing"   # BEFORE any chooser
    picked = str(tmp_path / "picked.txt")
    answer_chooser(monkeypatch, picked)
    assert choose_file(None, "Save what is shown", "prior_broad.txt", "Text file (*.txt)",
                       save=True) == picked
    assert choose_file(None, "Select file", save=False) == picked


def test_browse_asks_for_a_file_to_open_with_the_fields_own_filter(monkeypatch):
    """The "Browse…" button of a path field asks for a file to OPEN, titled "Select file", with no
    start value and the field's own filter. A cancelled chooser leaves the box as it was; a chosen
    path replaces its text. Reached once through the button and once directly."""
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QFileDialog, QPushButton
    from core.gui.widgets.labeled_inputs import PathField

    qt_app()
    calls, answers = [], iter(["", "C:/data/trace.npy"])
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        lambda *a, **k: calls.append(("open", a, k)) or (next(answers), ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a, **k: calls.append(("save", a, k)) or ("", ""))
    field = PathField()
    field.edit.setText("kept.csv")
    field.findChild(QPushButton).click()
    assert field.value() == "kept.csv", "a cancelled chooser changed the box"
    own = PathField("Traces (*.npy)")
    own._browse()
    assert own.value() == "C:/data/trace.npy"
    assert calls == [("open", (field, "Select file", "", "Data (*.csv *.npy);;All files (*)"), {}),
                     ("open", (own, "Select file", "", "Traces (*.npy)"), {})], calls
    for built in (field, own):      # a field's own slot names the field, so its last name going
        built.deleteLater()         # does not delete it: its own deferred delete is delivered here
        QCoreApplication.sendPostedEvents(built, QEvent.DeferredDelete)


def test_the_picture_viewer_saves_a_png_where_the_chooser_says(monkeypatch, tmp_path):
    """The picture viewer's "Save As…" button asks for a file to SAVE, titled "Save figure as",
    with no start value and the PNG filter, and writes the picture to the path it is given. A
    cancelled chooser writes nothing."""
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QFileDialog
    from core.gui.widgets.figure_window import ImageZoomWindow

    qt_app()
    pixmap = QPixmap(4, 4)
    pixmap.fill()
    window = ImageZoomWindow(pixmap, title="A figure")
    out = tmp_path / "figure.png"
    calls, answers = [], iter([str(out), ""])
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a, **k: calls.append(("save", a, k)) or (next(answers), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        lambda *a, **k: calls.append(("open", a, k)) or ("", ""))
    window._save()
    assert out.read_bytes()[:4] == b"\x89PNG", "the picture was not written where the chooser said"
    out.unlink()
    window._save()
    assert not out.exists(), "a cancelled chooser wrote a file"
    assert calls == [("save", (window, "Save figure as", "", "PNG image (*.png)"), {})] * 2, calls
    window.deleteLater()            # two of its buttons' slots name the viewer: as for a path field
    QCoreApplication.sendPostedEvents(window, QEvent.DeferredDelete)


# ── the pane recorder and the run's text ─────────────────────────────────────────────────────────
def test_a_runs_lines_reach_its_text_in_order_and_a_pages_own_lines_its_pane():
    """End to end, through a page's real ``dispatch``: a print and a ``core`` record from the WORKER reach the
    run's full text, which the run's controller says and ``tests/_runs.RunText`` records, as ``(level, text)``
    and in the order they happened -- records and prints share one ordered sink (streams._Pump) -- and never
    the page's pane. The lines a page writes itself are what ``PaneCapture`` records, at the pane's own default
    level when none is given, and nothing either records reaches the widget.

    A run's lines are published by the pump's daemon thread at 15 Hz as QUEUED cross-thread signals, so the
    Qt loop is turned until the run has ended before anything is read."""
    import logging

    from tests._fixtures import PaneCapture, qt_app

    app = qt_app()

    panel = build_run_host()
    text = RunText(controller())
    cap = PaneCapture(panel)
    before = panel.log_pane.toPlainText()

    def work():
        print("Config built: NADROWSKI")
        logging.getLogger("core.tests.pane_capture").warning("[tsnpe] loaded a NON-AMORTIZED posterior")
        return "done"

    got = []
    panel.dispatch(work, on_result=got.append)
    panel.log_pane.append_line("plain")
    panel.log_pane.append_line("watch out", "warning")
    turn_until(app, lambda: got and not controller().is_live(), 10)

    assert got == ["done"], got
    assert ("info", "Config built: NADROWSKI") in text.lines, text.lines
    assert ("warning", "[tsnpe] loaded a NON-AMORTIZED posterior") in text.lines, text.lines
    texts = text.texts()
    assert texts.index("Config built: NADROWSKI") < texts.index("[tsnpe] loaded a NON-AMORTIZED posterior"), \
        text.lines
    assert cap.lines == [("info", "plain"), ("warning", "watch out")], cap.lines
    assert panel.log_pane.toPlainText() == before, "a run's line, or a line the page wrote, reached the widget"


def test_on_error_routes_a_refusal_to_the_yellow_box():
    """The one place the window tells a refusal from a bug. A Refusal reaching _on_error -- from the
    worker's error signal, or from a click handler that passes what it caught -- opens the YELLOW
    "Check your inputs" box: the core's neutral sentence as the text, this front end's "where to fix
    it" (core/gui/fields.py, looked up by the field key) as the informative line, one OK button which
    is the default, and NO Details -- a refusal is not a crash and a traceback would only say so
    louder. A refusal with no field has no fix sentence and no informative line. The same sentence
    goes to the log pane at warning, so it outlives the click that dismisses the box. And the plain
    string the tabs used to pass still works, and still means "bug": the red box."""
    from core.gui import fields as gui_fields
    from core.refusals import Refusal
    from tests._fixtures import PaneCapture, asked, forget_asked, qt_app

    qt_app()

    panel = build_run_host()
    pane = PaneCapture(panel)
    exc = Refusal("The number of posterior draws is blank (default 1000).",
                  field="n_samples")
    panel._on_error(exc, "Traceback (most recent call last):\n  ...\nRefusal: blank")

    box = asked()
    assert box.kind == "refusal"
    assert box.marker == "warn"
    assert box.sentence == exc.message
    assert box.beneath == gui_fields.fix_sentence("n_samples") != ""
    assert box.detail == "", "a refusal carries no traceback"
    assert box.answers == ("OK",)
    assert box.default == "OK", "OK is the default"
    assert pane.lines[-1] == ("warning", f"{exc.message} {box.beneath}")

    # field=None: no fix sentence, so no informative line, and the log line is the message alone
    forget_asked()
    panel._on_error(Refusal("resume='require' but there is no resumable cache at x."), "")
    assert asked().kind == "refusal"
    assert asked().beneath == ""
    assert pane.lines[-1] == ("warning", "resume='require' but there is no resumable cache at x.")

    # a plain string is still accepted, and is still a bug: the red box
    forget_asked()
    panel._on_error("plain text", "")
    assert (asked().kind, asked().title) == ("error", "Error")
    assert asked().sentence == "plain text"
    assert pane.lines[-1] == ("error", "plain text")


def test_a_refusal_opens_the_yellow_box_without_a_traceback_and_a_bug_is_said_on_its_runs_page():
    """End to end through dispatch(): the exception OBJECT crosses the worker thread on the error
    signal, so the window can tell a refusal from a bug. Worker.run used to flatten every failure to
    (str(e), traceback) and the panel had nothing left to route on -- a refusal raised inside a
    stage (the direction count, a near miss, a narrowed parent's round on a foreign observation, a
    load mismatch) opened the same red Critical box, traceback and all, as a genuine crash. A refusal
    made before anything was spent opens the yellow box, read through asked(), the record the
    class-level QMessageBox.exec guard leaves behind instead of a modal that would stall offscreen; a
    bug opens no box at all: the run's page says it, its traceback behind "Show the full error", and
    nothing of it is said among the page's own lines."""
    from core.gui import fields as gui_fields
    from core.refusals import Refusal
    from tests._fixtures import PaneCapture, all_asked, asked, forget_asked, pump, qt_app

    app = qt_app()

    panel = build_run_host()
    pane = PaneCapture(panel)

    def _run(fn):
        forget_asked()
        panel.dispatch(fn)
        turn_until(app, lambda: not controller().is_live(), 10)
        pump(app, 0.2)
        assert not panel.is_running(), "the panel stayed busy after the failure"

    def refuse():
        raise Refusal("The number of posterior draws must be greater than 0; got 0 (default 1000).",
                      field="n_samples")

    _run(refuse)
    assert all_asked(), "no dialog opened"
    box = asked()
    assert (box.kind, box.marker) == ("refusal", "warn")
    assert box.sentence.startswith("The number of posterior draws must be greater than 0")
    assert box.beneath == gui_fields.fix_sentence("n_samples") != ""
    assert box.detail == "", "a refusal must not carry a traceback"
    assert pane.lines[-1][0] == "warning" and f"'{gui_fields.label('n_samples')}'" in pane.lines[-1][1], pane.lines
    before = list(pane.lines)

    def bug():
        raise RuntimeError("Something failed")

    _run(bug)
    view = panel.run_view
    assert all_asked() == [], "a run's bug opened a box"
    assert (view.failure.isVisibleTo(view), view.failure_message.text()) == (True, "Something failed")
    view.full_error_button.click()
    assert "Traceback" in view.full_error.toPlainText()
    assert "RuntimeError: Something failed" in view.full_error.toPlainText()
    assert pane.lines == before, ("a run's bug was said among the page's own lines", pane.lines)


def test_list_dir_returns_and_the_picker_no_longer_swaps_stdout(tmp_path, capsys):
    """file_manager.list_dir used to PRINT a numbered tree and return the list as a side line, and the
    GUI's ArtifactPicker silenced the tree with contextlib.redirect_stdout -- which reassigns the
    PROCESS-WIDE sys.stdout, the very stream redirect_streams installs for a running worker. A picker
    refreshed mid-run swallowed the worker's output, and a worker teardown inside that window left
    the dead _SignalStream as the process's stdout for good (the hazard base_panel documented and
    locked the whole column against). The listing is now returned and nothing is printed, so the
    picker has nothing to silence: pinned on the function's stdout, on what sys.stdout IS while the
    picker calls it, and on the refresh's source."""
    import io

    import pytest

    from core.Helpers import file_manager
    from core.gui.widgets import artifact_picker
    from core.gui.widgets.artifact_picker import ArtifactPicker
    from tests._fixtures import code_only, qt_app

    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("b")
    (tmp_path / "sub" / "c.rot.pt").write_bytes(b"")
    keep = lambda rel: rel.endswith(".txt")                                  # noqa: E731
    capsys.readouterr()
    got = file_manager.list_dir(str(tmp_path), keep=keep)
    assert sorted(got) == ["a.txt", os.path.join("sub", "b.txt")]
    assert capsys.readouterr().out == "", "list_dir printed its tree"

    qt_app()
    seen, real = [], file_manager.list_dir

    def _spy(path, keep=None):
        seen.append(sys.stdout)
        return real(path, keep=keep)

    marker = io.StringIO()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(artifact_picker.file_manager, "list_dir", _spy)
        mp.setattr(sys, "stdout", marker)
        ap = ArtifactPicker(tmp_path, keep=keep)                             # __init__ refreshes once
        ap.refresh()
    assert len(seen) == 2 and all(s is marker for s in seen), \
        "refresh swapped sys.stdout around list_dir"
    assert sorted(ap.combo.itemData(i) for i in range(ap.combo.count())) == \
        ["a.txt", os.path.join("sub", "b.txt")]
    assert marker.getvalue() == ""
    src = code_only(ArtifactPicker.refresh)
    assert "redirect_stdout" not in src and "StringIO" not in src


def test_the_panel_and_a_plain_widget_show_one_shared_refusal_box(monkeypatch):
    """One yellow box, two callers. RunHost._refusal keeps its signature and its log-pane line, but
    the box itself is core/gui/widgets/refusal_box.show_refusal(parent, exc) -- so Records,
    which is a plain QWidget and NOT a run host on purpose (a run host enrols in
    _instances, and a run in any panel would then grey out the browser while you were reading a
    log), shows the same title, icon, text, fix sentence and single OK button instead of a lookalike
    that drifts from this one.

    Two legs, because "the same box" and "the same code" are different claims. The first compares the
    two boxes field by field through the dialog record. The second pins the DELEGATION: a
    copy-pasted twin in run_host.py would pass the first leg today and rot the first time either
    copy is edited."""
    from PySide6.QtWidgets import QWidget
    from core.gui import fields as gui_fields
    from core.gui.panels import run_host as bp
    from core.gui.widgets.refusal_box import show_refusal
    from core.refusals import Refusal
    from tests._fixtures import PaneCapture, all_asked, forget_asked, qt_app

    qt_app()

    panel = build_run_host()
    pane = PaneCapture(panel)
    holder = QWidget()                      # a parent that is NOT a panel; kept bound for its lifetime
    fix = gui_fields.fix_sentence("n_samples")
    exc = Refusal("The number of posterior draws is blank (default 1000).",
                  field="n_samples")

    forget_asked()
    panel._refusal(exc)
    show_refusal(holder, exc)
    assert len(all_asked()) == 2, [a.sentence for a in all_asked()]
    for who, box in (("panel", all_asked()[0]), ("widget", all_asked()[1])):
        assert box.kind == "refusal", who
        assert box.marker == "warn", who
        assert box.sentence == exc.message, who
        assert box.beneath == fix, who
        assert box.detail == "", f"{who}: a refusal carries no traceback"
        assert box.answers == ("OK",), who
        assert box.default == "OK", f"{who}: OK is default"
    assert pane.lines[-1] == ("warning", f"{exc.message} {fix}")

    # field=None through both callers: no fix sentence, so no informative line at all
    forget_asked()
    bare = Refusal("resume='require' but there is no resumable cache at x.")
    panel._refusal(bare)
    show_refusal(holder, bare)
    assert [a.beneath for a in all_asked()] == ["", ""]
    assert [a.sentence for a in all_asked()] == [bare.message, bare.message]

    # the delegation itself: the panel must CALL the shared helper and keep no box of its own
    calls = []
    monkeypatch.setattr(bp, "show_refusal", lambda parent, e: calls.append((parent, e)))
    forget_asked()
    panel._refusal(exc)
    assert calls == [(panel, exc)], "RunHost._refusal no longer routes through refusal_box"
    assert all_asked() == [], "the panel built a box of its own instead of delegating"
    assert pane.lines[-1] == ("warning", f"{exc.message} {fix}"), \
        "the log-pane line is the panel's own (a plain QWidget has no pane) and must stay"


# ── the artifact browser's table ─────────────────────────────────────────────────────────────────
# NOTHING BELOW READS A STORE. columns_for/cells_for are pure over a Summary (a row needs no second
# manifest read), so every formatting leg builds by hand the Summary it wants, including the
# shapes a real store is slow or awkward to produce -- a cache mid-run, a posterior whose manifest
# records no amortization, a directory with no manifest at all.


def _row(kind, **over):
    """A COMPLETE ``Summary`` of ``kind``, with every field every kind shows set to a recognisable
    value. The cache-only ones (``batches_done``, ``batches_planned``, ``rows``) and the per-kind ones
    (``mode``, ``width``, ``amortized``, ``variant``) keep their dataclass defaults, so a leg that
    wants them passes them: ``over`` replaces any field, and that is how the awkward shapes -- a cache
    mid-run, a posterior with no recorded amortization -- are reached."""
    base = dict(kind=kind, id="20260914T102231", name="run-a", created="2026-09-14T10:22:31",
                note="a note", path=Path("nowhere"), complete=True, reason=None,
                dir_name="run-a__20260914T102231", finished=True)
    base.update(over)
    return Summary(**base)


def _bad_row(kind, **over):
    """An INCOMPLETE ``Summary``, laid out exactly as ``ArtifactStore.list`` builds one
    (core/artifacts/store.py:342): the directory name in both ``id`` and ``dir_name``, no name, no
    created, no note, and a reason."""
    base = dict(kind=kind, id="halfwritten", name="", created="", note="", path=Path("nowhere"),
                complete=False, reason="no manifest.json (incomplete or interrupted)",
                dir_name="halfwritten", finished=False)
    base.update(over)
    return Summary(**base)


def test_columns_for_names_all_seven_kinds_after_name_and_created():
    """Every kind's header row, verbatim, and the set of kinds is CLOSED against KIND_DIRS: a new
    kind added to the store must gain a column list here or fail this, rather than reaching the
    browser as a KeyError at the click. "Name" and "Created" lead every kind and
    "Note" ends every kind; what differs in between is what only that kind has."""
    import pytest

    assert set(at._EXTRA_COLUMNS) == set(KIND_DIRS), "a kind has no column list (or has a stale one)"
    assert columns_for("prior") == ("Name", "Created", "Note")
    assert columns_for("simulation") == ("Name", "Created", "Progress", "Finished", "Note")
    assert columns_for("posterior") == ("Name", "Created", "Mode", "Design", "Amortized", "Note")
    assert columns_for("observation") == ("Name", "Created", "Mode", "Design", "Note")
    assert columns_for("calibration") == ("Name", "Created", "Check", "Design", "Result", "Note")
    assert columns_for("inference") == ("Name", "Created", "Note")
    assert columns_for("diagnostic") == ("Name", "Created", "Check", "Design", "Result", "Note")
    assert columns_for("fit") == ("Name", "Created", "For", "Passes", "State", "Note")
    for kind in KIND_DIRS:
        cols = columns_for(kind)
        assert cols[:2] == ("Name", "Created") and cols[-1] == "Note", kind
    with pytest.raises(KeyError):
        columns_for("plot")             # loud: the kind comes from the screen's own KIND_DIRS selector


def test_cells_for_renders_each_kind_from_the_summary_alone():
    """One cell per column, every one a string, and the same length as the header. The values come off
    the Summary and nothing else -- no store, no manifest, no disk."""
    for kind in KIND_DIRS:
        s = _row(kind)
        cells = cells_for(kind, s)
        assert len(cells) == len(columns_for(kind)), kind
        assert all(isinstance(c, str) for c in cells), (kind, cells)
        assert cells[0] == "run-a" and cells[1] == "2026-09-14T10:22:31", kind
        assert cells[-1] == "a note", kind
    assert cells_for("prior", _row("prior")) == ("run-a", "2026-09-14T10:22:31", "a note")
    assert cells_for("calibration", _row("calibration", note="")) == (
        "run-a", "2026-09-14T10:22:31", "", "", "", "")
    # a record of today's design shows its width as its design, and a diagnostic its variant as its check
    assert cells_for("observation", _row("observation", mode="chi", width=18)) == (
        "run-a", "2026-09-14T10:22:31", "chi", "18", "a note")
    assert cells_for("diagnostic", _row("diagnostic", variant="laplace")) == (
        "run-a", "2026-09-14T10:22:31", "laplace", "", "", "a note")
    # a record on sets of recordings: an average's count and its experiment, a narrowed one's, and a check by the
    # Checks step's words for it, its design and whether it passed
    assert cells_for("posterior", _row("posterior", mode="sets", members=3, design="development", amortized=True)) == (
        "run-a", "2026-09-14T10:22:31", "sets, average of 3", "development", "amortized", "a note")
    assert cells_for("posterior", _row("posterior", mode="sets", design="development", amortized=False))[2:5] == (
        "sets, narrowed", "development", "narrowed")
    assert cells_for("diagnostic", _row("diagnostic", check="step", design="bench", result="passed")) == (
        "run-a", "2026-09-14T10:22:31", "Step check", "The bench design", "Passed", "a note")
    # ablation records variant=None deliberately (core/diagnostics/ablation.py:206): blank, not "None"
    assert cells_for("diagnostic", _row("diagnostic", variant=None))[2] == ""
    # an observation carries no amortization, so it gets no such column at all
    assert "Amortized" not in columns_for("observation")
    # a kept training: the posterior it is to write, its passes and its state's word
    assert cells_for("fit", _row("fit", fit_for="chi_post", fit_passes=10, fit_state="running")) == (
        "run-a", "2026-09-14T10:22:31", "chi_post", "10", "running", "a note")
    assert cells_for("fit", _row("fit"))[2:5] == ("", "", "")


def test_a_numeric_column_sorts_by_its_number_and_not_as_text():
    """``Progress`` and ``Passes`` are cells like "10/12 batches" and "9", and a text sort puts 10
    before 9, so both columns sort by their number.

    The completeness rank still comes FIRST and still survives a descending sort (that is _Row's own
    property, pinned beside this), so what is asserted here is only the order WITHIN the complete
    rows, ascending and descending alike.
    """
    from core.gui.widgets.artifact_table import ArtifactTable, NUMERIC_COLUMNS, cell_key
    from tests._fixtures import qt_app
    qt_app()

    assert cell_key("Progress", "9/12 batches") < cell_key("Progress", "10/12 batches"), "9 sorts before 10"
    assert cell_key("Note", "10") < cell_key("Note", "9"), "... yes: text order, as today"
    assert "Progress" in NUMERIC_COLUMNS
    assert "Passes" in NUMERIC_COLUMNS and cell_key("Passes", "9") < cell_key("Passes", "10")

    rows = [_row("fit", id="s9", name="nine", fit_passes=9),
            _row("fit", id="s10", name="ten", fit_passes=10),
            _row("fit", id="s2", name="two", fit_passes=2)]
    table = ArtifactTable()
    table.set_rows("fit", rows)
    col = list(columns_for("fit")).index("Passes")

    table.apply_sort_state(col, 0)
    got = [table.topLevelItem(i).text(col) for i in range(table.topLevelItemCount())]
    assert got == ["2", "9", "10"], got

    table.apply_sort_state(col, 1)
    got = [table.topLevelItem(i).text(col) for i in range(table.topLevelItemCount())]
    assert got == ["10", "9", "2"], got


def test_a_caches_progress_and_whether_it_finished_come_apart():
    """``complete`` means "has a valid manifest" and a cache is manifested from its first batch on,
    so a row must say BOTH: the progress, and whether the run finished. Both halves of the fraction
    are on the Summary -- ``batches_done`` and ``batches_planned``, the latter lifted from
    ``body["identity"]["n_runs"]`` by the store -- so the cell reads "3/4 batches" and an operator can
    see how far a running cache has to go. The rows-per-batch list is different: it is written only
    by ``mark_complete`` (core/SBI/training_checkpoint.py), so a running cache has no row count and
    the cell adds one only once it exists."""
    running = _row("simulation", name="", batches_done=3, batches_planned=4, rows=None, finished=False)
    done = _row("simulation", name="", batches_done=4, batches_planned=4, rows=(24, 24, 24, 24),
                finished=True)
    assert cells_for("simulation", running)[2:4] == ("3/4 batches", "no")
    assert cells_for("simulation", done)[2:4] == ("4/4 batches · 96 rows", "yes")
    assert cells_for("simulation", _row("simulation", batches_done=1, batches_planned=4))[2] == \
        "1/4 batches"
    # a manifest that records no planned count (nothing writes one today, but a hand-edited or an
    # older manifest can) drops to the count alone rather than showing "1/None"
    assert cells_for("simulation", _row("simulation", batches_done=1, batches_planned=None))[2] == \
        "1 batch"
    assert cells_for("simulation", _row("simulation", batches_done=3, batches_planned=None))[2] == \
        "3 batches"
    # nothing to say at all: no batch count, so no cell -- not "0 batches", which would claim a fact
    assert cells_for("simulation", _row("simulation", batches_done=None))[2] == ""
    # both are complete-with-a-manifest, so `complete` cannot be what the cell is wired to: flip
    # ONLY `finished` and the answer flips with it
    assert columns_for("simulation")[3] == "Finished"
    assert cells_for("simulation", _row("simulation", finished=False))[3] == "no"
    assert cells_for("simulation", _row("simulation", finished=True))[3] == "yes"
    # a kind with no progress to report leaves the cell out entirely
    assert "Progress" not in columns_for("prior")


def test_a_posteriors_amortization_is_spelled_out_and_the_norm_is_named_too():
    """The column, unlike the picker's item text (which suffixes the exception only), names both
    states: a table column that is blank for the common case reads as missing data."""
    assert cells_for("posterior", _row("posterior", mode="chi", width=18, amortized=True)) == (
        "run-a", "2026-09-14T10:22:31", "chi", "18", "amortized", "a note")
    assert cells_for("posterior", _row("posterior", amortized=False))[4] == "narrowed (TSNPE)"
    assert cells_for("posterior", _row("posterior", amortized=None))[4] == ""
    assert cells_for("posterior", _row("posterior", mode=None, width=None))[2:4] == ("", "")


def test_an_unnamed_artifact_shows_its_label():
    """``Summary.label`` is ``(unnamed <id>)``, which is what the pickers show, so the table and the
    dropdowns name the same artifact the same way. A simulation cache is made unnamed
    (``write_simulation_manifest`` writes ``name=""`` for a new set) and reads so until it is named."""
    s = _row("prior", name="")
    assert s.label == "(unnamed 20260914T102231)"
    assert cells_for("prior", s)[0] == "(unnamed 20260914T102231)"


def test_an_incomplete_row_shows_its_directory_name_and_its_reason():
    """A directory with no usable manifest has no id, no name, no created and no note -- six blank
    cells would read as an artifact with nothing in it. It is identified by its ``dir_name`` (the
    handle ``remove_incomplete`` takes) and carries its reason in the third column, in place of the
    kind's own columns."""
    for kind in KIND_DIRS:
        cells = cells_for(kind, _bad_row(kind))
        assert len(cells) == len(columns_for(kind)), kind
        assert cells[0] == "halfwritten", kind
        assert cells[1] == "", kind
        assert cells[2] == "no manifest.json (incomplete or interrupted)", kind
        assert all(c == "" for c in cells[3:]), (kind, cells)
    assert cells_for("simulation", _bad_row("simulation", reason=None))[2] == ""


def test_the_table_is_flat_read_only_and_selects_whole_rows():
    """A QTreeWidget used FLAT, not a hand-built grid of QLabels: the chi probe table's and
    ModelsScreen.refresh_models' row-building idiom neither sorts nor scales, and the store can hold
    hundreds of rows. No expander column in front of "Name", no in-place editing (a note is edited in
    its own box, so a double-click must not turn a cell into a line edit), one row at a time because
    delete is one artifact at a time."""
    from PySide6.QtWidgets import QAbstractItemView

    qt_app()
    table = ArtifactTable()
    assert table.rootIsDecorated() is False
    assert table.isSortingEnabled() is True
    assert table.selectionBehavior() == QAbstractItemView.SelectRows
    assert table.selectionMode() == QAbstractItemView.SingleSelection
    assert table.editTriggers() == QAbstractItemView.NoEditTriggers
    assert table.current_summary() is None, "an empty table has no selection"


def test_set_rows_fills_the_header_and_hands_back_the_selected_summary():
    """The table holds the Summary objects it was given and returns the selected one, so a caller
    never parses a cell back into a fact -- the detail pane, Note, Delete and Sweep all need the id,
    the kind and the dir_name, none of which is on screen in full."""
    qt_app()
    table = ArtifactTable()
    rows = [_row("posterior", name="beta", created="2026-09-14T10:22:31", amortized=False, width=18,
                 mode="chi"),
            _row("posterior", name="alpha", created="2026-09-10T08:00:00", id="20260910T080000")]
    table.set_rows("posterior", rows)

    assert table.topLevelItemCount() == 2
    header = table.headerItem()
    assert [header.text(c) for c in range(table.columnCount())] == list(columns_for("posterior"))
    first = table.topLevelItem(0)
    assert [first.text(c) for c in range(table.columnCount())] == list(
        cells_for("posterior", rows[0])), "the default sort must put the newest first"

    table.setCurrentItem(first)
    got = table.current_summary()
    assert got is rows[0] and got.id == "20260914T102231"
    table.clearSelection()
    assert table.current_summary() is None


def test_the_default_sort_is_newest_first_with_the_incomplete_rows_last():
    """ArtifactStore.list already returns that order (newest first, incomplete last) and the table
    must not undo it. A QTreeWidget with sorting enabled sorts by column 0 ascending unless told
    otherwise, which would put an alphabetical Name order in front of an operator looking for the run
    they just made -- so the default is "Created" descending. That the incomplete row also lands last
    is _Row's doing and not this constant's; the next test is the one that pins it."""
    qt_app()
    table = ArtifactTable()
    rows = [_row("prior", name="newer", created="2026-09-14T10:22:31"),
            _row("prior", name="older", created="2026-09-10T08:00:00", id="20260910T080000"),
            _bad_row("prior")]
    table.set_rows("prior", rows)
    assert at.DEFAULT_SORT == (1, 1)
    assert table.sort_state() == (1, 1)
    assert [table.topLevelItem(i).text(0) for i in range(3)] == ["newer", "older", "halfwritten"]


def test_an_incomplete_row_sorts_last_under_every_column_and_either_order():
    """Incomplete rows sort last is a PROPERTY of the table, not a side effect of an incomplete row's
    blank `created`. Three of the four sorts below break the accident: sorted by
    Name, "halfwritten" lands BETWEEN "alpha" and "newer" in either direction, and sorted by Created
    ASCENDING its blank cell floats to the very top -- only the default, Created descending, is right
    on its own. So _Row.__lt__ ranks on completeness before the column's own value, and flips that
    rank for a descending sort because Qt inverts the whole comparison; the leftover directories then
    stay at the bottom under every column and in both directions, out of the way of the newest real
    artifact, which is where a selection-driven Delete wants them."""
    qt_app()
    table = ArtifactTable()
    rows = [_row("prior", name="newer", created="2026-09-14T10:22:31"),
            _row("prior", name="alpha", created="2026-09-10T08:00:00", id="20260910T080000"),
            _bad_row("prior")]
    table.set_rows("prior", rows)

    def names():
        return [table.topLevelItem(i).text(0) for i in range(table.topLevelItemCount())]

    table.apply_sort_state(0, 0)                    # Name, ascending: "alpha" < "halfwritten"
    assert names() == ["alpha", "newer", "halfwritten"]
    table.apply_sort_state(0, 1)                    # Name, descending
    assert names() == ["newer", "alpha", "halfwritten"]
    table.apply_sort_state(1, 0)                    # Created, ascending: the blank one does NOT lead
    assert names() == ["alpha", "newer", "halfwritten"]
    table.apply_sort_state(1, 1)                    # Created, descending (the default)
    assert names() == ["newer", "alpha", "halfwritten"]

    # the rows keep their Summaries through every reorder: the item carries its INDEX, not its cells
    table.setCurrentItem(table.topLevelItem(2))
    assert table.current_summary() is rows[2] and not table.current_summary().complete


def test_the_sort_state_round_trips_and_a_narrower_kind_falls_back():
    """What the screen remembers is the kind and the sort -- two PLAIN ints, because QSettings
    stores ints and a Qt enum does not survive the round trip. Plain both ways, and not as a
    convenience: `int(Qt.SortOrder)` raises `TypeError` in PySide6 6.9.3, so the order is read as
    `header().sortIndicatorOrder().value` inside the widget and no caller ever holds a Qt enum. The
    kinds have different widths, so a sort on the posterior's "Amortized" column cannot survive a
    switch to the prior kind: it falls back to the default rather than to column 0, which would
    quietly re-sort by Name -- neither the order the store hands back nor one the user asked for."""
    qt_app()
    table = ArtifactTable()
    posteriors = [_row("posterior", name="beta", amortized=True),
                  _row("posterior", name="alpha", amortized=False, id="20260910T080000",
                       created="2026-09-10T08:00:00")]
    table.set_rows("posterior", posteriors)
    assert [type(v) for v in table.sort_state()] == [int, int], \
        "a Qt enum crossed the seam; int(Qt.SortOrder) raises TypeError on this PySide6"

    table.apply_sort_state(0, 0)                       # by Name, ascending
    assert table.sort_state() == (0, 0)
    assert [table.topLevelItem(i).text(0) for i in range(2)] == ["alpha", "beta"]
    table.apply_sort_state(0, 1)
    assert table.sort_state() == (0, 1)
    assert [table.topLevelItem(i).text(0) for i in range(2)] == ["beta", "alpha"]

    table.apply_sort_state("1", "0")                   # what a QSettings round trip hands back
    assert table.sort_state() == (1, 0)

    table.apply_sort_state(4, 0)                       # by Amortized: posterior-only, column 4
    assert table.sort_state() == (4, 0)
    table.set_rows("posterior", posteriors)
    assert table.sort_state() == (4, 0), "a refill must keep the sort the user chose"

    table.set_rows("prior", [_row("prior", name="p")])  # three columns: 4 is gone
    assert table.columnCount() == 3
    assert table.sort_state() == at.DEFAULT_SORT

    table.apply_sort_state(9, 0)                       # out of range: ignored, never clamped to 0
    assert table.sort_state() == at.DEFAULT_SORT


def test_selection_changed_fires_on_a_selection_and_a_refresh_drops_it():
    """One signal, so the detail pane, the Note box and the two buttons are driven from one place. A
    refresh clears the table, so the selection goes with it and the pane must tolerate a None -- the
    alternative, remembering an id across a refresh, is exactly the dangling state the pickers are
    re-listed to avoid."""
    qt_app()
    table = ArtifactTable()
    fired = []
    table.selection_changed.connect(lambda: fired.append(1))
    rows = [_row("prior", name="p"), _row("prior", name="q", id="20260910T080000",
                                          created="2026-09-10T08:00:00")]
    table.set_rows("prior", rows)
    assert fired == [], "filling an empty table selects nothing"

    table.setCurrentItem(table.topLevelItem(0))
    assert fired, "selecting a row must emit selection_changed"
    assert table.current_summary() is not None

    fired.clear()
    table.set_rows("prior", rows)
    assert table.current_summary() is None, "a refresh must drop the stale selection"
    assert fired, "clearing the selection must emit selection_changed too"


def test_the_stylesheet_paints_the_item_view_in_both_themes():
    """The records table is a tree view, and without rules of its own it would be drawn in the
    toolkit's default: a white grid in the dark theme under a header that matches nothing else. Its
    rules are filled from the look's table of colours, and one name the table does not hold raises
    KeyError inside the fill and takes the WHOLE sheet down, so both themes are built here. What is
    pinned is that the table's own rules resolved: alternate rows, header and selection carry this
    theme's colours, and no placeholder survived."""
    from core.gui import design

    for dark in (False, True):
        qss = design.build_qss(dark)
        for selector in ("QTreeView {", "QTreeView::item", "QHeaderView::section"):
            assert selector in qss, (dark, selector)
        t = design.tokens(dark)
        assert f"alternate-background-color: {t['margin']}" in qss, dark
        assert f"background: {t['margin']}; color: {t['ink_2']}" in qss, (dark, "header section")
        assert "$" not in qss, "an unsubstituted name escaped"
        block = qss.split("QTreeView {", 1)[1].split("}", 1)[0]
        assert f"selection-background-color: {t['accent']}" in block, block


def test_a_sort_applied_before_the_first_fill_is_held_and_not_lost():
    """The screen restores its remembered sort from settings, and nothing says it must do so AFTER
    its first refresh. Before a fill there is no header, so the sort cannot be applied then and there
    -- it is held and spent by the next set_rows, which makes "the sort survives a relaunch" true
    whichever order the screen calls the two in, rather than a sequencing rule the next change has to
    read a docstring to obey. Held, not stored: once spent it cannot come back over a sort the
    user has since chosen."""
    qt_app()
    rows = [_row("prior", name="newer", created="2026-09-14T10:22:31"),
            _row("prior", name="alpha", created="2026-09-10T08:00:00", id="20260910T080000")]

    # (a) restored BEFORE the first fill: the fill must honour it, not DEFAULT_SORT
    table = ArtifactTable()
    table.apply_sort_state(0, 0)                        # by Name, ascending
    assert table.sort_state() == (0, 0), "what was applied must read back, even before a header"
    table.set_rows("prior", rows)
    assert table.sort_state() == (0, 0) != at.DEFAULT_SORT
    assert [table.topLevelItem(i).text(0) for i in range(2)] == ["alpha", "newer"]

    # (b) a SECOND fill keeps the sort chosen since; the spent value does not resurrect
    table.apply_sort_state(1, 1)
    table.set_rows("prior", rows)
    assert table.sort_state() == (1, 1)
    assert [table.topLevelItem(i).text(0) for i in range(2)] == ["newer", "alpha"]

    # (c) after a fill, apply_sort_state is exactly what it was: immediate, out of range ignored
    table.apply_sort_state(0, 1)
    assert table.sort_state() == (0, 1)
    assert [table.topLevelItem(i).text(0) for i in range(2)] == ["newer", "alpha"]
    table.apply_sort_state(9, 0)
    assert table.sort_state() == (0, 1), "an out-of-range column is ignored, not held for later"

    # a held sort naming a column the first kind lacks falls back -- and is spent, not carried to a
    # later kind that happens to be wide enough for it
    other = ArtifactTable()
    other.apply_sort_state(4, 0)                        # the posterior's "Amortized": not a prior's
    other.set_rows("prior", rows)
    assert other.sort_state() == at.DEFAULT_SORT
    other.set_rows("posterior", [_row("posterior", name="p")])
    assert other.sort_state() == at.DEFAULT_SORT, "a spent sort came back on a wider kind"


# ── the window's root sink ───────────────────────────────────────────────────────────────────────
def test_the_windows_root_sink_prefixes_a_library_record_and_resolves_its_stream_late(capsys):
    """Below WARNING to ``sys.stdout``, at WARNING and above to ``sys.stderr``, BOTH RESOLVED AT EMIT
    TIME, as ``library: <logger name>: <message>``.

    Resolving late is the FIX, not the bug: what broke was basicConfig's handler binding the stream at
    CONSTRUCTION and then writing into a stopped pump for the rest of the process, and
    core/tool/logging_console.py already states the resolve-late rule for exactly this reason.
    Resolving late also solves three problems at once with no plumbing -- DURING A RUN those two names
    ARE the run's ``_SignalStream``s, which are thread-safe by construction and feed the pump, so a
    library record arriving on the WORKER thread never touches a widget (a ``log_pane.append_line``
    from the handler would have), and outside a run they are the real console.

    During a run a record reaches the run at its OWN level: the sink hands it whole to the run's stream's
    ``record``, ``info`` below WARNING, ``warning`` at it, ``error`` from ERROR on, so a library's warning
    is a warning on the run's page. What a library PRINTS on the error stream is no record: it reads
    ``err``, the error stream's own level, which carries no warning mark.

    ``logging.warning`` (the module-level function, on the ROOT logger) is sbi's own shape -- its
    leakage warnings at sbi/samplers/rejection/rejection.py:336,359 are that call -- and its logger
    name is ``root``, which names nothing. So for that ONE name the prefix falls back to
    ``record.module``, the basename of the file that logged: ``library: rejection:`` under sbi, and
    this test file's own stem here; that module name is what a user reads on the real screen. A
    library's ``log.exception`` keeps its traceback, with the prefix on the first line only.

    PRISM's own records. BETWEEN RUNS no handler sits on ``core``, so a ``core`` warning reaches this
    sink rather than vanishing, and it is written in the tool's own shape (``warning: ...``), never
    ``library:``. DURING A RUN the pump's handler on ``core`` has already emitted it, so it lands in
    the pane exactly once, at its own level, and the sink stays silent.
    """
    import logging

    from core import logging_root, runs
    from core.gui.app import _library_record_sink
    from tests._fixtures import pump, qt_app

    app = qt_app()
    lib = logging.getLogger("a_library")
    lib.setLevel(logging.INFO)          # a library that lowers its own level; the root sits at WARNING
    logging_root.install(_library_record_sink)
    try:
        capsys.readouterr()
        lib.info("an information record")
        logging.warning("Only 0.5% proposal samples are accepted.")
        cap = capsys.readouterr()
        here = Path(__file__).stem          # record.module: the file that called logging.warning
        assert cap.out == "library: a_library: an information record\n", cap.out
        assert cap.err == f"library: {here}: Only 0.5% proposal samples are accepted.\n", cap.err

        try:
            raise ValueError("the library's own failure")
        except ValueError:
            lib.exception("it failed")
        err = capsys.readouterr().err
        assert err.startswith("library: a_library: it failed\nTraceback (most recent call last):\n"), err
        assert err.endswith("ValueError: the library's own failure\n"), err
        assert sum(ln.startswith("library:") for ln in err.splitlines()) == 1, err

        # between runs: no core handler, so the record reaches the sink -- as PRISM's own voice
        assert runs.LOGGER.handlers == [], runs.LOGGER.handlers
        capsys.readouterr()
        logging.getLogger("core.probe").warning("the pipeline's own voice, between runs")
        logging.getLogger("core.probe").info("and its information record")
        cap = capsys.readouterr()
        assert cap.err == "warning: the pipeline's own voice, between runs\n", cap.err
        assert cap.out == "and its information record\n", cap.out

        signals = WorkerSignals()
        lines = []
        signals.log_batch.connect(lambda batch: lines.extend(batch))
        signals.rows.connect(lambda _s: None)
        with redirect_streams(signals):
            lib.warning("a leaky posterior")
            lib.info("and a quiet note")
            lib.error("a draw that failed")
            print("the library's own print on the error stream", file=sys.stderr)
            logging.getLogger("core.probe").warning("the pipeline's own voice, during a run")
        pump(app)
        assert ("library: a_library: a leaky posterior", "warning") in lines, lines
        assert ("library: a_library: and a quiet note", "info") in lines, lines
        assert ("library: a_library: a draw that failed", "error") in lines, lines
        assert ("the library's own print on the error stream", "err") in lines, lines
        # during a run: the pump's own handler emitted it -- once, at its level, and nothing else did
        mine = [ln for ln in lines if "the pipeline's own voice, during a run" in ln[0]]
        assert mine == [("the pipeline's own voice, during a run", "warning")], lines
    finally:
        logging_root.remove()
        lib.setLevel(logging.NOTSET)


# ── the deferred-cancel critical section ─────────────────────────────────────────────────────────
def test_cancel_deferred_defers_a_cancel_and_never_discards_it():
    """Inside the section none of the three cancel checkpoints fires -- ``_SignalStream.write`` (every
    print and every tqdm redraw), ``_PumpLogHandler.emit`` (every ``core`` record) and
    ``_SignalStream.record`` (every library's record, which the window's root sink hands the run) --
    and the lines still flow. What must NOT happen is the cancel being lost: the token stays REQUESTED,
    its latch stays unfired, and the very next check OUTSIDE the block raises exactly as it would have.

    Re-entrant, because the section nests: the pipeline's rescue block sits inside one and the
    ``training_checkpoint.save`` it calls opens another, so a plain boolean would be cleared by the
    inner block's exit and leave the rest of the outer block unprotected."""
    import logging

    import pytest

    from core import runs
    from core.gui.streams import CancelToken, WorkerCancelled, _PumpLogHandler, _SignalStream

    class _FakePump:
        def __init__(self):
            self.logs = []

        def sink(self, kind, payload):
            self.logs.append((kind, payload))

    token = CancelToken()
    token.arm()                                # redirect_streams does this on the worker thread
    token.requested.set()                      # a stop asked for, latch not yet fired
    fake = _FakePump()
    stream = _SignalStream(fake, "out", "info", token)
    handler = _PumpLogHandler(fake, token)
    record = logging.LogRecord("core.probe", logging.INFO, __file__, 1, "inside the commit", (), None)

    assert runs.cancel_is_deferred() is False, "no section is active outside one"
    with runs.cancel_deferred():
        assert runs.cancel_is_deferred() is True
        with runs.cancel_deferred():           # nested: the section must count, not toggle
            stream.write("a line written mid-commit\n")
            handler.emit(record)
            stream.record("a library's record mid-commit", "warning")
        assert runs.cancel_is_deferred() is True, "the inner block's exit ended the outer section"
        stream.write("and another, still inside the outer section\n")
        assert token.fired is False and token.requested.is_set(), \
            "the cancel fired inside the section instead of being deferred"
    assert runs.cancel_is_deferred() is False

    assert ("log", ("inside the commit", "info")) in fake.logs, fake.logs
    assert ("log", ("a library's record mid-commit", "warning")) in fake.logs, fake.logs
    assert any(kind == "log" and "a line written mid-commit" in payload[0]
               for kind, payload in fake.logs), fake.logs

    with pytest.raises(WorkerCancelled):
        stream.write("the first write after the section\n")
    assert token.fired is True, "the deferred cancel was discarded instead of deferred"


def test_the_checkpoint_commit_runs_inside_the_deferred_cancel_section(tmp_path, monkeypatch):
    """Steps 1-3 of a checkpoint save -- the shard writes, the state.prev copy and the atomic replace
    of state.pt -- are the two-writes-that-must-both-happen case the section exists for: a record
    emitted between the shard fsync and the state replace would raise mid-commit and leave a
    checkpoint pointing at data still in the page cache. The rule in training_checkpoint's module
    docstring stays, and so does the source-reading test that polices it
    (tests/test_user_sbi.py::test_nothing_prints_or_logs_inside_a_checkpoint_commit): the section is
    the guard, that test is the proof the guard is where it is claimed to be.

    The WHOLE save is ONE section, the manifest refresh included (the test below says why that one is
    inside): every step is recorded with the entry number of the section open around it, so a commit
    split into two sections with a gap between them fails here as surely as a step left outside. Two
    saves, because only the second finds a state.pt to copy to state.prev.pt."""
    import contextlib
    from pathlib import Path

    from core import runs
    from core.SBI import training_checkpoint as tc

    entries, open_now, steps = [], [], []
    real_section = tc.cancel_deferred

    @contextlib.contextmanager
    def counted_section():
        entries.append(len(entries))
        open_now.append(entries[-1])
        try:
            with real_section():
                yield
        finally:
            open_now.pop()

    def recorded(fn, name):
        def wrapped(*args, **kwargs):
            steps.append((name(*args), open_now[0] if open_now else None, runs.cancel_is_deferred()))
            return fn(*args, **kwargs)
        return wrapped

    monkeypatch.setattr(tc, "cancel_deferred", counted_section)
    monkeypatch.setattr(tc, "atomic_torch_save",
                        recorded(tc.atomic_torch_save, lambda obj, dest: f"write {Path(dest).name}"))
    monkeypatch.setattr(tc.shutil, "copyfile",
                        recorded(tc.shutil.copyfile, lambda src, dst: f"copy {Path(src).name}"))
    monkeypatch.setattr(tc, "_refresh_manifest", recorded(tc._refresh_manifest, lambda path: "manifest"))

    d = tmp_path / "commit"
    x, th = torch.arange(12.).reshape(4, 3), torch.arange(8.).reshape(4, 2)
    expected = {0: ["write x_000000_000001.pt", "write th_000000_000001.pt", "write state.pt",
                    "manifest"],
                1: ["write x_000001_000002.pt", "write th_000001_000002.pt", "copy state.pt",
                    "write state.pt", "manifest"]}
    for from_batch in (0, 1):
        del steps[:]
        before = len(entries)
        tc.save(d, from_batch=from_batch, batch_k=from_batch + 1, rng={},
                x_buf=x, th_buf=th, run_size=2)
        assert len(entries) == before + 1, \
            f"save {from_batch}: the commit must be ONE section, not {len(entries) - before}"
        assert [name for name, _, _ in steps] == expected[from_batch], steps
        assert all(entry == before and deferred for _, entry, deferred in steps), \
            f"save {from_batch}: every step must run inside that one section: {steps}"
        assert runs.cancel_is_deferred() is False, "the section leaked past the commit"


def test_a_cancel_raised_by_anything_the_manifest_refresh_reaches_is_carried_through_the_save(
        tmp_path, monkeypatch):
    """The manifest refresh is inside the section although it is not the commit point, because a
    cancel raised there is NOT harmless. WorkerCancelled is a BaseException, so the refresh's
    ``except Exception`` does not catch it: it escapes save() AFTER state.pt says batches_done = k but
    BEFORE the pipeline advances its own counter, so the rescue save on the way out commits again from
    the same start and ends a batch short, stranding the shard already on disk past the commit: the
    next run has to set it aside and simulate that batch again.

    Nothing the refresh reaches logs or prints today, and the source-reading silence test only reads
    ``_refresh_manifest``'s OWN body, so this pins it the way the fault would arrive: the store's
    manifest writer, which the refresh calls, learns to log. A stop is asked for before the second
    save; both saves must complete, batches_done must advance, the cache must still load -- and the
    cancel must still be taken at the first record OUTSIDE the section."""
    import logging

    import pytest

    from core.artifacts import store
    from core.gui.streams import CancelToken, WorkerCancelled, _PumpLogHandler
    from core.SBI import training_checkpoint as tc

    class _FakePump:
        def __init__(self):
            self.logs = []

        def sink(self, kind, payload):
            self.logs.append((kind, payload))

    real_writer = store.write_simulation_manifest

    def a_writer_that_speaks(path, identity, **kwargs):
        logging.getLogger("core.artifacts.store").info("refreshing the simulation manifest")
        return real_writer(path, identity, **kwargs)

    monkeypatch.setattr(store, "write_simulation_manifest", a_writer_that_speaks)

    run_size, n_runs = 2, 4
    d = tmp_path / "ck"
    x = torch.arange(float(n_runs * run_size * 3)).reshape(n_runs * run_size, 3)
    th = torch.arange(float(n_runs * run_size * 2)).reshape(n_runs * run_size, 2)
    token = CancelToken()
    token.arm()                                # this thread plays the worker
    fake = _FakePump()
    handler = _PumpLogHandler(fake, token)
    core_logger = logging.getLogger("core")
    core_logger.addHandler(handler)
    try:
        tc.create(d, {"model": "task21-probe", "run_size": run_size, "n_runs": n_runs},
                  schedule_t_scales=torch.ones(n_runs), schedule_Ts=torch.ones(n_runs),
                  inits=torch.zeros(run_size, 3), V=None, probe=torch.zeros(0, dtype=torch.float64),
                  run_size=run_size, n_runs=n_runs)
        tc.save(d, from_batch=0, batch_k=1, rng={}, x_buf=x, th_buf=th, run_size=run_size)

        token.requested.set()                  # a stop asked for, latch not yet fired
        try:
            tc.save(d, from_batch=1, batch_k=2, rng={}, x_buf=x, th_buf=th, run_size=run_size)
        except WorkerCancelled:
            pytest.fail("a record from inside the manifest refresh raised the cancel out of save(): "
                        "the refresh is outside the deferred-cancel section")
        assert token.fired is False and token.requested.is_set(), "the cancel was taken mid-save"
        assert tc.peek(d)["batches_done"] == 2, tc.peek(d)
        xr, thr = tc.load_rows(d, tc.peek(d)["batches_done"], run_size)
        assert torch.equal(xr, x[:4]) and torch.equal(thr, th[:4]), "the cache no longer reads back"
        assert sum(p == ("refreshing the simulation manifest", "info")
                   for k, p in fake.logs if k == "log") == 3, fake.logs   # create + both saves

        with pytest.raises(WorkerCancelled):   # deferred, never discarded
            logging.getLogger("core.probe").info("the first record after the save")
        assert token.fired is True
    finally:
        core_logger.removeHandler(handler)


def test_the_completion_write_runs_inside_the_deferred_cancel_section(tmp_path, monkeypatch):
    """``mark_complete`` is two writes that must both happen: state.pt flips to ``complete`` and the
    manifest follows it. A cancel between them -- or out of anything the manifest refresh reaches,
    whose ``except Exception`` cannot stop a BaseException -- leaves every row committed and the
    manifest still saying the cache is unfinished, so Records labels a finished
    multi-day cache "unfinished" until the next resume happens to rewrite it. So both writes sit in
    one ``runs.cancel_deferred()`` section, as ``save``'s commit does.

    Pinned the way the fault would arrive, as the test above pins ``save``: BOTH writes learn to
    speak -- the state write through ``atomic_torch_save`` and the store's manifest writer -- and a
    stop is asked for before the call. Move either write back out of the section and its own record
    raises the cancel before that write happens: state.pt or the manifest is left unfinished and this
    fails by name. The cancel must still be taken at the first record OUTSIDE the section."""
    import logging

    import pytest

    from core.artifacts import manifest as mf
    from core.artifacts import store
    from core.gui.streams import CancelToken, WorkerCancelled, _PumpLogHandler
    from core.SBI import training_checkpoint as tc

    class _FakePump:
        def __init__(self):
            self.logs = []

        def sink(self, kind, payload):
            self.logs.append((kind, payload))

    run_size, n_runs = 2, 2
    d = tmp_path / "ck"
    x = torch.arange(float(n_runs * run_size * 3)).reshape(n_runs * run_size, 3)
    th = torch.arange(float(n_runs * run_size * 2)).reshape(n_runs * run_size, 2)
    tc.create(d, {"model": "task22-probe", "run_size": run_size, "n_runs": n_runs},
              schedule_t_scales=torch.ones(n_runs), schedule_Ts=torch.ones(n_runs),
              inits=torch.zeros(run_size, 3), V=None, probe=torch.zeros(0, dtype=torch.float64),
              run_size=run_size, n_runs=n_runs)
    tc.save(d, from_batch=0, batch_k=n_runs, rng={}, x_buf=x, th_buf=th, run_size=run_size)

    real_state_write, real_writer = tc.atomic_torch_save, store.write_simulation_manifest

    def a_state_write_that_speaks(obj, dest):
        logging.getLogger("core.Helpers.file_manager").info(f"writing {Path(dest).name}")
        return real_state_write(obj, dest)

    def a_writer_that_speaks(path, identity, **kwargs):
        logging.getLogger("core.artifacts.store").info("refreshing the simulation manifest")
        return real_writer(path, identity, **kwargs)

    monkeypatch.setattr(tc, "atomic_torch_save", a_state_write_that_speaks)
    monkeypatch.setattr(store, "write_simulation_manifest", a_writer_that_speaks)

    token = CancelToken()
    token.arm()                                # this thread plays the worker
    fake = _FakePump()
    handler = _PumpLogHandler(fake, token)
    core_logger = logging.getLogger("core")
    core_logger.addHandler(handler)
    try:
        token.requested.set()                  # a stop asked for, latch not yet fired
        try:
            tc.mark_complete(d, n_runs, rows=(n_runs * run_size, 3))
        except WorkerCancelled:
            pytest.fail("a record from inside the completion write raised the cancel out of "
                        "mark_complete(): a write is outside the deferred-cancel section")
        assert token.fired is False and token.requested.is_set(), "the cancel was taken mid-write"
        said = [p for k, p in fake.logs if k == "log"]
        assert said == [("writing state.pt", "info"), ("refreshing the simulation manifest", "info")], \
            ("both writes must have spoken, or this test measures nothing", fake.logs)
        st = tc.peek(d)
        assert st["complete"] is True and st["batches_done"] == n_runs, st
        m = mf.from_json_text((d / store.MANIFEST).read_text(encoding="utf-8"))
        assert m.body["complete"] is True and m.body["batches_done"] == n_runs, m.body
        assert m.body["rows"] == [n_runs * run_size, 3], m.body

        with pytest.raises(WorkerCancelled):   # deferred, never discarded
            logging.getLogger("core.probe").info("the first record after the completion write")
        assert token.fired is True
    finally:
        core_logger.removeHandler(handler)


def test_cancel_deferred_applies_only_to_the_thread_that_entered_it():
    """PER THREAD: the window runs its task on a worker thread while the GUI thread writes too, so a
    section held on ANOTHER thread must not defer the armed thread's cancel. A process-wide flag would
    let any thread's section swallow the worker's checkpoint for as long as that section stayed open."""
    import threading

    import pytest

    from core import runs
    from core.gui.streams import CancelToken, WorkerCancelled, _SignalStream

    class _FakePump:
        def sink(self, kind, payload):
            pass

    token = CancelToken()
    token.arm()                                # this thread plays the worker
    token.requested.set()
    stream = _SignalStream(_FakePump(), "out", "info", token)
    inside, release, other = threading.Event(), threading.Event(), {}

    def hold_a_section():
        with runs.cancel_deferred():
            other["deferred"] = runs.cancel_is_deferred()
            inside.set()
            release.wait(10)

    t = threading.Thread(target=hold_a_section, daemon=True)
    t.start()
    try:
        assert inside.wait(10), "the other thread never entered its section"
        assert other["deferred"] is True
        assert runs.cancel_is_deferred() is False, "another thread's section leaked onto this one"
        with pytest.raises(WorkerCancelled):
            stream.write("the worker's write while another thread holds a section\n")
    finally:
        release.set()
        t.join(10)
    assert token.fired is True


# ── a cancel waits out an exception handler; a crash stays a crash ───────────────────────────────
def test_a_cancel_waits_out_an_exception_handler_and_never_waits_in_normal_flow():
    """The raise-time deferral at the unit level (``core.runs.cancel_is_deferred``), on all three cancel
    checkpoints -- ``_SignalStream.write`` (every print and tqdm redraw), ``_PumpLogHandler.emit``
    (every ``core`` record) and ``_SignalStream.record`` (every library's record, which the window's
    root sink hands the run).

    (c) THE KEY REGRESSION: in NORMAL flow a requested cancel is taken at the very next check, and it
    raises BEFORE the line is sunk, as it always has. Checked plain and right after the three things a
    sticky or over-broad rule would leak out of: an ``except`` that recovered, a ``finally`` reached
    normally, a ``with`` that exited normally.

    (d) DELAYED, NEVER LOST: inside each of the four ways a thread can be handling an exception -- an
    ``except``, a ``finally`` reached by one, an ``__exit__`` leaving by one, a generator's teardown
    (tqdm's ``finally: self.close()``) -- all three checkpoints carry their line instead of raising,
    the token stays REQUESTED with its latch unfired, and the first check after the handler has exited
    raises."""
    import logging

    import pytest

    from core import runs
    from core.gui.streams import CancelToken, WorkerCancelled, _PumpLogHandler, _SignalStream

    class _FakePump:
        def __init__(self):
            self.logs = []

        def sink(self, kind, payload):
            self.logs.append((kind, payload))

    def rigged():
        token, fake = CancelToken(), _FakePump()
        token.arm()                            # this thread plays the worker
        token.requested.set()                  # a stop asked for, latch not yet fired
        return token, fake, _SignalStream(fake, "out", "info", token), _PumpLogHandler(fake, token)

    def record(text):
        return logging.LogRecord("core.probe", logging.INFO, __file__, 1, text, (), None)

    # (c) normal flow
    def nothing_before():
        pass

    def after_a_recovered_except():
        try:
            raise RuntimeError("recovered")
        except RuntimeError:
            pass

    def after_a_finally_reached_normally():
        try:
            pass
        finally:
            pass

    def after_a_with_that_exited_normally():
        with contextlib.nullcontext():
            pass

    for before in (nothing_before, after_a_recovered_except, after_a_finally_reached_normally,
                   after_a_with_that_exited_normally):
        for channel in ("record", "print", "library's record"):
            token, fake, stream, handler = rigged()
            before()
            assert runs.cancel_is_deferred() is False, (before.__name__, channel)
            with pytest.raises(WorkerCancelled):
                if channel == "record":
                    handler.emit(record("the very next record"))
                elif channel == "print":
                    stream.write("the very next print\n")
                else:
                    stream.record("the very next library's record", "warning")
            assert token.fired is True and fake.logs == [], (before.__name__, channel, fake.logs)

    # (d) inside a handler: carried; after it: taken
    class _Swallow:
        def __init__(self, speak):
            self.speak = speak

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.speak()
            return True

    def in_an_except(speak):
        try:
            raise RuntimeError("x")
        except RuntimeError:
            speak()

    def in_a_finally_reached_by_one(speak):
        try:
            try:
                raise RuntimeError("x")
            finally:
                speak()
        except RuntimeError:
            pass

    def in_an_exit_leaving_by_one(speak):
        with _Swallow(speak):
            raise RuntimeError("x")

    def in_a_generator_teardown(speak):
        def bar():
            try:
                yield 1
            finally:                           # tqdm.__iter__'s `finally: self.close()`
                speak()
        it = bar()
        next(it)
        it.close()

    for shape in (in_an_except, in_a_finally_reached_by_one, in_an_exit_leaving_by_one,
                  in_a_generator_teardown):
        token, fake, stream, handler = rigged()
        inside = {}

        def speak():
            inside["deferred"] = runs.cancel_is_deferred()
            handler.emit(record("a record inside the handler"))
            stream.write("a print inside the handler\n")
            stream.record("a library's record inside the handler", "warning")

        shape(speak)
        assert inside["deferred"] is True, shape.__name__
        assert token.fired is False and token.requested.is_set(), \
            f"{shape.__name__}: the cancel fired inside the handler"
        said = [payload[0] for kind, payload in fake.logs if kind == "log"]
        assert "a record inside the handler" in said, (shape.__name__, fake.logs)
        assert any("a print inside the handler" in t for t in said), (shape.__name__, fake.logs)
        assert "a library's record inside the handler" in said, (shape.__name__, fake.logs)
        assert runs.cancel_is_deferred() is False, f"{shape.__name__}: the deferral outlived the handler"
        with pytest.raises(WorkerCancelled):
            handler.emit(record("the first record after the handler"))
        assert token.fired is True, f"{shape.__name__}: the deferred cancel was lost"


_STOP = ("window", "The run stopped: a stop was asked for.")
_NOTED = "A stop was asked for before the run failed"


def _run_leg(app, panel, pane, text, fn):
    """Dispatch ``fn`` on ``panel`` and turn the event loop until the run has settled: no run is live, and how it
    ended is drawn on its page. Each leg reads only its own pane lines, its own run's text and its own dialogs."""
    from tests._fixtures import forget_asked

    forget_asked()
    del pane.lines[:]
    del text.lines[:]
    panel.dispatch(fn)
    turn_until(app, lambda: not controller().is_live(), 10)
    pump(app, 0.2)
    assert not panel.is_running(), "the panel stayed busy"


def _reported_as_a_crash(panel, pane, text, message):
    """The run CRASHED, and is told so on its page, never as a stop and in no box: the error's message quoted, its
    kind and traceback behind "Show the full error", the stop that was asked for before it noted, and nothing of it
    among the page's own lines."""
    from tests._fixtures import all_asked
    assert _STOP not in text.lines, ("a run that CRASHED was reported as a cancellation", text.lines)
    view = panel.run_view
    assert all_asked() == [], ("a run's failure opened a box", [(a.title, a.sentence) for a in all_asked()])
    assert (view.failure.isVisibleTo(view), view.failure_message.text()) == (True, message), (
        view.failure_message.text())
    assert (view.noted.isVisibleTo(view), view.noted.text()) == (True, f"{_NOTED}."), (
        "the page does not note the cancel", view.noted.text())
    assert f"RuntimeError: {message}" in view.full_error.toPlainText(), view.full_error.toPlainText()
    assert pane.lines == [], ("a run's failure was said among the page's own lines", pane.lines)


def test_a_cancel_never_reports_a_failure_as_a_clean_stop():
    """Every leg runs through the WINDOW'S OWN channels -- a real ``print`` and a real ``core`` record
    under the ``redirect_streams`` the dispatch installs -- and asks the run's controller for the stop
    at a point inside the run, on the window's thread, as the window asks one (``WindowsStop``: the run
    waits there until the stop is asked, which sets the run's own token, the one ``Worker.run`` holds
    as ``self.cancel``), so a Worker.run that decides anything from its token is exercised for real.

    The rule under test is the raise-time deferral (``core.runs.cancel_is_deferred``): no cancel
    checkpoint fires while THIS thread is handling an exception -- inside an ``except``, a ``finally``
    reached by one, an ``__exit__`` leaving by one, a generator's teardown -- or inside an explicit
    ``cancel_deferred()`` section. Normal flow is untouched (leg (c), and the unit test above).

    (a) THE COLLISION -- a stop asked for in the moment before a crash, in the rescue block's shape: a
    record and a print inside the section, then a bare ``raise``. The ORIGINAL exception reaches
    Worker.run's generic handler: the run's page says the failure, its message quoted and its traceback
    behind "Show the full error", no box and nothing among the page's own lines -- and, because the
    token had been requested, the cancel NOTED on the page. The record and the print are the run's
    text.

    (a2) THE RACE THE FIRST DESIGN CALLED RESIDUAL, and it is not rare: ``sdeint.euler_compiled``'s
    ``try ... finally: bar.close()`` sits on the graphed CUDA solver, the likeliest GPU crash site,
    and the bar's closing write is a checkpoint reached while the crash unwinds. It used to raise
    WorkerCancelled chained to the crash, and the crash was told as a stop. Now it is a
    crash, reported as one, with the cancel noted.

    (b) A RECOVERED GUARD. The three best-effort guards in core/SBI/pipeline.py --
    ``_release_device_memory``'s ``_try``, ``_try_rng_snapshot`` and ``_try_rng_restore`` -- log from
    INSIDE their ``except`` and carry on. (The OOM ladders do not: they bind a note inside the
    handler and log after it has closed.) A cancel taken inside such a guard would carry the handled
    exception as its ``__context__``. Deferred, it is taken at the first check AFTER the guard, in
    normal flow, with nothing chained: a plain cancel, no dialog, no in-flight line -- and the guard's
    own warning still reaches the run's text.

    (c) A CANCEL IN NORMAL FLOW is taken at the very next check: the print it lands on never reaches
    the run's text and the line after it never runs.

    (f) THE FALLBACK. A WorkerCancelled raised EXPLICITLY inside a handler -- no checkpoint does that
    any more -- still carries a context. It stays a cancel, and what it carried is kept in the run's
    text at ERROR under a HEDGED line, because the chain cannot say whether that exception was still
    in flight or had already been recovered from.

    The live-bar collision, leg (e), is the next test.
    """
    import logging

    from core import runs
    from core.gui.streams import WorkerCancelled
    from tests._fixtures import PaneCapture, all_asked

    app = qt_app()

    panel = build_run_host()
    pane, text = PaneCapture(panel), RunText(controller())
    log = logging.getLogger("core.SBI.pipeline")
    reached, stop = [], WindowsStop()

    def crash_behind_the_section():
        stop()                                 # a stop asked for just before the failure
        try:
            raise RuntimeError("the batch failed")
        except RuntimeError:
            with runs.cancel_deferred():       # what pipeline.py's rescue block opens
                log.info("[checkpoint] stopping: saving 1 completed batches")
                print("a print beside the rescue write")
            raise                              # the ORIGINAL exception, unconditionally

    def crash_through_a_finally_that_speaks():
        stop()
        try:
            raise RuntimeError("the graphed solver failed")
        finally:                               # sdeint.euler_compiled: `finally: bar.close()`
            print("the bar's last frame")
            logging.getLogger("core.Solvers.sdeint").info("closing the solver's bar")

    def recovered_guard_then_normal_flow():
        stop()
        try:
            raise RuntimeError("empty_cache() on a starved card")
        except RuntimeError:
            log.warning("empty_cache() failed during recovery and was ignored")
        reached.append("after the guard")
        log.info("the first record in normal flow")    # the deferred cancel is taken HERE
        reached.append("past the first check")

    def cancel_in_normal_flow():
        stop()
        print("the first print after Cancel")          # taken at this very write
        reached.append("past the first check")

    def cancel_raised_inside_a_handler():
        try:
            raise RuntimeError("an error the run may already have dealt with")
        except RuntimeError:
            raise WorkerCancelled()

    # (a) the collision: a crash, reported as a crash, with the cancel noted
    _run_leg(app, panel, pane, text, crash_behind_the_section)
    _reported_as_a_crash(panel, pane, text, "the batch failed")
    assert ("info", "[checkpoint] stopping: saving 1 completed batches") in text.lines, text.lines
    assert ("info", "a print beside the rescue write") in text.lines, text.lines

    # (a2) the crash unwinding through a finally that speaks: a crash too
    _run_leg(app, panel, pane, text, crash_through_a_finally_that_speaks)
    _reported_as_a_crash(panel, pane, text, "the graphed solver failed")
    assert ("info", "the bar's last frame") in text.lines, text.lines
    assert ("info", "closing the solver's bar") in text.lines, text.lines

    # (b) a recovered guard, then normal flow: a plain cancel, taken at the first check after it
    del reached[:]
    _run_leg(app, panel, pane, text, recovered_guard_then_normal_flow)
    assert all_asked() == [], "a recovered exception behind a cancel opened a dialog"
    assert pane.lines == [], ("a stop was said among the page's own lines", pane.lines)
    assert text.lines == [("warning", "empty_cache() failed during recovery and was ignored"), _STOP], text.lines
    assert reached == ["after the guard"], reached

    # (c) normal flow: the very next check
    del reached[:]
    _run_leg(app, panel, pane, text, cancel_in_normal_flow)
    assert pane.lines == [] and all_asked() == [] and reached == [], \
        (pane.lines, all_asked(), reached)
    assert text.lines == [_STOP], text.lines

    # (f) the fallback: a cancel that still carries a context stays a cancel; the context is kept
    _run_leg(app, panel, pane, text, cancel_raised_inside_a_handler)
    assert all_asked() == [], "an exception behind a cancel opened a dialog"
    assert pane.lines == [] and text.lines.count(_STOP) == 1 and text.lines[-1] == _STOP, (pane.lines, text.lines)
    assert any(lv == "warning" and "may be a failure that was still in flight" in t
               for lv, t in text.lines), text.lines
    assert any(lv == "error" and "RuntimeError: an error the run may already have dealt with" in t
               for lv, t in text.lines), text.lines


def test_a_cancel_that_arrived_too_late_is_said_and_the_run_still_reports_success():
    """``cancel_is_deferred()`` defers a checkpoint while this thread is handling an exception, and
    the token stays REQUESTED so "the next check outside raises" -- which is true only if there IS a
    next check. ``Worker.run`` asked the token nothing on the SUCCESS path, so a Cancel that arrived
    inside a deferral window nothing re-checked (a stage whose last write happens in a ``finally`` an
    exception entered -- ``core/Solvers/sdeint.py``'s bar teardown is on the graphed solver path) left
    the run reported as a clean, completed success. The person who asked for the stop was told nothing
    at all.

    The run really DID finish, so it must not be reported as cancelled: nothing on disk is wrong and
    the payload is correct. It is reported as a SUCCESS with the fact said out loud in the run's text --
    the missing counterpart of the failure path's "A stop was asked for before the run failed.",
    which the window already had.

    A run that finishes with NO cancel pending says nothing extra: the sentence has to be the answer
    to a question somebody asked."""
    from core.gui.worker import CANCEL_TOO_LATE_TEXT
    from tests._fixtures import PaneCapture, all_asked, forget_asked

    app = qt_app()

    panel = build_run_host()
    pane, text = PaneCapture(panel), RunText(controller())
    results, stop = [], WindowsStop()

    def _drive(fn):
        forget_asked()
        del pane.lines[:]
        del text.lines[:]
        del results[:]
        panel.dispatch(fn, on_result=results.append)
        turn_until(app, lambda: not controller().is_live(), 10)
        pump(app, 0.2)
        assert not panel.is_running(), "the panel stayed busy"

    def finishes_with_a_cancel_pending():
        try:
            raise RuntimeError("something the run recovered from")
        except RuntimeError:
            stop()                                  # a stop, inside a deferral window
            print("the last thing the run writes")  # deferred: no checkpoint fires here
        return "the payload"                        # ... and nothing checks the token again

    _drive(finishes_with_a_cancel_pending)
    assert results == ["the payload"], "the run's result was not delivered"
    assert all_asked() == [], "a completed run opened a dialog"
    assert _STOP not in text.lines and pane.lines == [], \
        ("a run that FINISHED was reported as a cancellation", text.lines, pane.lines)
    assert any(lv == "warning" and CANCEL_TOO_LATE_TEXT in line for lv, line in text.lines), \
        ("the person who pressed Cancel was told nothing", text.lines)
    assert ("info", "the last thing the run writes") in text.lines, text.lines

    _drive(lambda: "a quiet payload")
    assert results == ["a quiet payload"], results
    assert not any("cancel" in line.lower() for _lv, line in pane.lines + text.lines), \
        ("a run nobody cancelled was told about a cancel", pane.lines, text.lines)


def test_a_crash_under_a_live_bar_is_a_crash_and_leaves_no_ignored_exception(monkeypatch):
    """(e) THE COLLISION WITH A LIVE BAR. A crash inside ``for ... in tqdm(...)`` finalizes the bar's
    generator while the crash unwinds, and tqdm's ``finally: self.close()`` writes the bar's last frame
    -- a cancel checkpoint. Before the raise-time deferral that write raised WorkerCancelled INSIDE a
    generator finalizer, where Python cannot propagate it: a ~20-line "Exception ignored in:
    <generator object tqdm.__iter__>" block landed in the run's text, and the latch was consumed by a
    raise nobody could see. Now the teardown runs while GeneratorExit is being handled, so the write is
    carried: the crash is reported as a crash, on its run's page, with the cancel noted, the latch is
    never consumed, and nothing is ignored. The run's token is read off the run's own output stream,
    which holds it.

    ``sys.unraisablehook`` is put back to Python's own for the run. pytest installs a collecting hook,
    which would keep the "Exception ignored" block out of the run's text and make the last assertion
    vacuous; Python's own writes it to ``sys.stderr``, which under the run is the window's stream."""
    from tests._fixtures import PaneCapture

    monkeypatch.setattr(sys, "unraisablehook", sys.__unraisablehook__)
    app = qt_app()

    panel = build_run_host()
    pane, text = PaneCapture(panel), RunText(controller())
    tokens, stop = [], WindowsStop()

    def crash_under_a_live_bar():
        tokens.append(sys.stdout._cancel)      # the run's own token, as its stream holds it
        for i in tqdm(range(1000), desc="a live bar"):
            if i == 3:
                stop()
                raise RuntimeError("the batch failed under a live bar")

    _run_leg(app, panel, pane, text, crash_under_a_live_bar)
    _reported_as_a_crash(panel, pane, text, "the batch failed under a live bar")
    assert tokens and tokens[0].requested.is_set() and tokens[0].fired is False, \
        "the bar's teardown consumed the cancel latch"
    assert not any("Exception ignored" in line for _lv, line in pane.lines + text.lines), (pane.lines, text.lines)
